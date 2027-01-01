//! Making a file's geometry agree with itself within the kernel tolerance.
//!
//! Exporters write each vertex, edge curve and surface separately, and many hold them together
//! only to their own, looser tolerance (often 1e-6 to 1e-2 mm). The kernel's own tolerance is
//! [`tol::LINEAR`], so where a vertex or edge misses its faces by more, the vertex
//! is moved onto every surface that meets there and the edge is refitted as the intersection of
//! its two faces' surfaces, through its vertices. Where faces miss each other, so that no vertex
//! or edge can lie on both (two tangent faces the file holds apart, a B-spline face that stops
//! short of its corner), their surfaces are moved too ([`adjust`]). Every solid records how far
//! its geometry moved, and one that would move more than [`MAX_HEAL`] is an error. Where healing
//! fails, or moves geometry further than the file says it meets, [`tolerate`] keeps the file's
//! geometry and gives its edges and vertices the local tolerances it does meet within.

use crate::hash::HashMap;
use std::collections::BTreeSet;

use super::adjust::{Target, adjust};
use super::topology::{Raw, edge_range, param_of};
use crate::{
    Error, Result,
    ctx::Ctx,
    geom::{BSpline, Circle, Curve, IntersectionCurve, Line, Meridian, Surface, refine_onto_both},
    math::{Frame, Point3, Vec2, Vec3},
    numeric::solve_dense,
    tol,
    topo::PCurve,
};

/// How far healing may move a vertex, in mm, and in multiples of how far it was from meeting its
/// constraints: a vertex that has to go further has found some other meeting of its surfaces.
const MAX_MOVE: f64 = 0.5;
const MOVE_PER_GAP: f64 = 10.0;

fn fail<T>(id: u64, what: &str) -> Result<T> {
    Err(Error::InvalidInput(format!("STEP #{id}: {what}")))
}

/// The distance from `p` to `s`, to its nearest point.
fn surface_gap(s: &Surface, p: Point3) -> f64 {
    Projecting::new(s).gap(p)
}

/// A surface for the many points a refit projects onto it: a surface of revolution's meridian is
/// read once ([`Meridian::with_angles`]), where [`Surface::project`] reads it again for each point.
/// The parameters are [`Surface::project`]'s.
struct Projecting<'a> {
    surface: &'a Surface,
    meridian: Option<Meridian>,
}

impl<'a> Projecting<'a> {
    fn new(surface: &'a Surface) -> Projecting<'a> {
        let meridian = match surface {
            Surface::Revolution(r) => Some(Meridian::with_angles(r)),
            _ => None,
        };
        Projecting { surface, meridian }
    }

    fn project(&self, p: Point3) -> Vec2 {
        match &self.meridian {
            Some(m) => self.surface.project_meridian(m, p),
            None => self.surface.project(p),
        }
    }

    /// [`surface_gap`].
    fn gap(&self, p: Point3) -> f64 {
        let uv = self.project(p);
        self.surface.eval(uv.x, uv.y).dist(p)
    }

    /// The gap from `p` to the surface where it is above `small`, and otherwise a bound on it no
    /// larger than `small`, with the parameters of a point of the surface that far from `p` at
    /// most. A walk from `hint`, the foot of a point near `p`, finds a point of the surface within
    /// the gap of the nearest in a few steps where the global search takes many; a walk that stops
    /// farther than `small` shows nothing, and the global search settles it. A comparison of the
    /// result with `small` or anything above it is the comparison of the gap.
    fn gap_near(&self, p: Point3, hint: Vec2, small: f64) -> (f64, Vec2) {
        let s = self.surface;
        let uv = s.project_near_by(p, hint, |q| self.project(q));
        let d = s.eval(uv.x, uv.y).dist(p);
        if d <= small {
            return (d, uv);
        }
        let uv = self.project(p);
        (s.eval(uv.x, uv.y).dist(p), uv)
    }
}

/// Why a refit gave up when its run was canceled.
const CANCELED: &str = "the run was canceled";

/// The even steps [`crate::check`] samples an edge at.
const CHECK_SAMPLES: usize = 16;

fn sample_params(c: &Curve, r: (f64, f64), per_span: usize) -> Vec<f64> {
    let mut cuts = vec![r.0];
    cuts.extend(c.breakpoints(r.0, r.1));
    cuts.push(r.1);
    let per = if matches!(c, Curve::Line(_)) {
        2
    } else {
        per_span.max(16 / (cuts.len() - 1))
    };
    let mut ts = Vec::new();
    for w in cuts.windows(2) {
        for k in 0..per {
            ts.push(w[0] + (w[1] - w[0]) * k as f64 / per as f64);
        }
    }
    // The checker samples every edge at even steps; an edge that fits must fit there too.
    if per > 2 {
        ts.extend((1..CHECK_SAMPLES).map(|k| r.0 + (r.1 - r.0) * k as f64 / CHECK_SAMPLES as f64));
        ts.sort_by(f64::total_cmp);
    }
    ts.push(r.1);
    ts
}

/// Whether edge `e` over `range` ends at its vertices and lies on each of its faces.
fn edge_fits(raw: &Raw, e: usize, range: Option<(f64, f64)>) -> bool {
    let Some(r) = range else { return false };
    let edge = &raw.edges[e];
    let c = &edge.curve;
    if c.eval(r.0).dist(raw.points[edge.start]) > tol::LINEAR
        || c.eval(r.1).dist(raw.points[edge.end]) > tol::LINEAR
    {
        return false;
    }
    let ts = sample_params(c, r, 4);
    let mut faces = edge.faces.clone();
    faces.dedup();
    faces.iter().all(|&f| {
        let s = &raw.faces[f].surface;
        let mut hint = s.project(c.eval(ts[0]));
        ts.iter().all(|&t| {
            let p = c.eval(t);
            let uv = s.project_near(p, hint);
            // A point the walk from the last finds that near shows the edge is on the face there.
            // A walk that stops farther off shows nothing: where the surface's map drops rank,
            // as a swept sheet's does at a swallowtail, Newton's steps cannot move along its
            // kernel. The certain search then settles it, and the walk goes on from its point.
            if s.eval(uv.x, uv.y).dist(p) <= tol::LINEAR {
                hint = uv;
                return true;
            }
            s.point_within(p, tol::LINEAR).map(|uv| hint = uv).is_some()
        })
    })
}

/// A constraint on a vertex: lie on a surface, on a curve, or on the plane through a point
/// square to a direction.
enum On<'a> {
    Surface(&'a Surface),
    Curve(&'a Curve),
    Plane(Point3, Vec3),
}

/// How far from the file's curve a point of a refitted edge may be found: edges whose faces meet
/// away from it are moved onto their meeting.
const MEET_REACH: f64 = 0.05;

/// The point nearest `p0` that lies on every constraint within a small part of the tolerance, by
/// damped Gauss–Newton on the distances; `None` if they do not meet within `reach` of `p0`
/// (by default, a few times the distance `p0` misses them by).
fn solve_vertex(p0: Point3, on: &[On], reach: Option<f64>) -> Option<Point3> {
    let (x, worst, reach, solved) = nearest_meeting(p0, on, reach);
    (solved && worst <= 0.25 * tol::LINEAR && x.dist(p0) <= reach).then_some(x)
}

/// The point [`solve_vertex`] finds, whether or not it is near enough: the point of its search
/// within `reach` of `p0` nearest all of `on`, how far it lies from the farthest of them, the
/// reach, and false where a step could not be solved for, which ends the search.
///
/// Each surface's foot is found by the certain search from `p0`, and from then on by a walk from
/// the last step's foot: a step moves the point a little, and the walk follows its foot in a few
/// Newton steps where the search subdivides the whole surface. Any foot is a point of the surface,
/// so the distance to it is no less than to the nearest; the point is judged at the end by the
/// certain search alone.
fn nearest_meeting(p0: Point3, on: &[On], reach: Option<f64>) -> (Point3, f64, f64, bool) {
    let mut x = p0;
    let mut reach = reach;
    let mut best = (f64::INFINITY, p0);
    let mut solved = true;
    let mut feet: Vec<Option<Vec2>> = vec![None; on.len()];
    for _ in 0..100 {
        let mut rows: Vec<(Vec3, f64)> = Vec::new();
        for (c, foot) in on.iter().zip(feet.iter_mut()) {
            match c {
                On::Surface(s) => {
                    let uv = match *foot {
                        Some(h) => s.project_near(x, h),
                        None => s.project(x),
                    };
                    *foot = Some(uv);
                    let q = s.eval(uv.x, uv.y);
                    let d = x - q;
                    let n = d
                        .unit()
                        .filter(|_| d.norm() > 1e-14)
                        .unwrap_or(s.normal(uv.x, uv.y));
                    rows.push((n, n.dot(d)));
                }
                On::Curve(c) => {
                    let t = param_of(c, x);
                    let (q, tan) = c.d1(t);
                    let d = x - q;
                    let tan = tan.unit_or_zero();
                    let e1 = (d - tan * d.dot(tan))
                        .unit()
                        .filter(|_| d.norm() > 1e-14)
                        .unwrap_or(tan.any_perpendicular().unit_or_zero());
                    let e2 = tan.cross(e1);
                    rows.push((e1, e1.dot(d)));
                    rows.push((e2, e2.dot(d)));
                }
                On::Plane(o, n) => rows.push((*n, n.dot(x - *o))),
            }
        }
        let worst = rows.iter().map(|r| r.1.abs()).fold(0.0, f64::max);
        let reach = *reach.get_or_insert((MOVE_PER_GAP * (worst + tol::LINEAR)).min(MAX_MOVE));
        if worst < best.0 {
            best = (worst, x);
        }
        if worst <= 1e-3 * tol::LINEAR {
            break;
        }
        let mut a = vec![0.0; 9];
        let mut b = vec![0.0; 3];
        for (n, r) in &rows {
            let n = n.to_array();
            for i in 0..3 {
                for j in 0..3 {
                    a[i * 3 + j] += n[i] * n[j];
                }
                b[i] -= n[i] * r;
            }
        }
        // Where the constraints nearly agree in direction (faces that touch), the plain step runs
        // far along their common tangent; more damping shortens it until it stays within reach.
        let trace = a[0] + a[4] + a[8];
        let mut damp = 1e-10 * trace + 1e-300;
        let step = loop {
            let mut ad = a.clone();
            for i in 0..3 {
                ad[i * 3 + i] += damp;
            }
            let Ok(st) = solve_dense(ad, b.clone(), 3, 1) else {
                break None;
            };
            let st = Vec3::new(st[0], st[1], st[2]);
            if (x + st).dist(p0) <= reach || damp > trace {
                break Some(st);
            }
            damp *= 100.0;
        };
        let Some(step) = step else {
            solved = false;
            break;
        };
        if (x + step).dist(p0) > reach {
            break;
        }
        x += step;
        if step.norm() <= 1e-16 * (1.0 + x.norm()) {
            break;
        }
    }
    let x = best.1;
    let worst = on
        .iter()
        .map(|c| match c {
            On::Surface(s) => surface_gap(s, x),
            On::Curve(c) => c.eval(param_of(c, x)).dist(x),
            On::Plane(o, n) => n.dot(x - *o).abs(),
        })
        .fold(0.0, f64::max);
    (x, worst, reach.unwrap_or(0.0), solved)
}

/// Below this sine of the angle between two faces' normals at a vertex they touch there rather
/// than cross, as [`adjust`] has it.
const TOUCHING: f64 = 0.1;

/// The point the surfaces `on` fix near `p0`, and how far it lies from the farthest of them, where
/// some of them touch there. Surfaces whose normals agree within [`TOUCHING`] are a stack of nearly
/// parallel sheets: to first order they fix the point only along their common normal, where the
/// point nearest the farthest of them lies midway between the outermost two (the centre of an
/// interval, which minimises the largest distance). Stacks that cross fix it along each of their
/// normals; the point is the least move from `p0` that meets every stack's middle, the
/// minimum-norm solution of at most three equations in three unknowns. More than three stacks
/// overdetermine the point, which is then no such point: those faces cross and miss.
fn touching_centre(p0: Point3, on: &[&Surface]) -> Option<(Point3, f64)> {
    let mut x = p0;
    let mut hints: Vec<Vec2> = on.iter().map(|s| s.project(x)).collect();
    let mut touching = false;
    for _ in 0..16 {
        // Each stack's unit normal and the least and greatest signed offset of `x` from its sheets.
        let mut stacks: Vec<(Vec3, f64, f64)> = Vec::new();
        for (s, h) in on.iter().zip(hints.iter_mut()) {
            *h = s.project_near(x, *h);
            let q = s.eval(h.x, h.y);
            let n = s.normal(h.x, h.y);
            if n.norm() < 0.5 {
                return None;
            }
            match stacks.iter_mut().find(|g| g.0.cross(n).norm() < TOUCHING) {
                Some(g) => {
                    let n = if g.0.dot(n) < 0.0 { -n } else { n };
                    let o = n.dot(x - q);
                    g.1 = g.1.min(o);
                    g.2 = g.2.max(o);
                    touching = true;
                }
                None => {
                    let o = n.dot(x - q);
                    stacks.push((n, o, o));
                }
            }
        }
        let m = stacks.len();
        if m > 3 {
            return None;
        }
        // δ = Nᵀ (N Nᵀ)⁻¹ c, with N the stacks' normals and c the moves onto their middles.
        let mut a = vec![0.0; m * m];
        let mut c = vec![0.0; m];
        for i in 0..m {
            for j in 0..m {
                a[i * m + j] = stacks[i].0.dot(stacks[j].0);
            }
            c[i] = -0.5 * (stacks[i].1 + stacks[i].2);
        }
        let y = solve_dense(a, c, m, 1).ok()?;
        let step = (0..m).fold(Vec3::ZERO, |d, i| d + stacks[i].0 * y[i]);
        x += step;
        if step.norm() <= 1e-3 * tol::LINEAR {
            break;
        }
    }
    if !touching {
        return None;
    }
    let worst = on.iter().map(|s| surface_gap(s, x)).fold(0.0, f64::max);
    Some((x, worst))
}

/// The most points a refit puts through an edge before it gives up on the faces meeting along one
/// curve: halving further only finds the same band where they touch.
const MAX_REFIT_POINTS: usize = 4096;

/// The point on both surfaces nearest `p`: by their tangent planes where they cross, by
/// alternating projection where they touch, or onto the one surface of a seam. Where neither
/// reaches them, the point on both in the plane through `p` square to `along`, the edge's
/// direction there.
fn onto_both(
    pa: &Projecting,
    pb: &Projecting,
    same: bool,
    p: Point3,
    along: Vec3,
) -> Option<Point3> {
    let (a, b) = (pa.surface, pb.surface);
    let ok = |x: Point3| pa.gap(x) <= 0.25 * tol::LINEAR && pb.gap(x) <= 0.25 * tol::LINEAR;
    if same {
        let uv = pa.project(p);
        return Some(a.eval(uv.x, uv.y));
    }
    if ok(p) {
        return Some(p);
    }
    if let Some(x) = refine_onto_both(a, b, p).filter(|&x| ok(x)) {
        return Some(x);
    }
    let mut x = p;
    let (mut ha, mut hb) = (pa.project(x), pb.project(x));
    for _ in 0..400 {
        ha = a.project_near(x, ha);
        x = a.eval(ha.x, ha.y);
        hb = b.project_near(x, hb);
        let y = b.eval(hb.x, hb.y);
        let moved = y.dist(x);
        x = y;
        if moved <= 1e-3 * tol::LINEAR {
            break;
        }
    }
    if ok(x) {
        return Some(x);
    }
    let along = along.unit()?;
    let on = [On::Surface(a), On::Surface(b), On::Plane(p, along)];
    solve_vertex(p, &on, Some(MEET_REACH))
}

fn chord_params(points: &[Point3], closed: bool) -> Vec<f64> {
    let n = points.len();
    let count = if closed { n } else { n - 1 };
    let mut params = vec![0.0];
    for i in 0..count {
        params.push(params[i] + points[i].dist(points[(i + 1) % n]));
    }
    params
}

/// Edge `e` refitted onto both its faces' surfaces through its vertices, following its file
/// curve; why not, where the surfaces do not meet along it within tolerance. Polls `ctx` once a
/// pass, and gives up at a cancel, which its caller's next poll reports.
fn refit(
    ctx: &Ctx,
    raw: &Raw,
    e: usize,
    range: Option<(f64, f64)>,
    samples: Option<&Vec<Point3>>,
    (held, reach): (&[bool], f64),
) -> std::result::Result<(Curve, (f64, f64)), String> {
    let edge = &raw.edges[e];
    let mut faces = edge.faces.clone();
    faces.sort_unstable();
    if faces.len() != 2 {
        return Err(format!("the edge is used by {} faces, not 2", faces.len()));
    }
    let (a, b) = (&raw.faces[faces[0]].surface, &raw.faces[faces[1]].surface);
    let (pa, pb) = (Projecting::new(a), Projecting::new(b));
    let same = faces[0] == faces[1];
    let closed = edge.start == edge.end;
    let (mut ps, mut pe) = (raw.points[edge.start], raw.points[edge.end]);
    let c = &edge.curve;
    // At a held vertex the edge ends on its own two faces, as near the vertex as they meet, within
    // `reach` of it: the vertex's tolerance, found after, must hold that end.
    let end_on = |p: Point3| {
        if same {
            return p;
        }
        touching_centre(p, &[a, b])
            .filter(|&(x, g)| g <= 0.25 * tol::LINEAR && x.dist(p) <= reach)
            .map(|(x, _)| x)
            .or_else(|| {
                let along = c.d1(param_of(c, p)).1;
                onto_both(&pa, &pb, false, p, along).filter(|x| x.dist(p) <= reach)
            })
            .unwrap_or(p)
    };
    if held[edge.start] {
        ps = end_on(ps);
    }
    if held[edge.end] {
        pe = if closed { ps } else { end_on(pe) };
    }
    let r = match range {
        Some(r) => r,
        None => {
            let (t0, t1) = (param_of(c, ps), param_of(c, pe));
            match c.period() {
                Some(p) if closed => (t0, t0 + p),
                Some(p) => (t0, t0 + (t1 - t0).rem_euclid(p)),
                None => (t0.min(t1), t0.max(t1)),
            }
        }
    };
    let length: f64 = {
        let ts = sample_params(c, r, 8);
        ts.windows(2).map(|w| c.eval(w[0]).dist(c.eval(w[1]))).sum()
    };
    let n = ((length / (100.0 * tol::LINEAR)) as usize).clamp(1, 8);
    // Where the surface step placed points along the edge, they lie on both faces already: two
    // faces that touch meet anywhere across a band, and refining points onto both picks a line.
    let placed = samples.filter(|s| !s.is_empty());
    let mut pts = match placed {
        Some(s) => {
            let mut p = vec![ps];
            p.extend(s.iter().copied());
            if !closed {
                p.push(pe);
            }
            p
        }
        None => {
            let mut p = bent(c, r, n, (ps, pe));
            if closed {
                p.pop();
            }
            p
        }
    };
    if closed && pts.len() < 3 {
        return Err("the closed edge is too short to refit".into());
    }
    let kinds = format!("{} and {}", a.kind(), b.kind());
    let refine = |p: Point3, along: Vec3| onto_both(&pa, &pb, same, p, along);
    let last = pts.len() - 1;
    let count = pts.len();
    let before = pts.clone();
    // Each point refined onto both faces, and each segment checked or halved, may search a whole
    // surface: it polls before each.
    let canceled = || ctx.poll().is_err().then(|| CANCELED.to_string());
    for (i, p) in pts.iter_mut().enumerate() {
        if let Some(why) = canceled() {
            return Err(why);
        }
        if closed || (i != 0 && i != last) {
            let t = r.0 + (r.1 - r.0) * i as f64 / (if closed { count } else { last }) as f64;
            let along = match placed {
                Some(_) => before[(i + 1) % count] - before[(i + count - 1) % count],
                None => c.d1(t).1,
            };
            *p = refine(*p, along)
                .ok_or_else(|| format!("its {kinds} faces do not meet near it"))?;
        }
    }
    // Each point's feet on the two surfaces, from which the points checked between it and the
    // next are found ([`Projecting::gap_near`]).
    let foot = |p: Point3, from: Option<(Vec2, Vec2)>| match from {
        Some((ha, hb)) => (
            pa.gap_near(p, ha, 0.25 * tol::LINEAR).1,
            pb.gap_near(p, hb, 0.25 * tol::LINEAR).1,
        ),
        None => (pa.project(p), pb.project(p)),
    };
    let mut feet: Vec<(Vec2, Vec2)> = Vec::with_capacity(pts.len());
    for &p in &pts {
        if let Some(why) = canceled() {
            return Err(why);
        }
        let f = foot(p, feet.last().copied());
        feet.push(f);
    }
    // The larger of the two surfaces' gaps to `m`, found from the feet `h`, as [`Projecting::gap_near`] gives
    // it for `small`.
    let gap = |m: Point3, h: (Vec2, Vec2), small: f64| {
        pa.gap_near(m, h.0, small)
            .0
            .max(pb.gap_near(m, h.1, small).0)
    };
    for _ in 0..16 {
        let approx = if closed {
            BSpline::interpolate_periodic(&pts).ok()
        } else {
            BSpline::interpolate(&pts).ok()
        };
        let Some(approx) = approx else {
            return Err("its points on both faces could not be interpolated".into());
        };
        let params = chord_params(&pts, closed);
        let n_seg = params.len() - 1;
        // The feet of the point of segment `i` nearer the parameter `t` in it.
        let near = |i: usize, t: f64| {
            if t - params[i] <= params[i + 1] - t {
                feet[i]
            } else {
                feet[(i + 1) % feet.len()]
            }
        };
        // Its gaps are compared with an eighth of the tolerance and more only.
        let small = 0.125 * tol::LINEAR;
        let mut err = Vec::with_capacity(n_seg);
        for i in 0..n_seg {
            if let Some(why) = canceled() {
                return Err(why);
            }
            err.push(
                [0.25, 0.5, 0.75]
                    .iter()
                    .map(|f| {
                        let t = params[i] + (params[i + 1] - params[i]) * f;
                        gap(approx.eval(t), near(i, t), small)
                    })
                    .fold(0.0, f64::max),
            );
        }
        if err.iter().all(|&x| x <= 0.5 * tol::LINEAR) {
            let dom = approx.domain();
            let half = 0.5 * tol::LINEAR;
            // A spline that stays on both faces everywhere is the edge as it is: evaluating it
            // costs nothing, where an intersection curve refines every point onto both faces.
            let on_both = (0..n_seg).all(|i| {
                canceled().is_none()
                    && (1..8).all(|k| {
                        let t = params[i] + (params[i + 1] - params[i]) * k as f64 / 8.0;
                        gap(approx.eval(t), near(i, t), half) <= half
                    })
            }) && (1..CHECK_SAMPLES).all(|k| {
                let t = dom.0 + (dom.1 - dom.0) * k as f64 / CHECK_SAMPLES as f64;
                let i = params.partition_point(|&x| x <= t).clamp(1, n_seg) - 1;
                gap(approx.eval(t), near(i, t), half) <= half
            });
            if let Some(why) = canceled() {
                return Err(why);
            }
            let curve = if on_both {
                Curve::BSpline(approx)
            } else {
                Curve::Intersection(Box::new(IntersectionCurve {
                    approx,
                    surfaces: [a.clone(), b.clone()],
                }))
            };
            return Ok((curve, dom));
        }
        let mut next = Vec::with_capacity(pts.len() * 2);
        let mut next_feet = Vec::with_capacity(pts.len() * 2);
        for i in 0..n_seg {
            if let Some(why) = canceled() {
                return Err(why);
            }
            next.push(pts[i]);
            next_feet.push(feet[i]);
            if err[i] > 0.125 * tol::LINEAR {
                let m = approx.eval(0.5 * (params[i] + params[i + 1]));
                let along = pts[(i + 1) % pts.len()] - pts[i];
                let q =
                    refine(m, along).ok_or_else(|| format!("its {kinds} faces part along it"))?;
                // A midpoint that lands on its neighbours means the faces meet along no single
                // curve here: they touch, or meet the file's curve somewhere else.
                if q.dist(pts[i]) <= 4.0 * tol::LINEAR
                    || q.dist(pts[(i + 1) % pts.len()]) <= 4.0 * tol::LINEAR
                {
                    return Err(format!(
                        "its {kinds} faces meet {:.1e} mm off the curve through its ends",
                        err[i]
                    ));
                }
                next.push(q);
                next_feet.push(foot(q, Some(feet[i])));
            }
        }
        if !closed {
            next.push(pts[pts.len() - 1]);
            next_feet.push(feet[feet.len() - 1]);
        }
        pts = next;
        feet = next_feet;
        if pts.len() > MAX_REFIT_POINTS {
            break;
        }
    }
    Err(format!(
        "no curve through {} points stays within tolerance of its {kinds} faces, which touch \
         rather than cross",
        pts.len()
    ))
}

/// The range of edge `e` between its (moved) vertices nearest its range `old` before they moved:
/// on a periodic curve a vertex moved back past its end must not turn a short arc into a long one.
fn range_near(raw: &Raw, e: usize, old: (f64, f64)) -> (f64, f64) {
    let edge = &raw.edges[e];
    let c = &edge.curve;
    let near = |p: Point3, to: f64| {
        let t = param_of(c, p);
        match c.period() {
            Some(per) => t + ((to - t) / per).round() * per,
            None => t,
        }
    };
    let t0 = near(raw.points[edge.start], old.0);
    match c.period() {
        Some(per) if edge.start == edge.end => (t0, t0 + per),
        _ => (t0, near(raw.points[edge.end], old.1)),
    }
}

/// How far healing moved a solid's geometry: the largest movement, where, and what moved.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Healed {
    pub moved: f64,
    pub at: Point3,
    pub what: String,
    /// The largest distance any surface moved, which bounds how far the solid's faces moved.
    pub surfaces: f64,
}

/// Each edge's parameter range, and how far healing moved the solid's geometry.
pub(super) type Ranges = (Vec<(f64, f64)>, Option<Healed>);

/// The most healing may move any of a solid's geometry, in mm.
pub const MAX_HEAL: f64 = 0.05;

/// How many times surfaces are moved before a solid that still does not close is rejected.
const ADJUST_ROUNDS: usize = 3;

/// A vertex or edge that would not fit, and why.
enum Failure {
    Vertex(usize, String),
    Edge(usize, String),
}

fn range_of(raw: &Raw, e: usize) -> Option<(f64, f64)> {
    let edge = &raw.edges[e];
    edge_range(
        &edge.curve,
        raw.points[edge.start],
        raw.points[edge.end],
        edge.start == edge.end,
    )
}

/// Each edge's range, or every vertex and edge that would not fit.
type Tried = std::result::Result<Vec<(f64, f64)>, Vec<Failure>>;

/// Moves each vertex that misses its faces onto them, starting from `start` where given, and
/// refits each edge that still misses. Returns each edge's range, or every vertex and edge that
/// would not fit. `loose` refits the edges at a vertex that would not move too, from where it is.
/// `hold`, the file's stated uncertainty, is how far apart a vertex or an edge whose faces touch
/// there may hold its edges' ends or its faces ([`touching_centre`], [`held_edge`]), and no
/// further than healing may move geometry ([`MAX_HEAL`]); without it, as for a file that states
/// none, nothing is held. `memo` keeps what [`held_edge`] found from one attempt to the next.
///
/// Polls `ctx` at each vertex and edge it works on, and in each pass of each refit; a cancel
/// stops it at the next and returns [`Error::Canceled`], leaving `raw` part done.
fn attempt(
    ctx: &Ctx,
    raw: &mut Raw,
    start: &HashMap<usize, Point3>,
    samples: &HashMap<usize, Vec<Point3>>,
    (loose, hold): (bool, Option<f64>),
    memo: &mut Held,
) -> Result<Tried> {
    let tried = attempt_in(ctx, raw, start, samples, (loose, hold), memo);
    // A canceled run stays canceled: what it gave up with is not returned.
    ctx.poll()?;
    Ok(tried)
}

/// [`attempt`], giving up with no failures at the first poll after a cancel.
fn attempt_in(
    ctx: &Ctx,
    raw: &mut Raw,
    start: &HashMap<usize, Point3>,
    samples: &HashMap<usize, Vec<Point3>>,
    (loose, hold): (bool, Option<f64>),
    memo: &mut Held,
) -> Tried {
    let ranges: Vec<Option<(f64, f64)>> = (0..raw.edges.len()).map(|e| range_of(raw, e)).collect();
    let fits: Vec<bool> = (0..raw.edges.len())
        .map(|e| edge_fits(raw, e, ranges[e]))
        .collect();
    let mut at_vertex: Vec<Vec<usize>> = vec![Vec::new(); raw.points.len()];
    for (e, edge) in raw.edges.iter().enumerate() {
        at_vertex[edge.start].push(e);
        if edge.end != edge.start {
            at_vertex[edge.end].push(e);
        }
    }
    let mut failures = Vec::new();
    let mut moved = raw.points.clone();
    let mut stuck = vec![false; raw.points.len()];
    // Vertices whose faces touch there and have no common point: each edge ends on its own faces,
    // and the vertex's tolerance holds those ends.
    let mut held = vec![false; raw.points.len()];
    let mut holds = 0;
    let hold = hold.map(|u| u.min(MAX_HEAL));
    for (v, edges) in at_vertex.iter().enumerate() {
        let p0 = start.get(&v).copied().unwrap_or(raw.points[v]);
        if edges.iter().all(|&e| fits[e]) && p0 == raw.points[v] {
            continue;
        }
        if ctx.poll().is_err() {
            return Err(Vec::new());
        }
        let mut faces: Vec<usize> = edges
            .iter()
            .flat_map(|&e| raw.edges[e].faces.iter().copied())
            .collect();
        faces.sort_unstable();
        faces.dedup();
        let mut on: Vec<On> = faces
            .iter()
            .map(|&f| On::Surface(&raw.faces[f].surface))
            .collect();
        let surfaces_only = on.len();
        on.extend(
            edges
                .iter()
                .filter(|&&e| fits[e])
                .map(|&e| On::Curve(&raw.edges[e].curve)),
        );
        let p =
            solve_vertex(p0, &on, None).or_else(|| solve_vertex(p0, &on[..surfaces_only], None));
        // Where faces touch, the point midway between their sheets, within the reach a vertex
        // may move.
        let centre = || {
            let surfaces: Vec<&Surface> = faces.iter().map(|&f| &raw.faces[f].surface).collect();
            let gap = surfaces
                .iter()
                .map(|s| surface_gap(s, p0))
                .fold(0.0, f64::max);
            let reach = (MOVE_PER_GAP * (gap + tol::LINEAR)).min(MAX_MOVE);
            touching_centre(p0, &surfaces).filter(|&(x, _)| x.dist(p0) <= reach)
        };
        match p {
            Some(p) => moved[v] = p,
            None => match hold.and_then(|cap| Some((cap, centre()?))) {
                Some((cap, (x, r))) if r <= cap => {
                    moved[v] = x;
                    held[v] = true;
                    holds += 1;
                }
                c => {
                    stuck[v] = true;
                    // The reason is the best point's distance from the faces, not the file's
                    // vertex's: where faces touch, the point midway between them; else the
                    // point nearest them all that the search found.
                    let why = match c {
                        Some((_, (_, r))) => format!(
                            "the {} faces at an end of this edge touch there and come no closer \
                             than {r:.1e} mm to one point",
                            faces.len()
                        ),
                        None => format!(
                            "the {} faces at an end of this edge have no common point near it (the \
                             nearest point found is {:.1e} mm off one)",
                            faces.len(),
                            nearest_meeting(p0, &on[..surfaces_only], None).1
                        ),
                    };
                    failures.push(Failure::Vertex(v, why));
                }
            },
        }
    }
    let before = std::mem::replace(&mut raw.points, moved);
    // A vertex moved without its edge's curve keeps the edge only where the curve still ends
    // close by: a face's pcurves meet there only as closely as the curves' ends, measured in
    // parameters, which on a thin cylinder is stricter than the tolerance in space.
    let ends_close = |raw: &Raw, e: usize, r: Option<(f64, f64)>| {
        let edge = &raw.edges[e];
        r.is_some_and(|r| {
            [(r.0, edge.start), (r.1, edge.end)].iter().all(|&(t, v)| {
                raw.points[v] == before[v]
                    || held[v]
                    || edge.curve.eval(t).dist(raw.points[v]) <= 0.25 * tol::LINEAR
            })
        })
    };

    // Each edge's curve before it was refitted or held, for a hold that fails to leave as it was.
    let curves: Vec<Curve> = raw.edges.iter().map(|e| e.curve.clone()).collect();
    let mut out = Vec::with_capacity(raw.edges.len());
    let mut held_edges: HashMap<usize, f64> = HashMap::default();
    let reach = hold.unwrap_or(tol::LINEAR);
    for (e, &old) in ranges.iter().enumerate() {
        if ctx.poll().is_err() {
            return Err(Vec::new());
        }
        let edge = &raw.edges[e];
        if !loose && (stuck[edge.start] || stuck[edge.end]) {
            out.push((0.0, 0.0));
            continue;
        }
        let r = match old {
            Some(old) => Some(range_near(raw, e, old)),
            None => range_of(raw, e),
        };
        if edge_fits(raw, e, r) && ends_close(raw, e, r) {
            out.push(r.unwrap_or((0.0, 0.0)));
            continue;
        }
        // Where the faces touch along the edge, the curve midway between them is the edge; a
        // refit could only find the same band, and fails where they lie apart. Faces that cross
        // near the edge, however shallow the angle, meet along a curve a refit finds: there the
        // refit is tried first, and the edge is held only where it fails.
        let crossing = hold.is_some_and(|cap| memo.crosses(raw, e, r.or(old), cap));
        let touching = match hold {
            Some(cap) if !crossing => memo.held_edge(raw, e, r.or(old), cap),
            _ => Err(None),
        };
        if let Ok((curve, r, t)) = touching {
            raw.edges[e].curve = curve;
            out.push(r);
            holds += 1;
            if t > tol::LINEAR {
                held_edges.insert(e, t);
            }
            continue;
        }
        // Touching sheets further apart than half the tolerance have no point within a quarter
        // of it of both, which is what a refit's points must be.
        if let Err(Some(gap)) = touching
            && gap > 0.25 * tol::LINEAR
        {
            failures.push(Failure::Edge(
                e,
                format!(
                    "its faces touch along it and lie {:.1e} mm apart",
                    2.0 * gap
                ),
            ));
            out.push((0.0, 0.0));
            continue;
        }
        let rf = match samples.get(&e) {
            Some(s) => refit(ctx, raw, e, r.or(old), Some(s), (&held, reach))
                .or_else(|_| refit(ctx, raw, e, r.or(old), None, (&held, reach))),
            None => refit(ctx, raw, e, r.or(old), None, (&held, reach)),
        };
        let touching = match (&rf, hold) {
            (Err(_), Some(cap)) if crossing => memo.held_edge(raw, e, r.or(old), cap),
            _ => touching,
        };
        if rf.is_err()
            && let Ok((curve, r, t)) = touching
        {
            raw.edges[e].curve = curve;
            out.push(r);
            holds += 1;
            if t > tol::LINEAR {
                held_edges.insert(e, t);
            }
            continue;
        }
        match rf {
            Ok((curve, r)) => {
                raw.edges[e].curve = curve;
                out.push(r);
            }
            Err(why) => {
                let held = match touching {
                    Err(Some(gap)) => {
                        format!(", and a curve midway between them misses them by {gap:.1e} mm")
                    }
                    _ => String::new(),
                };
                failures.push(Failure::Edge(e, format!("{why}{held}")));
                out.push((0.0, 0.0));
            }
        }
    }
    // A held vertex's tolerance is the widest gap between it and its edges' ends, widened as
    // [`tolerate`] widens a gap, and no more than the file's stated uncertainty or a quarter of an
    // edge it holds. Only a file that states one holds any. A vertex whose hold fails is left
    // where the file has it, and its edges as they were, so that a heal that goes on past
    // failures ([`heal_loosely`]) keeps no hold that failed.
    let cap = hold.unwrap_or(tol::LINEAR);
    raw.held.clear();
    let mut failed_holds = Vec::new();
    for (v, edges) in at_vertex.iter().enumerate() {
        let widest = edges
            .iter()
            .filter_map(|e| held_edges.get(e))
            .fold(0.0, |a: f64, &b| a.max(b));
        if !held[v] && widest == 0.0 {
            continue;
        }
        let x = raw.points[v];
        let mut far: f64 = 0.0;
        // How far holding the vertex moves it from the file's vertex, and its edges from where the
        // file has them, measured as the solid's movement measures them ([`movement`]): an edge's
        // ends, and the points along a curve it was given, from the file's curve.
        let mut moves = x.dist(before[v]);
        let mut shortest = f64::INFINITY;
        for &e in edges {
            let edge = &raw.edges[e];
            let r = out[e];
            if r == (0.0, 0.0) {
                continue;
            }
            for (t, w) in [(r.0, edge.start), (r.1, edge.end)] {
                if w == v {
                    far = far.max(edge.curve.eval(t).dist(x));
                    moves = moves.max(edge.curve.eval(t).dist(before[v]));
                }
            }
            if held[v] && edge.curve != curves[e] {
                for p in inner_samples(raw, e, 7) {
                    moves = moves.max(p.dist(curves[e].eval(param_of(&curves[e], p))));
                }
            }
            shortest = shortest.min(edge_length(&edge.curve, r));
        }
        let own = if far <= tol::LINEAR {
            tol::LINEAR
        } else {
            GAP_MARGIN * far
        };
        let t = own.max(widest);
        if held[v] && moves > cap {
            failures.push(Failure::Vertex(
                v,
                format!(
                    "the faces at an end of this edge touch there, and holding it moves it or its \
                     edges {moves:.1e} mm from where the file has them, more than the {cap:.1e} mm \
                     a hold may"
                ),
            ));
            failed_holds.push(v);
        } else if t > cap || (t > tol::LINEAR && t > MAX_SHARE * shortest) {
            failures.push(Failure::Vertex(
                v,
                held_too_wide(far, own, widest, cap, shortest),
            ));
            failed_holds.push(v);
        } else if t > tol::LINEAR {
            raw.held.insert(v, t);
        }
    }
    for v in failed_holds {
        if held[v] {
            raw.points[v] = before[v];
            raw.held.remove(&v);
        }
        for &e in &at_vertex[v] {
            raw.edges[e].curve = curves[e].clone();
            held_edges.remove(&e);
        }
    }
    raw.held_edges = held_edges;
    raw.holds = holds;
    if failures.is_empty() {
        Ok(out)
    } else {
        Err(failures)
    }
}

/// Why a vertex whose faces touch there cannot be held with the tolerance `own` its edges' ends
/// `far` apart need, or `widest`, the widest of an edge beside it held where its faces touch,
/// whichever is wider: it is more than `cap`, the most a hold may, or a quarter of `shortest`, the
/// shortest edge there.
fn held_too_wide(far: f64, own: f64, widest: f64, cap: f64, shortest: f64) -> String {
    let t = own.max(widest);
    let past = if t > cap {
        format!("more than the {cap:.1e} mm a hold may")
    } else {
        format!("more than a quarter of its shortest edge, {shortest:.1e} mm long")
    };
    if widest > own {
        format!(
            "the faces at an end of this edge touch there, and an edge held beside it where its \
             faces touch has a tolerance of {widest:.1e} mm, which the vertex would need too, \
             {past}"
        )
    } else {
        format!(
            "the faces at an end of this edge touch there, and its edges end {far:.1e} mm apart \
             on them, which needs a tolerance of {t:.1e} mm, {past}"
        )
    }
}

/// What [`crosses_near`] and [`held_edge`] found for each edge, with what they found it from: the
/// edge's curve and range, the cap, its vertices' points and its faces' surfaces. Healing tries the
/// same edges round after round, mostly unchanged, and once more loosely, and both cost
/// projections onto the faces' surfaces, which onto a spline search the whole surface.
#[derive(Default)]
pub(super) struct Held(HashMap<usize, Vec<Found>>);

/// What was found for an edge from `from`, once asked.
struct Found {
    from: HeldFrom,
    crosses: Option<bool>,
    held: Option<HeldEdge>,
}

/// What [`held_edge`] finds for an edge.
type HeldEdge = std::result::Result<(Curve, (f64, f64), f64), Option<f64>>;

/// What [`held_edge`] finds an edge's hold from.
#[derive(PartialEq)]
struct HeldFrom {
    curve: Curve,
    range: Option<(f64, f64)>,
    cap: f64,
    ends: (Point3, Point3),
    surfaces: Vec<Surface>,
}

impl Held {
    /// What was found for edge `e` over `range` with `cap`, as `raw` has it now.
    fn found(&mut self, raw: &Raw, e: usize, range: Option<(f64, f64)>, cap: f64) -> &mut Found {
        let edge = &raw.edges[e];
        let from = HeldFrom {
            curve: edge.curve.clone(),
            range,
            cap,
            ends: (raw.points[edge.start], raw.points[edge.end]),
            surfaces: edge
                .faces
                .iter()
                .map(|&f| raw.faces[f].surface.clone())
                .collect(),
        };
        let found = self.0.entry(e).or_default();
        let i = match found.iter().position(|f| f.from == from) {
            Some(i) => i,
            None => {
                found.push(Found {
                    from,
                    crosses: None,
                    held: None,
                });
                found.len() - 1
            }
        };
        &mut found[i]
    }

    /// [`crosses_near`], found once for each edge, curve, range, vertices and surfaces.
    fn crosses(&mut self, raw: &Raw, e: usize, range: Option<(f64, f64)>, cap: f64) -> bool {
        let found = self.found(raw, e, range, cap);
        *found
            .crosses
            .get_or_insert_with(|| crosses_near(raw, e, range))
    }

    /// [`held_edge`], found once for each edge, curve, range, cap, vertices and surfaces.
    fn held_edge(&mut self, raw: &Raw, e: usize, range: Option<(f64, f64)>, cap: f64) -> HeldEdge {
        let found = self.found(raw, e, range, cap);
        found
            .held
            .get_or_insert_with(|| held_edge(raw, e, range, cap))
            .clone()
    }
}

/// Whether the two faces of edge `e` over `range` cross near it, however shallow the angle, rather
/// than touch. At the feet of the edge's middle on the two surfaces, the sine s of the angle between
/// their normals and the second's offset d from the first put a crossing, to first order, |d|/s
/// across the edge; where that lies within what healing may move, the second sheet's side of the
/// first is compared twice as far out on either side, across the edge, along the first. Sheets
/// that cross lie on opposite sides there; sheets that touch, as a round meets the wall it is
/// tangent to, part only with the square of the distance and lie on the same side.
fn crosses_near(raw: &Raw, e: usize, range: Option<(f64, f64)>) -> bool {
    let edge = &raw.edges[e];
    let mut faces = edge.faces.clone();
    faces.sort_unstable();
    faces.dedup();
    let [fa, fb] = faces.as_slice() else {
        return false;
    };
    let (a, b) = (&raw.faces[*fa].surface, &raw.faces[*fb].surface);
    let Some(r) = range.or_else(|| file_range(raw, e)) else {
        return false;
    };
    let m = edge.curve.eval(0.5 * (r.0 + r.1));
    let (ua, ub) = (a.project(m), b.project(m));
    let (pa, na) = (a.eval(ua.x, ua.y), a.normal(ua.x, ua.y));
    let (pb, nb) = (b.eval(ub.x, ub.y), b.normal(ub.x, ub.y));
    let nb = if na.dot(nb) < 0.0 { -nb } else { nb };
    let sine = na.cross(nb).norm();
    if sine >= TOUCHING {
        return true;
    }
    let reach = 2.0 * nb.dot(pa - pb).abs() / sine.max(f64::MIN_POSITIVE) + 10.0 * tol::LINEAR;
    if reach > MAX_HEAL {
        return false;
    }
    // Across the edge along the first sheet, the way the second's normal leans from its.
    let Some(across) = (nb - na * na.dot(nb)).unit() else {
        return false;
    };
    let side = |sign: f64| {
        let ua = a.project_near(pa + across * (sign * reach), ua);
        let q = a.eval(ua.x, ua.y);
        let ub = b.project_near(q, ub);
        nb.dot(q - b.eval(ub.x, ub.y))
    };
    side(1.0) * side(-1.0) < 0.0
}

/// Edge `e` over `range` held with a tolerance where its two faces touch along it and no curve
/// lies on both within the kernel tolerance: the curve [`midway`] between them through its
/// vertices, and the widened largest gap from it to either face, if that is within `cap` and
/// a quarter of the edge; else that gap, where the faces touch. Faces that cross are left to the
/// surface step.
fn held_edge(
    raw: &Raw,
    e: usize,
    range: Option<(f64, f64)>,
    cap: f64,
) -> std::result::Result<(Curve, (f64, f64), f64), Option<f64>> {
    let edge = &raw.edges[e];
    let mut faces = edge.faces.clone();
    faces.sort_unstable();
    faces.dedup();
    let [fa, fb] = faces.as_slice() else {
        return Err(None);
    };
    let (a, b) = (&raw.faces[*fa].surface, &raw.faces[*fb].surface);
    let r = range.or_else(|| file_range(raw, e)).ok_or(None)?;
    let m = edge.curve.eval(0.5 * (r.0 + r.1));
    let (ua, ub) = (a.project(m), b.project(m));
    if a.normal(ua.x, ua.y).cross(b.normal(ub.x, ub.y)).norm() >= TOUCHING {
        return Err(None);
    }
    let (c, dom) = midway_by(&Ctx::NONE, raw, e, r, Some(2.0 * cap)).ok_or(None)?;
    let gap = curve_gap(&c, dom, a).max(curve_gap(&c, dom, b));
    let t = if gap <= tol::LINEAR {
        tol::LINEAR
    } else {
        GAP_MARGIN * gap
    };
    let length = edge_length(&c, dom);
    if t <= cap && (t <= tol::LINEAR || t <= MAX_SHARE * length) {
        Ok((c, dom, t))
    } else {
        Err(Some(gap))
    }
}

/// The parameter range of edge `e` between its vertices, however far they are from its curve.
fn curve_range(raw: &Raw, e: usize) -> (f64, f64) {
    if let Some(r) = range_of(raw, e) {
        return r;
    }
    let edge = &raw.edges[e];
    let c = &edge.curve;
    let (t0, t1) = (
        param_of(c, raw.points[edge.start]),
        param_of(c, raw.points[edge.end]),
    );
    match c.period() {
        Some(p) if edge.start == edge.end => (t0, t0 + p),
        Some(p) => (t0, t0 + (t1 - t0).rem_euclid(p)),
        None => (t0.min(t1), t0.max(t1)),
    }
}

/// Points along edge `e` strictly between its ends.
fn inner_samples(raw: &Raw, e: usize, count: usize) -> Vec<Point3> {
    let c = &raw.edges[e].curve;
    let r = curve_range(raw, e);
    (1..=count)
        .map(|i| c.eval(r.0 + (r.1 - r.0) * i as f64 / (count + 1) as f64))
        .collect()
}

/// `n + 1` points along curve `c` over `r`, its two ends moved to `ends` and the points between
/// moved by the blend of those two moves. A file's vertex can sit well off its edge's curve, to
/// the side where two faces touch; following the curve unbent would lead a refit, or the surface
/// step, to a second line where the faces meet beside the vertex's.
fn bent(c: &Curve, r: (f64, f64), n: usize, ends: (Point3, Point3)) -> Vec<Point3> {
    let (d0, d1) = (ends.0 - c.eval(r.0), ends.1 - c.eval(r.1));
    let mut pts: Vec<Point3> = (0..=n)
        .map(|i| {
            let s = i as f64 / n as f64;
            c.eval(r.0 + (r.1 - r.0) * s) + d0 * (1.0 - s) + d1 * s
        })
        .collect();
    pts[0] = ends.0;
    pts[n] = ends.1;
    pts
}

/// The points the surface step moves: every vertex and edge on `faces`, more densely along the
/// edges that would not fit.
fn targets(
    raw: &Raw,
    faces: &BTreeSet<usize>,
    failing: &BTreeSet<usize>,
    start: &HashMap<usize, Point3>,
) -> Vec<Target> {
    let mut out = Vec::new();
    let mut vertices = BTreeSet::new();
    let mut at_vertex: HashMap<usize, Vec<usize>> = HashMap::default();
    for (e, edge) in raw.edges.iter().enumerate() {
        at_vertex.entry(edge.start).or_default().push(e);
        at_vertex.entry(edge.end).or_default().push(e);
        if !edge.faces.iter().any(|f| faces.contains(f)) {
            continue;
        }
        vertices.insert(edge.start);
        vertices.insert(edge.end);
        let mut fs = edge.faces.clone();
        fs.sort_unstable();
        fs.dedup();
        // Faces that touch meet only where the step puts a point, so a failing edge gets several
        // points per span of its curve: between them the moved surfaces could part again.
        let count = if failing.contains(&e) {
            let r = curve_range(raw, e);
            (4 * (edge.curve.breakpoints(r.0, r.1).len() + 1)).clamp(33, 96)
        } else {
            3
        };
        let at = |v: usize| start.get(&v).copied().unwrap_or(raw.points[v]);
        let pts = bent(
            &edge.curve,
            curve_range(raw, e),
            count + 1,
            (at(edge.start), at(edge.end)),
        );
        for i in 1..=count {
            out.push(Target::sample(
                raw,
                pts[i],
                fs.clone(),
                e,
                pts[i + 1] - pts[i - 1],
            ));
        }
    }
    for v in vertices {
        let mut fs: Vec<usize> = at_vertex[&v]
            .iter()
            .flat_map(|&e| raw.edges[e].faces.iter().copied())
            .collect();
        fs.sort_unstable();
        fs.dedup();
        out.push(Target::vertex(
            raw,
            start.get(&v).copied().unwrap_or(raw.points[v]),
            fs,
            v,
        ));
    }
    out
}

/// The largest distance between `file`'s geometry and `healed`'s: vertices, the surfaces of
/// `faces` along their edges, and edges given new curves.
fn movement(file: &Raw, healed: &Raw, faces: &BTreeSet<usize>) -> Option<Healed> {
    let mut best: Option<Healed> = None;
    let mut surfaces: f64 = 0.0;
    let mut note = |moved: f64, at: Point3, what: String| {
        if moved > best.as_ref().map_or(0.0, |b| b.moved) {
            best = Some(Healed {
                moved,
                at,
                what,
                surfaces: 0.0,
            });
        }
    };
    for (v, (&a, &b)) in file.points.iter().zip(&healed.points).enumerate() {
        note(a.dist(b), b, format!("vertex #{}", file.vertex_ids[v]));
    }
    for &f in faces {
        let (s0, s1) = (&file.faces[f].surface, &healed.faces[f].surface);
        let track_nurbs = s0 != s1 && matches!((s0, s1), (Surface::Nurbs(_), Surface::Nurbs(_)));
        let (mut u_lo, mut u_hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut v_lo, mut v_hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut record_uv = |uv: Vec2| {
            u_lo = u_lo.min(uv.x);
            u_hi = u_hi.max(uv.x);
            v_lo = v_lo.min(uv.y);
            v_hi = v_hi.max(uv.y);
        };
        for (e, edge) in file.edges.iter().enumerate() {
            if !edge.faces.contains(&f) {
                continue;
            }
            if track_nurbs {
                record_uv(s0.project(file.points[edge.start]));
                record_uv(s0.project(file.points[edge.end]));
            }
            for p in inner_samples(file, e, 5) {
                let uv = s0.project(p);
                if track_nurbs {
                    record_uv(uv);
                }
                let a = s0.eval(uv.x, uv.y);
                let uv = s1.project_near(a, uv);
                let b = s1.eval(uv.x, uv.y);
                surfaces = surfaces.max(a.dist(b));
                note(
                    a.dist(b),
                    b,
                    format!("the surface of face #{}", file.faces[f].id),
                );
            }
        }
        if track_nurbs && let Surface::Nurbs(n0) = s0 {
            let ((du0, du1), (dv0, dv1)) = n0.domain();
            let span = |lo: f64, hi: f64, dom: (f64, f64), period: Option<f64>| {
                let ok = lo.is_finite()
                    && hi.is_finite()
                    && hi - lo > 1e-9 * (dom.1 - dom.0)
                    && period.is_none_or(|p| hi - lo < 0.5 * p);
                if ok { (lo, hi) } else { dom }
            };
            let (u0, u1) = span(u_lo, u_hi, (du0, du1), s0.u_period());
            let (v0, v1) = span(v_lo, v_hi, (dv0, dv1), s0.v_period());
            for iu in 1..8 {
                let u = u0 + (u1 - u0) * iu as f64 / 8.0;
                for iv in 1..8 {
                    let v = v0 + (v1 - v0) * iv as f64 / 8.0;
                    let a = s0.eval(u, v);
                    let uv = s1.project_near(a, Vec2::new(u, v));
                    let b = s1.eval(uv.x, uv.y);
                    surfaces = surfaces.max(a.dist(b));
                    note(
                        a.dist(b),
                        b,
                        format!("the surface of face #{}", file.faces[f].id),
                    );
                }
            }
        }
    }
    for (e, (a, b)) in file.edges.iter().zip(&healed.edges).enumerate() {
        if a.curve == b.curve {
            continue;
        }
        for p in inner_samples(healed, e, 7) {
            let q = a.curve.eval(param_of(&a.curve, p));
            note(p.dist(q), p, format!("edge #{}", a.id));
        }
    }
    best.map(|b| Healed { surfaces, ..b })
}

/// Makes `raw` agree with itself within the kernel tolerance, and returns each edge's parameter
/// range and how far its geometry moved. A file that already agrees is left exactly as it is.
///
/// Vertices move onto their faces and edges are refitted onto theirs; where faces miss each
/// other so that cannot work, [`adjust`] moves the surfaces of the faces involved. A solid whose
/// geometry would move more than [`MAX_HEAL`] is an error naming the distance.
pub(super) fn heal(raw: &mut Raw) -> Result<Ranges> {
    heal_remembering(&Ctx::NONE, raw, &mut Held::default())
}

/// [`heal`], keeping in `memo` what it found where faces touch along an edge. In a file that
/// states an uncertainty, faces that touch are held within it ([`attempt`]); where a heal that
/// held something would move the geometry further than a hold may, the stated uncertainty or
/// [`MAX_HEAL`], or fails, it is set aside and healing runs again holding nothing, moving surfaces
/// where faces touch as for a file that states none.
pub(super) fn heal_remembering(ctx: &Ctx, raw: &mut Raw, memo: &mut Held) -> Result<Ranges> {
    match heal_holding(ctx, raw, raw.stated, memo)? {
        Some(healed) => Ok(healed),
        None => heal_holding(ctx, raw, None, memo)
            .map(|healed| healed.expect("a heal that holds nothing is not set aside")),
    }
}

/// [`heal`], holding faces that touch within `hold`; `None` where it held some and then would
/// move the geometry further than `hold` or [`MAX_HEAL`], or failed. Polls `ctx` once a round.
fn heal_holding(
    ctx: &Ctx,
    raw: &mut Raw,
    hold: Option<f64>,
    memo: &mut Held,
) -> Result<Option<Ranges>> {
    let ranges: Vec<Option<(f64, f64)>> = (0..raw.edges.len()).map(|e| range_of(raw, e)).collect();
    if (0..raw.edges.len()).all(|e| edge_fits(raw, e, ranges[e])) {
        let ranges = ranges
            .into_iter()
            .map(|r| r.unwrap_or((0.0, 0.0)))
            .collect();
        return Ok(Some((ranges, None)));
    }
    let file = raw.clone();
    let mut surfaces: Vec<Surface> = file.faces.iter().map(|f| f.surface.clone()).collect();
    let mut chosen = BTreeSet::new();
    let mut failing = BTreeSet::new();
    let mut start = HashMap::default();
    let mut samples: HashMap<usize, Vec<Point3>> = HashMap::default();
    let mut settled = true;
    let mut failed_before = usize::MAX;
    let with_surfaces = |surfaces: &[Surface]| {
        let mut r = file.clone();
        for (f, s) in r.faces.iter_mut().zip(surfaces) {
            f.surface = s.clone();
        }
        r
    };
    // Faces that touch are held within the file's stated uncertainty rather than moved: moving
    // their surfaces cannot make nearly parallel sheets meet without moving them by their gap. A
    // file that states none is healed as before.
    // Whether any attempt held something: its failure, or a heal past what a hold may move, is
    // then set aside for a heal that holds nothing, which is healing as for a file that states no
    // uncertainty.
    let mut held = false;
    for round in 0..=ADJUST_ROUNDS {
        ctx.poll()?;
        let mut work = with_surfaces(&surfaces);
        let tried = attempt(ctx, &mut work, &start, &samples, (false, hold), memo)?;
        held |= hold.is_some() && work.holds > 0;
        let failures = match tried {
            Ok(ranges) => {
                let healed = movement(&file, &work, &chosen);
                if let Some(cap) = hold
                    && held
                    && healed.as_ref().is_some_and(|h| h.moved > cap.min(MAX_HEAL))
                {
                    return Ok(None);
                }
                if let Some(h) = healed.as_ref().filter(|h| h.moved > MAX_HEAL) {
                    return fail(
                        file.edges.first().map_or(0, |e| e.id),
                        &format!(
                            "healing would move {} {:.1e} mm, more than the {MAX_HEAL} mm allowed",
                            h.what, h.moved
                        ),
                    );
                }
                *raw = work;
                return Ok(Some((ranges, healed)));
            }
            Err(f) => f,
        };
        let before = chosen.len();
        for f in &failures {
            match f {
                Failure::Vertex(v, _) => {
                    for edge in file.edges.iter().filter(|e| e.start == *v || e.end == *v) {
                        chosen.extend(edge.faces.iter().copied());
                    }
                }
                Failure::Edge(e, _) => {
                    failing.insert(*e);
                    chosen.extend(file.edges[*e].faces.iter().copied());
                }
            }
        }
        // Moving the surfaces again helps only where the last move closed every gap or the
        // failures reached new faces, and only from a start no worse than the last one: a move
        // that missed its targets and left more failing than before only spreads to more faces.
        let worse = round > 0 && !settled && failures.len() > failed_before;
        failed_before = failures.len();
        let stuck = round > 0 && chosen.len() == before && !settled;
        if round == ADJUST_ROUNDS || stuck || worse {
            if held {
                return Ok(None);
            }
            let (id, why) = first_failure(&file, &failures);
            return fail(id, &why);
        }
        let mut shaped = with_surfaces(&surfaces);
        let mut pts = targets(&file, &chosen, &failing, &start);
        let faces: Vec<usize> = chosen.iter().copied().collect();
        let (at, met) = adjust(ctx, &mut shaped, &faces, &mut pts);
        settled = met;
        surfaces = shaped.faces.into_iter().map(|f| f.surface).collect();
        start = at;
        samples.clear();
        for t in &pts {
            if let Some(e) = t.edge.filter(|e| failing.contains(e)) {
                samples.entry(e).or_default().push(t.at);
            }
        }
    }
    unreachable!("the last round returns")
}

/// The STEP id an error names for the first of `failures`, and why it failed.
fn first_failure(file: &Raw, failures: &[Failure]) -> (u64, String) {
    match &failures[0] {
        Failure::Vertex(v, why) => (
            file.edges
                .iter()
                .find(|e| e.start == *v || e.end == *v)
                .map_or(0, |e| e.id),
            why.clone(),
        ),
        Failure::Edge(e, why) => (file.edges[*e].id, why.clone()),
    }
}

/// Moves each vertex of `raw` onto its faces and refits each edge onto its faces wherever that
/// works, leaving the rest as the file has it and every surface where it is, for [`tolerate`] to
/// hold what is left: where faces meet nowhere exactly, as four faces at a corner can miss each
/// other by far less than the file's uncertainty, healing fails, but an edge elsewhere may still
/// be further off than the file promises until it is refitted. Returns how far it moved.
///
/// A hold that fails is left as the file has it ([`attempt`]), and as [`heal_remembering`] does, a
/// loose heal that held something and would then move the geometry further than a hold may, the
/// stated uncertainty or [`MAX_HEAL`], is set aside, and the loose heal runs again holding nothing.
pub(super) fn heal_loosely(ctx: &Ctx, raw: &mut Raw, memo: &mut Held) -> Result<Option<Healed>> {
    let file = raw.clone();
    let loosely = |raw: &mut Raw, hold: Option<f64>, memo: &mut Held| {
        // What would not fit is left as the file has it.
        let _ = attempt(
            ctx,
            raw,
            &HashMap::default(),
            &HashMap::default(),
            (true, hold),
            memo,
        )?;
        Ok(movement(&file, raw, &BTreeSet::new()))
    };
    let healed = loosely(raw, raw.stated, memo)?;
    match raw.stated {
        Some(cap)
            if raw.holds > 0 && healed.as_ref().is_some_and(|h| h.moved > cap.min(MAX_HEAL)) =>
        {
            *raw = file.clone();
            loosely(raw, None, memo)
        }
        _ => Ok(healed),
    }
}

/// What [`tolerate`] gives a solid it keeps as the file has it: each edge's range, each vertex's
/// and edge's tolerance (at least [`tol::LINEAR`]), and how far the curves it put [`midway`]
/// between their faces moved those edges.
pub(super) struct Tolerated {
    pub ranges: Vec<(f64, f64)>,
    pub vertices: Vec<f64>,
    pub edges: Vec<f64>,
    /// Raw edge indices whose 3-D curve was replaced, since two halves can share a file id.
    pub replaced: Vec<usize>,
    /// Specific file pcurves dropped as `(raw_edge_index, pcurve_index)` where keeping them
    /// would require a tolerance wider than a short neighbour edge can hold.
    pub dropped_pcurves: Vec<(usize, usize)>,
    /// Original pre-`tolerate` face index for each surviving face in `raw.faces`.
    pub face_origin: Vec<usize>,
    pub moved: Option<Healed>,
}

/// Per-edge refit or collapse diagnostic measured in unplaced scaled solid space (mm).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct RawRefittedEdge {
    pub edge_step_id: u64,
    pub endpoints: [Point3; 2],
    pub closed: bool,
    pub moved: f64,
    pub reason: String,
}

/// How much wider than the largest gap sampled along an edge its tolerance is: the gap between
/// samples can be larger than at them.
pub(super) const GAP_MARGIN: f64 = 1.5;

/// The range of edge `e` between its vertices as the file places them, which may lie off its
/// curve; `None` where they give no stretch of it.
fn file_range(raw: &Raw, e: usize) -> Option<(f64, f64)> {
    file_range_with(raw, e, false)
}

fn file_range_with(raw: &Raw, e: usize, preserve: bool) -> Option<(f64, f64)> {
    let edge = &raw.edges[e];
    let c = &edge.curve;
    let ps = raw.points[edge.start];
    let pe = raw.points[edge.end];
    if preserve
        && matches!(c, Curve::BSpline(_) | Curve::Nurbs(_))
        && c.period().is_none()
        && edge.start != edge.end
    {
        let (d0, d1) = c.domain();
        if d0.is_finite() && d1.is_finite() && d1 > d0 {
            let unsplit = raw.edges.iter().filter(|ed| ed.id == edge.id).count() == 1;
            if unsplit {
                let d_start = c.eval(d0).dist(ps);
                let d_end = c.eval(d1).dist(pe);
                if d_start <= MAX_HEAL && d_end <= MAX_HEAL {
                    let (mut t0, mut t1) = (param_of(c, ps), param_of(c, pe));
                    let p0_proj_d = c.eval(t0).dist(ps);
                    let p1_proj_d = c.eval(t1).dist(pe);
                    let snap_start = d_start <= tol::LINEAR
                        || (p0_proj_d > tol::LINEAR
                            && d_start <= 4.0 * p0_proj_d
                            && edge_length(c, (d0.min(t0), d0.max(t0)))
                                <= 2.0 * d_start + tol::LINEAR);
                    let snap_end = d_end <= tol::LINEAR
                        || (p1_proj_d > tol::LINEAR
                            && d_end <= 4.0 * p1_proj_d
                            && edge_length(c, (t1.min(d1), t1.max(d1)))
                                <= 2.0 * d_end + tol::LINEAR);
                    if snap_start {
                        t0 = d0;
                    }
                    if snap_end {
                        t1 = d1;
                    }
                    if t0.is_finite() && t1.is_finite() && t1 > t0 {
                        return Some((t0, t1));
                    }
                }
            }
        }
    }
    if let Some(r) = range_of(raw, e) {
        return Some(r);
    }
    let (t0, t1) = (param_of(c, ps), param_of(c, pe));
    let r = match c.period() {
        Some(p) if edge.start == edge.end => (t0, t0 + p),
        Some(p) => (t0, t0 + (t1 - t0).rem_euclid(p)),
        None if edge.start == edge.end => c.domain(),
        None => (t0.min(t1), t0.max(t1)),
    };
    (r.0.is_finite() && r.1.is_finite() && r.1 > r.0).then_some(r)
}

/// The largest distance from curve `c` over `r` to surface `s`, sampled densely.
fn curve_gap(c: &Curve, r: (f64, f64), s: &Surface) -> f64 {
    curve_gap_with(c, r, s, |_| f64::INFINITY)
}

/// A projection that stalls beside a fold may be farther away than the
/// place the file gives the curve at the same parameter.
fn curve_gap_with(c: &Curve, r: (f64, f64), s: &Surface, file: impl Fn(f64) -> f64) -> f64 {
    let mut ts = sample_params(c, r, 8);
    ts.extend((1..64).map(|k| r.0 + (r.1 - r.0) * k as f64 / 64.0));
    ts.sort_by(f64::total_cmp);
    ts.dedup();
    // The walk starts in the middle: an edge's end may sit at a pole of the surface, where the
    // point nearest it is found only by arriving from along the edge.
    let mid = ts.len() / 2;
    let start = s.project(c.eval(ts[mid]));
    let mut worst: f64 = 0.0;
    for half in [&ts[mid..], &ts[..=mid]] {
        let mut hint = start;
        let walk: Vec<f64> = if std::ptr::eq(half.as_ptr(), ts[mid..].as_ptr()) {
            half.to_vec()
        } else {
            half.iter().rev().copied().collect()
        };
        for t in walk {
            let p = c.eval(t);
            hint = s.project_near(p, hint);
            let d = s.eval(hint.x, hint.y).dist(p);
            // A projection that stalls short of the nearest point is tried again from scratch,
            // where that could change the largest: from scratch it can only come nearer.
            let d = if d > tol::LINEAR && d > worst {
                let gap = d.min(surface_gap(s, p));
                if gap > tol::LINEAR {
                    gap.min(file(t))
                } else {
                    gap
                }
            } else {
                d
            };
            worst = worst.max(d);
        }
    }
    worst
}

fn file_uv(pc: &PCurve, t: f64) -> Option<Vec2> {
    match pc {
        PCurve::Affine { origin, dir } => Some(*origin + *dir * t),
        PCurve::Spline { uv } => Some(crate::topo::pcurve::spline_uv(uv, t)),
        PCurve::Rational { uv } => Some(crate::topo::pcurve::nurbs_uv(uv, t)),
        PCurve::Projected { .. } => None,
    }
}

/// An upper bound on the distance to this face from a point of the file
/// curve over `r`, ignoring any pcurve index listed in `dropped`. An extrapolated image
/// is not a point of the bounded patch.
#[allow(clippy::too_many_arguments)]
fn file_distance(
    raw: &Raw,
    e: usize,
    f: usize,
    r: (f64, f64),
    t: f64,
    dropped: &[usize],
    allow_remap: bool,
    preserve: bool,
) -> Option<f64> {
    let face = &raw.faces[f];
    if !preserve && !matches!(&face.surface, Surface::Nurbs(_)) {
        return None;
    }
    let id = raw.surface_ids.get(&face.id)?;
    let edge = &raw.edges[e];
    let given = raw.pcurves.get(&edge.id)?;
    let p = edge.curve.eval(t);
    let r_span = r.1 - r.0;
    let eval_dist = |uv: Vec2| match &face.surface {
        Surface::Nurbs(n) => {
            let ((u0, u1), (v0, v1)) = n.domain();
            let u = if n.u_period().is_some() {
                uv.x
            } else {
                uv.x.clamp(u0, u1)
            };
            let v = if n.v_period().is_some() {
                uv.y
            } else {
                uv.y.clamp(v0, v1)
            };
            n.eval(u, v).dist(p)
        }
        s => s.eval(uv.x, uv.y).dist(p),
    };
    given
        .iter()
        .enumerate()
        .filter(|(idx, (key, _))| key == id && !dropped.contains(idx))
        .filter_map(|(_, (_, pc))| {
            let variants =
                super::topology::step_pcurve_variants_for(&face.surface, pc, raw.units, preserve);
            variants
                .iter()
                .filter_map(|variant| {
                    let mut best = file_uv(variant, t)
                        .filter(|&uv| super::topology::valid_surface_uv(&face.surface, uv))
                        .map(eval_dist);
                    let dom = match variant {
                        PCurve::Spline { uv } => Some(uv.domain()),
                        PCurve::Rational { uv } => Some(uv.domain()),
                        _ => None,
                    };
                    if allow_remap
                        && let Some((s0, s1)) = dom
                        && r_span.abs() > 1e-12
                        && (s1 - s0).abs() > 1e-12
                    {
                        let frac = (t - r.0) / r_span;
                        for s in [s0 + frac * (s1 - s0), s1 - frac * (s1 - s0)] {
                            if let Some(d) = file_uv(variant, s)
                                .filter(|&uv| super::topology::valid_surface_uv(&face.surface, uv))
                                .map(eval_dist)
                            {
                                best = Some(best.map_or(d, |b| b.min(d)));
                            }
                        }
                    }
                    best
                })
                .min_by(f64::total_cmp)
        })
        .min_by(f64::total_cmp)
}

/// How far the pcurves the file gives edge `e` on the surfaces of `faces` leave its curve over
/// `r`, the surface at each pcurve's point against the curve's at the same parameter, as the file
/// pairs them: returns the largest gap among pcurves kept (within `stated` and not `too_wide`),
/// together with the indices of pcurves within `stated` that are `too_wide` and therefore dropped
/// so the builder projects the 3-D curve onto those faces instead. A pcurve the file gives further
/// off than `stated` is no account of the edge's place, and the edge is placed without it.
///
/// Near a fold of a spline, where its map nearly drops rank, the surface passes within a fraction
/// of a tolerance of a point at parameters far apart along the map's kernel, and the nearest one
/// is no function of the point: a projection there lands on either. The file's pcurve says which,
/// to the file's own accuracy, and the edge's tolerance taken from it lets the read keep it. On
/// non-`Nurbs` surfaces, `PCurve::Rational` variants are checked through `step_pcurve_variants` so
/// sub-uncertainty rational pcurves on analytic/swept/revolved faces keep their edge tolerance.
/// Upper bound on 3-D edge-to-surface gaps kept without refitting under `preserve`: files written
/// by `springrep` itself (`ours`) honour their own recorded uncertainty uncapped so wide-tolerance
/// exports round-trip idempotently; external files declaring an explicit coarse uncertainty
/// (`>= 1e-2 mm`, such as `0.01` or `0.02 mm`) honour that bound (capped at [`MAX_HEAL`]) so a
/// single out-of-spec outlier edge does not inflate the whole solid's exported global uncertainty;
/// when the header is unstated or writes a nominal fine default (`< 1e-2 mm`, such as `1e-7` or
/// `2e-4`), allow up to [`MAX_HEAL`].
fn preserve_tolerance_cap(stated: Option<f64>, ours: bool) -> f64 {
    if ours {
        return stated.unwrap_or(MAX_HEAL).max(MAX_HEAL);
    }
    match stated {
        Some(s) if s >= 1e-2 => s.min(MAX_HEAL),
        _ => MAX_HEAL,
    }
}

fn pcurve_face_cap(
    edge_curve: &Curve,
    r: (f64, f64),
    surface: &Surface,
    pc: &PCurve,
    stated: Option<f64>,
    preserve: bool,
    ours: bool,
) -> Option<f64> {
    if !preserve {
        return stated;
    }
    let surf_g = curve_gap(edge_curve, r, surface);
    let cap = preserve_tolerance_cap(stated, ours);
    if matches!(surface, Surface::Nurbs(_)) {
        let from_3d = (1.5 * surf_g + 1e-4).min(cap);
        Some(stated.map_or(from_3d, |s| s.min(cap).max(from_3d)))
    } else if matches!(pc, PCurve::Rational { .. }) {
        let from_3d = (surf_g + 1e-5).min(cap);
        Some(stated.map_or(from_3d, |s| s.min(cap).max(from_3d)))
    } else {
        Some((surf_g + 1e-5).min(cap))
    }
}

fn pcurve_gaps(
    raw: &Raw,
    e: usize,
    faces: &[usize],
    r: (f64, f64),
    stated: Option<f64>,
    preserve: bool,
    too_wide: impl Fn(f64) -> bool,
) -> (f64, Vec<usize>, Vec<(usize, f64)>) {
    let edge = &raw.edges[e];
    let Some(given) = raw.pcurves.get(&edge.id) else {
        return (0.0, Vec::new(), Vec::new());
    };
    let mut ts = sample_params(&edge.curve, r, 8);
    ts.extend((1..64).map(|k| r.0 + (r.1 - r.0) * k as f64 / 64.0));
    let mut worst: f64 = 0.0;
    let mut dropped = Vec::new();
    let mut gaps = Vec::new();
    for (idx, (id, pc)) in given.iter().enumerate() {
        let mut pc_max: Option<f64> = None;
        let mut cap_min: Option<f64> = None;
        for &f in faces {
            let face = &raw.faces[f];
            if raw.surface_ids.get(&face.id) != Some(id) {
                continue;
            }
            let variants =
                super::topology::step_pcurve_variants_for(&face.surface, pc, raw.units, preserve);
            if variants.is_empty() {
                continue;
            }
            let f_cap = pcurve_face_cap(
                &edge.curve,
                r,
                &face.surface,
                pc,
                stated,
                preserve,
                raw.ours,
            );
            cap_min = match (cap_min, f_cap) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (None, x) => x,
                (x, None) => x,
            };
            let measure_gap = |cand: &PCurve| {
                ts.iter()
                    .map(|&t| {
                        file_uv(cand, t)
                            .filter(|&uv| super::topology::valid_surface_uv(&face.surface, uv))
                            .map_or(f64::INFINITY, |uv| {
                                face.surface.eval(uv.x, uv.y).dist(edge.curve.eval(t))
                            })
                    })
                    .fold(0.0, f64::max)
            };
            let mut gap = f64::INFINITY;
            for variant in &variants {
                gap = gap.min(measure_gap(variant));
                if gap > tol::LINEAR {
                    for rev in [false, true] {
                        if let Some(remapped) =
                            super::topology::remap_pcurve_domain(variant, r.0, r.1, rev)
                        {
                            gap = gap.min(measure_gap(&remapped));
                        }
                    }
                }
                if gap <= tol::LINEAR {
                    break;
                }
            }
            pc_max = Some(pc_max.map_or(gap, |w| w.max(gap)));
        }
        if let Some(gap) = pc_max {
            gaps.push((idx, gap));
            if let Some(s) = cap_min
                && gap <= s
            {
                if too_wide(gap) {
                    dropped.push(idx);
                } else {
                    worst = worst.max(gap);
                }
            } else if preserve {
                dropped.push(idx);
            }
        }
    }
    (worst, dropped, gaps)
}

/// A curve for edge `e` over its file range `r` halfway between its two faces, through its
/// vertices as they are: where the faces lie apart along it rather than crossing, the file's curve
/// on one of them misses the other by the whole gap, and this one by half.
///
/// `gap` is how far the edge misses its faces: a point midway lies about that far from each, so a
/// walk to its feet that ends within twice that has found them, as [`held_edge`] walks within
/// twice its hold. Polls `ctx` at each point, and gives up at a cancel.
fn midway(ctx: &Ctx, raw: &Raw, e: usize, r: (f64, f64), gap: f64) -> Option<(Curve, (f64, f64))> {
    midway_by(ctx, raw, e, r, Some(2.0 * gap.max(tol::LINEAR)))
}

/// [`midway`], with each sample's feet found by walking where `walk` is given: from the last
/// sample's feet, and through a sample's steps from its own last ones, since the point moves by
/// little each time and a projection onto a spline from scratch searches the whole surface. A
/// walk that ends further than `walk` from a sample's point, where no edge held within it lies, is
/// done again from scratch.
///
/// Returns the curve with its range. Where both faces are carried onto themselves along the edge,
/// it is the file's line or circle through a point midway ([`symmetric_midway`]); else a B-spline
/// through points midway.
fn midway_by(
    ctx: &Ctx,
    raw: &Raw,
    e: usize,
    r: (f64, f64),
    walk: Option<f64>,
) -> Option<(Curve, (f64, f64))> {
    let edge = &raw.edges[e];
    let mut faces = edge.faces.clone();
    faces.sort_unstable();
    faces.dedup();
    let [fa, fb] = faces.as_slice() else {
        return None;
    };
    let (a, b) = (&raw.faces[*fa].surface, &raw.faces[*fb].surface);
    let closed = edge.start == edge.end;
    let mut ts = sample_params(&edge.curve, r, 8);
    ts.sort_by(f64::total_cmp);
    ts.dedup_by(|x, y| (*x - *y).abs() <= 1e-9 * (r.1 - r.0));
    if ts.len() < 2 {
        return None;
    }
    let last = ts.len() - 1;
    let mut feet: Option<(Vec2, Vec2)> = None;
    let mut canceled = false;
    let mut pts: Vec<Point3> = ts
        .iter()
        .enumerate()
        .map(|(i, &t)| match i {
            0 => raw.points[edge.start],
            i if i == last => raw.points[edge.end],
            _ if canceled || ctx.poll().is_err() => {
                canceled = true;
                raw.points[edge.start]
            }
            _ => {
                let mut p = edge.curve.eval(t);
                let foot = |s: &Surface, p: Point3, hint: Option<Vec2>| match (walk, hint) {
                    (Some(far), Some(h)) => {
                        let uv = s.project_near(p, h);
                        if s.eval(uv.x, uv.y).dist(p) <= far {
                            uv
                        } else {
                            s.project(p)
                        }
                    }
                    _ => s.project(p),
                };
                let (mut ua, mut ub) =
                    (foot(a, p, feet.map(|f| f.0)), foot(b, p, feet.map(|f| f.1)));
                for k in 0..50 {
                    if k > 0 {
                        (ua, ub) = (foot(a, p, Some(ua)), foot(b, p, Some(ub)));
                    }
                    let (qa, qb) = (a.eval(ua.x, ua.y), b.eval(ub.x, ub.y));
                    let next = qa + (qb - qa) * 0.5;
                    // A walk's feet settle only to the projection's own precision, short of
                    // 1e-12 on a spline: there a step below a thousandth of the tolerance ends it.
                    let settled = if walk.is_some() {
                        1e-3 * tol::LINEAR
                    } else {
                        1e-12
                    };
                    let done = next.dist(p) <= settled;
                    p = next;
                    if done {
                        break;
                    }
                }
                feet = Some((ua, ub));
                p
            }
        })
        .collect();
    if canceled {
        return None;
    }
    let ends = (raw.points[edge.start], raw.points[edge.end]);
    if let Some(c) = symmetric_midway(a, b, &edge.curve, &pts)
        && let Some(r) = edge_range(&c, ends.0, ends.1, closed)
    {
        return Some((c, r));
    }
    let spline = if closed {
        pts.pop();
        BSpline::interpolate_periodic(&pts)
    } else {
        BSpline::interpolate(&pts)
    };
    let c = Curve::BSpline(spline.ok()?);
    let r = c.domain();
    Some((c, r))
}

/// How far a surface may be from carried onto itself, as a sine or in mm, for [`symmetric_midway`]
/// to take it as carried exactly; the curve it gives is kept only where it holds every point
/// midway as well.
const SYMMETRIC: f64 = 1e-12;

/// The curve midway between surfaces `a` and `b` along `c`, a line or a circle, where both
/// surfaces are carried onto themselves by every translation along the line or every rotation
/// about the circle's axis: that motion, an isometry, carries a point's feet on them to the feet
/// of the moved point, and so a point midway to points midway, and the curve midway is the line or
/// circle through one of them, `points[mid]`. A plane, or a cylinder whose axis lies along the
/// line, is carried along it, which covers parallel planes, a round against a wall and rounds side
/// by side; a plane square to the axis, or a cylinder, cone, sphere or torus about it, is carried
/// round it, which covers coaxial sheets at a circle. The curve keeps `c`'s direction, or its
/// circle's frame, and is kept only where every one of `points`, the edge's ends among them, lies
/// within a thousandth of the tolerance of it; else `None`, for the B-spline through them.
fn symmetric_midway(a: &Surface, b: &Surface, c: &Curve, points: &[Point3]) -> Option<Curve> {
    if points.len() < 3 {
        return None;
    }
    let p = points[points.len() / 2];
    let parallel = |u: Vec3, v: Vec3| u.cross(v).norm() <= SYMMETRIC * u.norm() * v.norm();
    let curve = match c {
        Curve::Line(l) => {
            let along = |s: &Surface| match s {
                Surface::Plane(pl) => pl.frame.z.dot(l.dir).abs() <= SYMMETRIC * l.dir.norm(),
                Surface::Cylinder(cy) => parallel(cy.frame.z, l.dir),
                _ => false,
            };
            if !(along(a) && along(b)) {
                return None;
            }
            Curve::Line(Line {
                origin: p,
                dir: l.dir,
            })
        }
        Curve::Circle(ci) => {
            let (o, z) = (ci.frame.origin, ci.frame.z);
            let on_axis =
                |f: &Frame| parallel(f.z, z) && (f.origin - o).cross(z).norm() <= SYMMETRIC;
            let round = |s: &Surface| match s {
                Surface::Plane(pl) => parallel(pl.frame.z, z),
                Surface::Cylinder(x) => on_axis(&x.frame),
                Surface::Cone(x) => on_axis(&x.frame),
                Surface::Torus(x) => on_axis(&x.frame),
                Surface::Sphere(x) => (x.frame.origin - o).cross(z).norm() <= SYMMETRIC,
                _ => false,
            };
            if !(round(a) && round(b)) {
                return None;
            }
            let centre = o + z * (p - o).dot(z);
            let radius = p.dist(centre);
            if radius <= tol::LINEAR {
                return None;
            }
            Curve::Circle(Circle {
                frame: Frame {
                    origin: centre,
                    ..ci.frame
                },
                radius,
            })
        }
        _ => return None,
    };
    points
        .iter()
        .all(|&q| curve.eval(param_of(&curve, q)).dist(q) <= 1e-3 * tol::LINEAR)
        .then_some(curve)
}

/// The share of an edge's length that its tolerance, or that of a vertex it ends at, may reach:
/// the spheres of its two ends then cover at most half of it. Past that the ends cannot be told
/// apart, and the solid has no definite shape.
pub(super) const MAX_SHARE: f64 = 0.25;

/// An edge's length over `r`, near enough to judge a tolerance against.
pub(super) fn edge_length(c: &Curve, r: (f64, f64)) -> f64 {
    let at = |k: usize| c.eval(r.0 + (r.1 - r.0) * k as f64 / 32.0);
    (0..32).map(|k| at(k).dist(at(k + 1))).sum()
}

/// The parameter on `c` inside `(r.0, r.1)` at arc length `target` from `r.0` (`from_start`) or
/// `r.1` (`!from_start`), marching across `c`'s knot spans and bisecting on `edge_length`.
fn split_param_at_length(c: &Curve, r: (f64, f64), from_start: bool, target: f64) -> Option<f64> {
    if !(target > 0.0 && r.1 > r.0) {
        return None;
    }
    let mut knots = vec![r.0];
    for t in c.breakpoints(r.0, r.1) {
        if t > r.0 && t < r.1 {
            knots.push(t);
        }
    }
    knots.push(r.1);
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * (r.1 - r.0));
    let spans = knots.len().saturating_sub(1).max(1);
    let per_span = 128usize.div_ceil(spans).max(4);
    let mut params = Vec::with_capacity(spans * per_span + 1);
    params.push(knots[0]);
    for w in knots.windows(2) {
        for k in 1..=per_span {
            params.push(w[0] + (w[1] - w[0]) * (k as f64 / per_span as f64));
        }
    }
    if !from_start {
        params.reverse();
    }
    let mut acc = 0.0;
    let mut prev_t = params[0];
    let mut prev_p = c.eval(prev_t);
    let mut bracket = None;
    for &cur_t in &params[1..] {
        let cur_p = c.eval(cur_t);
        let seg = prev_p.dist(cur_p);
        if acc + seg >= target && seg > 0.0 {
            bracket = Some((prev_t, cur_t));
            break;
        }
        acc += seg;
        prev_t = cur_t;
        prev_p = cur_p;
    }
    let (mut lo, mut hi) = bracket?;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        let sub = if from_start { (r.0, mid) } else { (mid, r.1) };
        if edge_length(c, sub) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t = 0.5 * (lo + hi);
    (t > r.0 && t < r.1).then_some(t)
}

/// The gap of edge `e` over sub-range `sub`, keeping the exact curve and pcurve choices already
/// decided for the whole edge (`is_replaced` and `dropped_for_e`).
#[allow(clippy::too_many_arguments)]
fn sub_edge_gap(
    raw: &Raw,
    e: usize,
    faces: &[usize],
    full_r: (f64, f64),
    sub: (f64, f64),
    stated: Option<f64>,
    preserve: bool,
    is_replaced: bool,
    dropped_for_e: &[usize],
) -> f64 {
    let edge = &raw.edges[e];
    if is_replaced {
        return faces
            .iter()
            .map(|&f| curve_gap(&edge.curve, sub, &raw.faces[f].surface))
            .fold(0.0, f64::max);
    }
    let unsplit = raw.edges.iter().filter(|ed| ed.id == edge.id).count() == 1;
    let curve_g = faces
        .iter()
        .map(|&f| {
            curve_gap_with(&edge.curve, sub, &raw.faces[f].surface, |t| {
                file_distance(raw, e, f, full_r, t, dropped_for_e, unsplit, preserve)
                    .unwrap_or(f64::INFINITY)
            })
        })
        .fold(0.0, f64::max);
    let mut kept_pg: f64 = 0.0;
    if let Some(given) = raw.pcurves.get(&edge.id) {
        let mut ts = sample_params(&edge.curve, sub, 8);
        ts.extend((1..64).map(|k| sub.0 + (sub.1 - sub.0) * k as f64 / 64.0));
        for (idx, (id, pc)) in given.iter().enumerate() {
            if dropped_for_e.contains(&idx) {
                continue;
            }
            for &f in faces {
                let face = &raw.faces[f];
                if raw.surface_ids.get(&face.id) != Some(id) {
                    continue;
                }
                if !preserve && stated.is_none() {
                    continue;
                }
                let variants = super::topology::step_pcurve_variants_for(
                    &face.surface,
                    pc,
                    raw.units,
                    preserve,
                );
                if variants.is_empty() {
                    continue;
                }
                let measure_cand = |cand: &PCurve| {
                    ts.iter()
                        .map(|&t| {
                            file_uv(cand, t)
                                .filter(|&uv| super::topology::valid_surface_uv(&face.surface, uv))
                                .map_or(f64::INFINITY, |uv| {
                                    face.surface.eval(uv.x, uv.y).dist(edge.curve.eval(t))
                                })
                        })
                        .fold(0.0, f64::max)
                };
                let mut g = f64::INFINITY;
                for variant in &variants {
                    g = g.min(measure_cand(variant));
                    if unsplit && g > tol::LINEAR {
                        for rev in [false, true] {
                            if let Some(remapped) = super::topology::remap_pcurve_domain(
                                variant, full_r.0, full_r.1, rev,
                            ) {
                                g = g.min(measure_cand(&remapped));
                            }
                        }
                    }
                    if g <= tol::LINEAR {
                        break;
                    }
                }
                if preserve {
                    if g.is_finite() {
                        kept_pg = kept_pg.max(g);
                    }
                } else if let Some(s) = stated
                    && g <= s
                {
                    kept_pg = kept_pg.max(g);
                }
            }
        }
    }
    curve_g.max(kept_pg)
}

/// Splits long incident edges of vertex `v` near `v` where `v` itself meets its faces and edge
/// ends within `MAX_SHARE * shortest[v]`, so a wider interior gap further along a long edge does
/// not inflate `v`'s tolerance past `MAX_SHARE` of a short edge ending at `v`. Every split piece
/// keeps the whole edge's curve, pcurve choices, and file edge sources, and is accepted only when
/// every piece and the new split vertex satisfy `MAX_SHARE`.
#[allow(clippy::too_many_arguments)]
fn try_split_for_vertex(
    raw: &mut Raw,
    v: usize,
    stated: Option<f64>,
    preserve: bool,
    ranges: &mut Vec<(f64, f64)>,
    edges: &mut Vec<f64>,
    replaced: &mut Vec<usize>,
    dropped_pcurves: &mut Vec<(usize, usize)>,
    shortest: &[f64],
) -> bool {
    let widened = |gap: f64| {
        if gap <= tol::LINEAR {
            tol::LINEAR
        } else {
            GAP_MARGIN * gap
        }
    };
    let budget = MAX_SHARE * shortest[v];
    let p = raw.points[v];
    let mut offending = Vec::new();
    for e in 0..raw.edges.len() {
        let edge = &raw.edges[e];
        if edge.start != v && edge.end != v {
            continue;
        }
        let r = ranges[e];
        let at = if edge.start == v { r.0 } else { r.1 };
        let mut faces = edge.faces.clone();
        faces.sort_unstable();
        faces.dedup();
        let own = faces
            .iter()
            .map(|&f| surface_gap(&raw.faces[f].surface, p))
            .fold(edge.curve.eval(at).dist(p), f64::max);
        if widened(own) > budget {
            return false;
        }
        if edges[e] > budget {
            offending.push(e);
        }
    }
    if offending.is_empty() {
        return false;
    }

    struct SplitPlan {
        edge: usize,
        t_split: f64,
        t_first: f64,
        t_second: f64,
        is_replaced: bool,
        dropped_for_e: Vec<usize>,
    }

    let mut plans: Vec<SplitPlan> = Vec::new();
    for &e in &offending {
        let edge = &raw.edges[e];
        if edge.start == edge.end {
            return false;
        }
        let r = ranges[e];
        let len = edge_length(&edge.curve, r);
        // Each half at the new split vertex must be long enough to carry `edges[e]`.
        let min_d = (edges[e] / MAX_SHARE) * 1.05;
        if len < 2.0 * min_d {
            return false;
        }
        let from_start = edge.start == v;
        let mut faces = edge.faces.clone();
        faces.sort_unstable();
        faces.dedup();
        let is_replaced = replaced.contains(&e);
        let dropped_for_e: Vec<usize> = dropped_pcurves
            .iter()
            .filter(|&&(ei, _)| ei == e)
            .map(|&(_, idx)| idx)
            .collect();
        let mut chosen = None;
        for factor in [1.06, 1.15, 1.25] {
            let target = edges[e] / MAX_SHARE * factor;
            if target < min_d || len - target < min_d {
                continue;
            }
            let Some(t_split) = split_param_at_length(&edge.curve, r, from_start, target) else {
                continue;
            };
            let sub_first = (r.0, t_split);
            let sub_second = (t_split, r.1);
            let len_first = edge_length(&edge.curve, sub_first);
            let len_second = edge_length(&edge.curve, sub_second);
            let gap_first = sub_edge_gap(
                raw,
                e,
                &faces,
                r,
                sub_first,
                stated,
                preserve,
                is_replaced,
                &dropped_for_e,
            );
            let gap_second = sub_edge_gap(
                raw,
                e,
                &faces,
                r,
                sub_second,
                stated,
                preserve,
                is_replaced,
                &dropped_for_e,
            );
            let t_first = widened(gap_first);
            let t_second = widened(gap_second);
            let (t_near, len_near, t_far, len_far) = if from_start {
                (t_first, len_first, t_second, len_second)
            } else {
                (t_second, len_second, t_first, len_first)
            };
            let p_split = edge.curve.eval(t_split);
            let split_face_gap = faces
                .iter()
                .map(|&f| surface_gap(&raw.faces[f].surface, p_split))
                .fold(0.0, f64::max);
            let t_vsplit = t_first.max(t_second).max(widened(split_face_gap));
            let ok_near = len_near >= shortest[v]
                && t_near <= budget
                && (t_near <= tol::LINEAR || t_near <= MAX_SHARE * len_near);
            let ok_far = t_far <= tol::LINEAR || t_far <= MAX_SHARE * len_far;
            let ok_vsplit =
                t_vsplit <= tol::LINEAR || t_vsplit <= MAX_SHARE * len_near.min(len_far);
            if ok_near && ok_far && ok_vsplit {
                chosen = Some(SplitPlan {
                    edge: e,
                    t_split,
                    t_first,
                    t_second,
                    is_replaced,
                    dropped_for_e: dropped_for_e.clone(),
                });
                break;
            }
        }
        let Some(plan) = chosen else {
            return false;
        };
        plans.push(plan);
    }

    for plan in plans {
        let r = ranges[plan.edge];
        let eid = raw.edges[plan.edge].id;
        // If `eid` is not yet split and carries domain-mismatched 2-D spline/rational pcurves
        // (e.g. normalized `[0, 1]` over a `[0, L]` 3-D curve), pre-remap them onto `r` once so
        // both split halves evaluate and trim the exact 2-D pcurves over their own sub-ranges.
        if !plan.is_replaced && eid != 0 && raw.edges.iter().filter(|ed| ed.id == eid).count() == 1
        {
            let curve = raw.edges[plan.edge].curve.clone();
            let mut faces = raw.edges[plan.edge].faces.clone();
            faces.sort_unstable();
            faces.dedup();
            let units = raw.units;
            let mut ts = sample_params(&curve, r, 8);
            ts.extend((1..16).map(|k| r.0 + (r.1 - r.0) * k as f64 / 16.0));
            let face_surfs: Vec<(Option<u64>, Surface)> = faces
                .iter()
                .map(|&fi| {
                    (
                        raw.surface_ids.get(&raw.faces[fi].id).copied(),
                        raw.faces[fi].surface.clone(),
                    )
                })
                .collect();
            if let Some(pcs) = raw.pcurves.get_mut(&eid) {
                for (sid, pc) in pcs.iter_mut() {
                    if !matches!(pc, PCurve::Spline { .. } | PCurve::Rational { .. }) {
                        continue;
                    }
                    let eval_pc_gap = |cand: &PCurve| -> f64 {
                        let mut worst = f64::INFINITY;
                        for (fsid, surf) in &face_surfs {
                            if *fsid != Some(*sid) {
                                continue;
                            }
                            for variant in super::topology::step_pcurve_variants_for(
                                surf, cand, units, preserve,
                            ) {
                                let g = ts
                                    .iter()
                                    .map(|&t| {
                                        file_uv(&variant, t)
                                            .filter(|&uv| {
                                                super::topology::valid_surface_uv(surf, uv)
                                            })
                                            .map_or(f64::INFINITY, |uv| {
                                                surf.eval(uv.x, uv.y).dist(curve.eval(t))
                                            })
                                    })
                                    .fold(0.0, f64::max);
                                worst = worst.min(g);
                            }
                        }
                        worst
                    };
                    let base_g = eval_pc_gap(pc);
                    if base_g > tol::LINEAR {
                        let mut best_remap: Option<(f64, PCurve)> = None;
                        for rev in [false, true] {
                            if let Some(remapped) =
                                super::topology::remap_pcurve_domain(pc, r.0, r.1, rev)
                            {
                                let rg = eval_pc_gap(&remapped);
                                if rg + tol::LINEAR < base_g
                                    && best_remap.as_ref().is_none_or(|(bg, _)| rg < *bg)
                                {
                                    best_remap = Some((rg, remapped));
                                }
                            }
                        }
                        if let Some((_, remapped)) = best_remap {
                            *pc = remapped;
                        }
                    }
                }
            }
        }
        let (_, half) = super::topology::split_read_edge(raw, plan.edge, plan.t_split);
        if let Some(&h) = raw.held_edges.get(&plan.edge) {
            raw.held_edges.insert(half, h);
        }
        ranges[plan.edge] = (r.0, plan.t_split);
        ranges.push((plan.t_split, r.1));
        edges[plan.edge] = plan.t_first;
        edges.push(plan.t_second);
        if plan.is_replaced {
            replaced.push(half);
        }
        for idx in plan.dropped_for_e {
            dropped_pcurves.push((half, idx));
        }
    }
    true
}

/// For each vertex in `raw`, an effective shortest-edge cap `(0.45 / MAX_SHARE) * d_min` derived
/// from the nearest distinct vertex `w != v` in the same shell within `2 * GAP_MARGIN * max_gap`,
/// ensuring preserved local vertex tolerances never overlap (`tol(v) + tol(w) < dist(v, w)`).
fn same_shell_vertex_room(raw: &Raw, max_gap: f64) -> Vec<f64> {
    let mut room = vec![f64::INFINITY; raw.points.len()];
    let reach = 2.0 * GAP_MARGIN * max_gap.max(MAX_HEAL);
    for shell in &raw.shells {
        let mut vs: Vec<usize> = Vec::new();
        for &f in shell {
            if f >= raw.faces.len() {
                continue;
            }
            let face = &raw.faces[f];
            for (_, uses) in &face.bounds {
                for u in uses {
                    let ed = &raw.edges[u.edge];
                    vs.push(ed.start);
                    vs.push(ed.end);
                }
            }
            vs.extend_from_slice(&face.points);
        }
        vs.sort_unstable();
        vs.dedup();
        vs.sort_by(|&a, &b| raw.points[a].x.total_cmp(&raw.points[b].x));
        for (i, &va) in vs.iter().enumerate() {
            let pa = raw.points[va];
            if !(pa.x.is_finite() && pa.y.is_finite() && pa.z.is_finite()) {
                continue;
            }
            for &vb in &vs[i + 1..] {
                let pb = raw.points[vb];
                if pb.x - pa.x > reach {
                    break;
                }
                let d = pa.dist(pb);
                if d > tol::LINEAR {
                    let cap = (0.45 / MAX_SHARE) * d;
                    room[va] = room[va].min(cap);
                    room[vb] = room[vb].min(cap);
                }
            }
        }
    }
    room
}

/// Recomputes each vertex's tolerance and shortest incident edge from the current `raw`, `ranges`,
/// and `edges`.
fn recompute_vertices(
    raw: &Raw,
    ranges: &[(f64, f64)],
    edges: &[f64],
    room_cap: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let widened = |gap: f64| {
        if gap <= tol::LINEAR {
            tol::LINEAR
        } else {
            GAP_MARGIN * gap
        }
    };
    let mut vertices = vec![tol::LINEAR; raw.points.len()];
    let mut shortest = match room_cap {
        Some(cap) => {
            let mut s = vec![f64::INFINITY; raw.points.len()];
            for (dst, &c) in s.iter_mut().zip(cap) {
                *dst = c;
            }
            s
        }
        None => vec![f64::INFINITY; raw.points.len()],
    };
    for (e, edge) in raw.edges.iter().enumerate() {
        let r = ranges[e];
        let length = edge_length(&edge.curve, r);
        let t = edges[e];
        let mut faces = edge.faces.clone();
        faces.sort_unstable();
        faces.dedup();
        for (v, at) in [(edge.start, r.0), (edge.end, r.1)] {
            let p = raw.points[v];
            let far = faces
                .iter()
                .map(|&f| surface_gap(&raw.faces[f].surface, p))
                .fold(edge.curve.eval(at).dist(p), f64::max);
            vertices[v] = vertices[v].max(t).max(widened(far));
            shortest[v] = shortest[v].min(length);
        }
    }
    (vertices, shortest)
}

/// The larger of two healing movements, keeping the surface move of both.
fn farther_move(a: Option<Healed>, b: Option<Healed>) -> Option<Healed> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) => {
            let surfaces = x.surfaces.max(y.surfaces);
            let mut best = if y.moved > x.moved { y } else { x };
            best.surfaces = surfaces;
            Some(best)
        }
    }
}

/// Collapses non-closed short edge `e` of `raw` whose ends cannot be told apart at its tolerance
/// (both within `max_len`), merging its two vertices at their midpoint and removing `e` (and any
/// edge made zero-length by the merge) from every loop. Returns `None` where collapsing `e` would
/// empty a face loop or close an unbounded curve.
fn try_collapse_short_edge(
    raw: &mut Raw,
    e: usize,
    max_len: f64,
    pre_replaced: &mut Vec<usize>,
) -> Option<Healed> {
    let edge = &raw.edges[e];
    let (u, w) = (edge.start, edge.end);
    if u == w {
        return None;
    }
    let (pu, pw) = (raw.points[u], raw.points[w]);
    let chord = pu.dist(pw);
    if chord > max_len {
        return None;
    }
    // Check that no face loop degenerates to empty or to a single unbounded closed curve.
    for face in &raw.faces {
        for (_, uses) in &face.bounds {
            if !uses.iter().any(|u| u.edge == e) {
                continue;
            }
            let mut remaining = uses.iter().filter(|u| u.edge != e);
            let first = remaining.next()?;
            if remaining.next().is_none() {
                let c = &raw.edges[first.edge].curve;
                let (d0, d1) = c.domain();
                if c.period().is_none() && !(d0.is_finite() && d1.is_finite()) {
                    return None;
                }
            }
        }
    }
    let edge_id = edge.id;
    let mid = pu + (pw - pu) * 0.5;
    let (keep, drop) = (u.min(w), u.max(w));
    raw.points[keep] = mid;
    if raw.vertex_sources.len() == raw.points.len() {
        let extra = std::mem::take(&mut raw.vertex_sources[drop]);
        raw.vertex_sources[keep].extend(extra);
    }
    let vmap = |v: usize| {
        if v == drop {
            keep
        } else if v > drop {
            v - 1
        } else {
            v
        }
    };
    raw.points.remove(drop);
    raw.vertex_ids.remove(drop);
    if drop < raw.vertex_sources.len() {
        raw.vertex_sources.remove(drop);
    }
    let old_held = std::mem::take(&mut raw.held);
    for (v, tol_v) in old_held {
        let nv = vmap(v);
        raw.held
            .entry(nv)
            .and_modify(|x| *x = x.max(tol_v))
            .or_insert(tol_v);
    }
    for ed in &mut raw.edges {
        ed.start = vmap(ed.start);
        ed.end = vmap(ed.end);
    }
    for face in &mut raw.faces {
        for pt in &mut face.points {
            *pt = vmap(*pt);
        }
    }
    let mut null = vec![false; raw.edges.len()];
    null[e] = true;
    for (k, ed) in raw.edges.iter().enumerate() {
        if k != e && ed.start == ed.end {
            let (d0, d1) = ed.curve.domain();
            if ed.curve.period().is_none()
                && d0.is_finite()
                && d1.is_finite()
                && edge_length(&ed.curve, (d0, d1)) <= tol::LINEAR
            {
                null[k] = true;
            }
        }
    }
    // Keep edges that would empty a loop, matching `without_null`.
    for face in &raw.faces {
        for (_, uses) in &face.bounds {
            if uses.iter().all(|u| null[u.edge]) {
                for u in uses {
                    null[u.edge] = false;
                }
            }
        }
    }
    if !null[e] {
        return None;
    }
    let mut emap = vec![usize::MAX; raw.edges.len()];
    let mut next_idx = 0usize;
    for (i, &is_null) in null.iter().enumerate() {
        if !is_null {
            emap[i] = next_idx;
            next_idx += 1;
        }
    }
    *raw = super::topology::without_null(std::mem::take(raw), &null);
    let old_held_edges = std::mem::take(&mut raw.held_edges);
    for (k, tol_e) in old_held_edges {
        if emap[k] != usize::MAX {
            raw.held_edges.insert(emap[k], tol_e);
        }
    }
    *pre_replaced = pre_replaced
        .iter()
        .filter_map(|&k| (emap[k] != usize::MAX).then_some(emap[k]))
        .collect();
    // Surviving edges incident to the merged vertex no longer match their original STEP pcurves
    // at that end; drop their stale file pcurves so the builder projects onto the moved vertex.
    for (k, ed) in raw.edges.iter().enumerate() {
        if (ed.start == keep || ed.end == keep) && !pre_replaced.contains(&k) {
            pre_replaced.push(k);
        }
    }
    Some(Healed {
        moved: 0.5 * chord,
        at: mid,
        what: format!("edge #{edge_id}"),
        surfaces: 0.0,
    })
}

/// Nudges vertex `v` onto the meeting of its incident surfaces (within `max_move`) when `v`
/// itself sits farther from its faces than `MAX_SHARE * shortest_v`, so subsequent `midway()`
/// passes can pin incident edges to the improved corner.
fn try_snap_vertex(
    raw: &mut Raw,
    v: usize,
    shortest_v: f64,
    max_move: f64,
    pre_replaced: &mut Vec<usize>,
) -> Option<Healed> {
    let widened = |gap: f64| {
        if gap <= tol::LINEAR {
            tol::LINEAR
        } else {
            GAP_MARGIN * gap
        }
    };
    let budget = MAX_SHARE * shortest_v;
    let p = raw.points[v];
    let inc_edges: Vec<usize> = (0..raw.edges.len())
        .filter(|&e| raw.edges[e].start == v || raw.edges[e].end == v)
        .collect();
    let mut inc_faces: Vec<usize> = inc_edges
        .iter()
        .flat_map(|&e| raw.edges[e].faces.iter().copied())
        .collect();
    inc_faces.sort_unstable();
    inc_faces.dedup();
    if inc_faces.is_empty() {
        return None;
    }
    let cur_gap = inc_faces
        .iter()
        .map(|&f| surface_gap(&raw.faces[f].surface, p))
        .fold(0.0, f64::max);
    if widened(cur_gap) <= budget {
        return None;
    }
    let step_cap = max_move.min(budget).min(2.0 * cur_gap);
    let surfaces: Vec<&Surface> = inc_faces.iter().map(|&f| &raw.faces[f].surface).collect();
    let on: Vec<On> = surfaces.iter().map(|&s| On::Surface(s)).collect();
    let mut best: Option<(Point3, f64)> = None;
    if let Some((x, r)) = touching_centre(p, &surfaces)
        && x.dist(p) <= step_cap
    {
        best = Some((x, r));
    }
    let (nx, nw, _, solved) = nearest_meeting(p, &on, Some(step_cap));
    if solved && nx.dist(p) <= step_cap && best.is_none_or(|(_, r)| nw < r) {
        best = Some((nx, nw));
    }
    let (x, new_gap) = best?;
    if new_gap >= cur_gap || widened(new_gap) > budget || x.dist(p) <= tol::LINEAR {
        return None;
    }
    let moved = x.dist(p);
    raw.points[v] = x;
    for e in inc_edges {
        if !pre_replaced.contains(&e) {
            pre_replaced.push(e);
        }
    }
    Some(Healed {
        moved,
        at: x,
        what: format!("vertex #{}", raw.vertex_ids[v]),
        surfaces: 0.0,
    })
}

/// Collapses degenerate 2-edge strip faces whose two bounding edges connect the same two vertices
/// and either collapse onto the same 1-D curve in surface parameters (zero UV area) or stay within
/// a tiny micro-strip, sewing the two neighbouring faces directly across the better-fitting edge
/// (or its [`midway`] curve between the two neighbours).
fn collapse_degenerate_strip_faces(
    ctx: &Ctx,
    raw: &mut Raw,
    pre_replaced: &mut Vec<usize>,
    face_origin: &mut Vec<usize>,
) -> Option<Healed> {
    let mut moved: Option<Healed> = None;
    let use_ends = |r: &Raw, u: &super::topology::Use| {
        let ed = &r.edges[u.edge];
        if !u.reversed {
            (ed.start, ed.end)
        } else {
            (ed.end, ed.start)
        }
    };
    const MAX_COLLAPSES: usize = 64;
    for _ in 0..MAX_COLLAPSES {
        if ctx.poll().is_err() {
            break;
        }
        struct Pick {
            f: usize,
            keep: usize,
            keep_in_f_rev: bool,
            drop: usize,
            drop_in_f_rev: bool,
            drop_face: usize,
            new_curve: Option<Curve>,
            w3: f64,
            mid_pt: Point3,
            face_id: u64,
        }
        let mut choice: Option<Pick> = None;
        for f in 0..raw.faces.len() {
            let face = &raw.faces[f];
            if face.bounds.len() != 1 || !face.points.is_empty() || face.bounds[0].1.len() != 2 {
                continue;
            }
            let u0 = face.bounds[0].1[0];
            let u1 = face.bounds[0].1[1];
            let (e0, e1) = (u0.edge, u1.edge);
            if e0 == e1 {
                continue;
            }
            let (s0, t0) = use_ends(raw, &u0);
            let (s1, t1) = use_ends(raw, &u1);
            if s0 == t0 || s0 != t1 || t0 != s1 {
                continue;
            }
            let (ed0, ed1) = (&raw.edges[e0], &raw.edges[e1]);
            if ed0.faces.len() != 2 || ed1.faces.len() != 2 {
                continue;
            }
            let Some(fa) = ed0.faces.iter().copied().find(|&x| x != f) else {
                continue;
            };
            let Some(fb) = ed1.faces.iter().copied().find(|&x| x != f) else {
                continue;
            };
            if fa == fb {
                continue;
            }
            let (Some(r0), Some(r1)) = (file_range(raw, e0), file_range(raw, e1)) else {
                continue;
            };
            let chord = raw.points[s0].dist(raw.points[t0]);
            if chord <= tol::LINEAR {
                continue;
            }
            const N: usize = 8;
            let sample_use =
                |ed: &super::topology::RawEdge, r: (f64, f64), rev: bool| -> Vec<Point3> {
                    (0..=N)
                        .map(|k| {
                            let frac = k as f64 / N as f64;
                            let t = if !rev {
                                r.0 + (r.1 - r.0) * frac
                            } else {
                                r.1 - (r.1 - r.0) * frac
                            };
                            ed.curve.eval(t)
                        })
                        .collect()
                };
            let pts0 = sample_use(ed0, r0, u0.reversed);
            let pts1 = sample_use(ed1, r1, u1.reversed);
            let mid_pt = pts0[N / 2] + (pts1[N / 2] - pts0[N / 2]) * 0.5;
            // Parameterization-invariant 3D Hausdorff width between the two bounding edges.
            let mut w3 = 0.0_f64;
            for p in &pts0[1..N] {
                let d = pts1
                    .iter()
                    .map(|q| p.dist(*q))
                    .fold(f64::INFINITY, f64::min);
                w3 = w3.max(d);
            }
            for p in &pts1[1..N] {
                let d = pts0
                    .iter()
                    .map(|q| p.dist(*q))
                    .fold(f64::INFINITY, f64::min);
                w3 = w3.max(d);
            }
            let sf = &face.surface;
            let non_periodic = sf.u_period().is_none() && sf.v_period().is_none();
            let mut w_uv = f64::INFINITY;
            if non_periodic {
                let mut poly = Vec::with_capacity(2 * N);
                for p in &pts0[..N] {
                    poly.push(sf.project(*p));
                }
                for p in &pts1[..N] {
                    poly.push(sf.project(*p));
                }
                let mut twice_area = 0.0_f64;
                for i in 0..poly.len() {
                    let a = poly[i];
                    let b = poly[(i + 1) % poly.len()];
                    twice_area += a.x * b.y - b.x * a.y;
                }
                let uv_mid = sf.project(mid_pt);
                let (_, su, sv) = sf.d1(uv_mid.x, uv_mid.y);
                let area_mm2 = 0.5 * twice_area.abs() * su.cross(sv).norm();
                w_uv = area_mm2 / chord;
            }
            let zero_uv_needle = non_periodic && w_uv <= 1e-4 && w3 <= 0.05 && w3 <= 0.35 * chord;
            let micro_strip = chord <= 0.05 && w3 <= 5e-3 && w3 <= 0.25 * chord;
            // A non-periodic 2-edge strip whose surface pinches to a singular pole at an endpoint
            // (|su x sv| tiny relative to |su|*|sv| or tiny derivative norm) collapses to an
            // un-meshable needle when the degenerate pole edges are dropped.
            let pinched_pole = non_periodic && w3 <= 0.05 && w3 <= 0.35 * chord && {
                let is_pinched = |p: Point3| {
                    let uv = sf.project(p);
                    let (_, su, sv) = sf.d1(uv.x, uv.y);
                    let nu = su.norm();
                    let nv = sv.norm();
                    let area = su.cross(sv).norm();
                    nu <= 1e-3 || nv <= 1e-3 || area <= 1e-2 * nu * nv
                };
                is_pinched(raw.points[s0]) || is_pinched(raw.points[t0])
            };
            if !zero_uv_needle && !micro_strip && !pinched_pole {
                continue;
            }
            let face_id = face.id;
            let gap0 = curve_gap(&raw.edges[e0].curve, r0, &raw.faces[fa].surface).max(curve_gap(
                &raw.edges[e0].curve,
                r0,
                &raw.faces[fb].surface,
            ));
            let gap1 = curve_gap(&raw.edges[e1].curve, r1, &raw.faces[fa].surface).max(curve_gap(
                &raw.edges[e1].curve,
                r1,
                &raw.faces[fb].surface,
            ));
            let len0 = edge_length(&raw.edges[e0].curve, r0);
            let len1 = edge_length(&raw.edges[e1].curve, r1);
            let fb_has_e0 = raw.faces[fb]
                .bounds
                .iter()
                .any(|(_, us)| us.iter().any(|u| u.edge == e0));
            let fa_has_e1 = raw.faces[fa]
                .bounds
                .iter()
                .any(|(_, us)| us.iter().any(|u| u.edge == e1));
            struct SideOption {
                keep: usize,
                keep_rev: bool,
                drop: usize,
                drop_rev: bool,
                drop_face: usize,
                new_curve: Option<Curve>,
                gap: f64,
            }
            let try_side = |raw: &mut Raw,
                            keep: usize,
                            keep_rev: bool,
                            r_keep: (f64, f64),
                            len_keep: f64,
                            gap_keep: f64,
                            drop: usize,
                            drop_rev: bool,
                            drop_face: usize,
                            blocked: bool|
             -> Option<SideOption> {
                if blocked {
                    return None;
                }
                if gap_keep <= 0.05 && GAP_MARGIN * gap_keep <= MAX_SHARE * len_keep {
                    return Some(SideOption {
                        keep,
                        keep_rev,
                        drop,
                        drop_rev,
                        drop_face,
                        new_curve: None,
                        gap: gap_keep,
                    });
                }
                // Try refitting the surviving edge midway between the two neighbour surfaces.
                let old_faces = raw.edges[keep].faces.clone();
                for fi in &mut raw.edges[keep].faces {
                    if *fi == f {
                        *fi = drop_face;
                    }
                }
                let refit = midway(ctx, raw, keep, r_keep, gap_keep.max(w3));
                raw.edges[keep].faces = old_faces;
                if let Some((c, rm)) = refit {
                    let gm = curve_gap(&c, rm, &raw.faces[fa].surface).max(curve_gap(
                        &c,
                        rm,
                        &raw.faces[fb].surface,
                    ));
                    let lm = edge_length(&c, rm);
                    if gm <= 0.05 && GAP_MARGIN * gm <= MAX_SHARE * lm {
                        return Some(SideOption {
                            keep,
                            keep_rev,
                            drop,
                            drop_rev,
                            drop_face,
                            new_curve: Some(c),
                            gap: gm,
                        });
                    }
                }
                None
            };
            let opt0 = try_side(
                raw,
                e0,
                u0.reversed,
                r0,
                len0,
                gap0,
                e1,
                u1.reversed,
                fb,
                fb_has_e0,
            );
            let opt1 = try_side(
                raw,
                e1,
                u1.reversed,
                r1,
                len1,
                gap1,
                e0,
                u0.reversed,
                fa,
                fa_has_e1,
            );
            let pick = match (opt0, opt1) {
                (Some(a), Some(b)) => Some(if a.gap <= b.gap { a } else { b }),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            if let Some(opt) = pick {
                choice = Some(Pick {
                    f,
                    keep: opt.keep,
                    keep_in_f_rev: opt.keep_rev,
                    drop: opt.drop,
                    drop_in_f_rev: opt.drop_rev,
                    drop_face: opt.drop_face,
                    new_curve: opt.new_curve,
                    w3,
                    mid_pt,
                    face_id,
                });
                break;
            }
        }
        let Some(Pick {
            f,
            keep,
            keep_in_f_rev,
            drop,
            drop_in_f_rev,
            drop_face,
            new_curve,
            w3,
            mid_pt,
            face_id,
        }) = choice
        else {
            break;
        };
        if let Some(c) = new_curve {
            raw.edges[keep].curve = c;
            if !pre_replaced.contains(&keep) {
                pre_replaced.push(keep);
            }
        }
        for (_, uses) in &mut raw.faces[drop_face].bounds {
            for u in uses {
                if u.edge == drop {
                    u.edge = keep;
                    u.reversed = (u.reversed == drop_in_f_rev) ^ keep_in_f_rev;
                }
            }
        }
        for fi in &mut raw.edges[keep].faces {
            if *fi == f {
                *fi = drop_face;
            }
        }
        // Remove face `f` and remap face indices > f.
        raw.faces.remove(f);
        if f < face_origin.len() {
            face_origin.remove(f);
        }
        for shell in &mut raw.shells {
            shell.retain(|&fi| fi != f);
            for fi in shell {
                if *fi > f {
                    *fi -= 1;
                }
            }
        }
        for ed in &mut raw.edges {
            for fi in &mut ed.faces {
                if *fi > f {
                    *fi -= 1;
                }
            }
        }
        // Remove edge `drop` and remap edge indices > drop.
        raw.edges.remove(drop);
        for face in &mut raw.faces {
            for (_, uses) in &mut face.bounds {
                for u in uses {
                    if u.edge > drop {
                        u.edge -= 1;
                    }
                }
            }
        }
        let old_held = std::mem::take(&mut raw.held_edges);
        for (ei, tol_e) in old_held {
            if ei == drop {
                continue;
            }
            let ni = if ei > drop { ei - 1 } else { ei };
            raw.held_edges.insert(ni, tol_e);
        }
        *pre_replaced = pre_replaced
            .iter()
            .filter_map(|&ei| {
                if ei == drop {
                    None
                } else if ei > drop {
                    Some(ei - 1)
                } else {
                    Some(ei)
                }
            })
            .collect();
        moved = farther_move(
            moved,
            Some(Healed {
                moved: w3,
                at: mid_pt,
                what: format!("face #{face_id}"),
                surfaces: 0.0,
            }),
        );
    }
    moved
}

/// Snaps vertices that sit just off a surface pole (within the file's uncertainty) onto the
/// exact pole when doing so does not worsen their gap to any incident face or curve, so the pole's
/// degenerate parameter span is recognised without introducing sub-tolerance stub edges.
fn snap_near_pole_vertices(raw: &mut Raw, stated: Option<f64>) -> Option<Healed> {
    let limit = stated.unwrap_or(1e-5).clamp(tol::LINEAR, 1e-4);
    let mut moved: Option<Healed> = None;
    let n_faces = raw.faces.len();
    for f in 0..n_faces {
        let poles = super::topology::poles(&raw.faces[f].surface);
        if poles.is_empty() {
            continue;
        }
        let mut verts = Vec::new();
        for (_, uses) in &raw.faces[f].bounds {
            for u in uses {
                let ed = &raw.edges[u.edge];
                verts.push(ed.start);
                verts.push(ed.end);
            }
        }
        verts.sort_unstable();
        verts.dedup();
        for v in verts {
            let old_p = raw.points[v];
            let Some(pole) = poles.iter().copied().find(|&p| {
                let d = old_p.dist(p);
                d > tol::LINEAR && d <= limit
            }) else {
                continue;
            };
            let mut old_worst = 0.0_f64;
            let mut new_worst = 0.0_f64;
            let mut incident_faces = Vec::new();
            for ed in &raw.edges {
                if ed.start != v && ed.end != v {
                    continue;
                }
                let t_old = param_of(&ed.curve, old_p);
                let t_new = param_of(&ed.curve, pole);
                old_worst = old_worst.max(ed.curve.eval(t_old).dist(old_p));
                new_worst = new_worst.max(ed.curve.eval(t_new).dist(pole));
                incident_faces.extend_from_slice(&ed.faces);
            }
            incident_faces.sort_unstable();
            incident_faces.dedup();
            for fi in incident_faces {
                let s = &raw.faces[fi].surface;
                old_worst = old_worst.max(surface_gap(s, old_p));
                new_worst = new_worst.max(surface_gap(s, pole));
            }
            if new_worst <= old_worst.max(tol::LINEAR) {
                let shift = old_p.dist(pole);
                raw.points[v] = pole;
                moved = farther_move(
                    moved,
                    Some(Healed {
                        moved: shift,
                        at: pole,
                        what: format!("vertex #{}", raw.vertex_ids[v]),
                        surfaces: 0.0,
                    }),
                );
            }
        }
    }
    moved
}

/// Resolves tiny numerical overlaps at zero-angle tangent cusps between two circular arcs on a
/// planar face: when two nearly externally/internally tangent circles overlap by sub-micron noise
/// and their shared vertex sits on the overlapping side of the two circle-circle intersections,
/// moving the vertex to the diverging intersection point removes the interior wire crossing.
fn fix_tangent_circle_cusps(raw: &mut Raw) -> Option<Healed> {
    let mut moved: Option<Healed> = None;
    let use_ends = |r: &Raw, u: &super::topology::Use| {
        let ed = &r.edges[u.edge];
        if !u.reversed {
            (ed.start, ed.end)
        } else {
            (ed.end, ed.start)
        }
    };
    for f in 0..raw.faces.len() {
        let Surface::Plane(pl) = raw.faces[f].surface.clone() else {
            continue;
        };
        let bounds = raw.faces[f].bounds.clone();
        for (_, uses) in &bounds {
            let n = uses.len();
            if n < 2 {
                continue;
            }
            for i in 0..n {
                let ua = uses[i];
                let ub = uses[(i + 1) % n];
                if ua.edge == ub.edge {
                    continue;
                }
                let (_, v) = use_ends(raw, &ua);
                let (vb, _) = use_ends(raw, &ub);
                if v != vb {
                    continue;
                }
                let (Curve::Circle(ca), Curve::Circle(cb)) =
                    (&raw.edges[ua.edge].curve, &raw.edges[ub.edge].curve)
                else {
                    continue;
                };
                if ca.frame.z.cross(pl.frame.z).norm() > 1e-4
                    || cb.frame.z.cross(pl.frame.z).norm() > 1e-4
                {
                    continue;
                }
                let proj = |p: Point3| {
                    let d = p - pl.frame.origin;
                    Vec2::new(d.dot(pl.frame.x), d.dot(pl.frame.y))
                };
                let p_a = proj(ca.frame.origin);
                let p_b = proj(cb.frame.origin);
                let v2 = proj(raw.points[v]);
                let d = p_a.dist(p_b);
                if d <= 1e-6 {
                    continue;
                }
                let (ra, rb) = (ca.radius, cb.radius);
                let ext_overlap = d < ra + rb && (ra + rb) - d <= 1e-4;
                let int_overlap = d > (ra - rb).abs() && d - (ra - rb).abs() <= 1e-4;
                if !ext_overlap && !int_overlap {
                    continue;
                }
                let a_dist = (ra * ra - rb * rb + d * d) / (2.0 * d);
                let h = ((ra + a_dist) * (ra - a_dist)).max(0.0).sqrt();
                if h <= 1e-9 || 2.0 * h > 5e-3 {
                    continue;
                }
                let u = (p_b - p_a) * (1.0 / d);
                let perp = Vec2::new(-u.y, u.x);
                let mid = p_a + u * a_dist;
                let q1 = mid + perp * h;
                let q2 = mid - perp * h;
                let (Some(ra_rng), Some(rb_rng)) =
                    (file_range(raw, ua.edge), file_range(raw, ub.edge))
                else {
                    continue;
                };
                // Unit 2D tangent leaving `v` along `ua` (backward) and along `ub` (forward).
                let away =
                    |ed_idx: usize, rng: (f64, f64), leave_from_start: bool| -> Option<Vec2> {
                        let dt = (rng.1 - rng.0) * 1e-3;
                        let (t0, t1) = if leave_from_start {
                            (rng.0, rng.0 + dt)
                        } else {
                            (rng.1, rng.1 - dt)
                        };
                        let dv = proj(raw.edges[ed_idx].curve.eval(t1))
                            - proj(raw.edges[ed_idx].curve.eval(t0));
                        let len = dv.norm();
                        (len > 1e-12).then_some(dv * (1.0 / len))
                    };
                // `ua` ends at `v`, so leaving `v` into `ua` goes backward along `ua`:
                // if `!ua.reversed`, `v == ed.end` (leave from end -> false); else leave from start.
                let Some(ta_dir) = away(ua.edge, ra_rng, ua.reversed) else {
                    continue;
                };
                // `ub` starts at `v`, so leaving `v` into `ub` goes forward along `ub`:
                // if `!ub.reversed`, `v == ed.start` (leave from start -> true); else leave from end.
                let Some(tb_dir) = away(ub.edge, rb_rng, !ub.reversed) else {
                    continue;
                };
                if ta_dir.dot(tb_dir) <= 0.999 {
                    continue;
                }
                let dir_sum = ta_dir + tb_dir;
                let dir = dir_sum * (1.0 / dir_sum.norm());
                let s1 = (q1 - v2).dot(dir);
                let s2 = (q2 - v2).dot(dir);
                let (q_best, s_best) = if s1 >= s2 { (q1, s1) } else { (q2, s2) };
                if s_best <= 1e-7 || q_best.dist(v2) > 5e-3 {
                    continue;
                }
                let p_new = pl.frame.origin + pl.frame.x * q_best.x + pl.frame.y * q_best.y;
                let shift = raw.points[v].dist(p_new);
                raw.points[v] = p_new;
                moved = farther_move(
                    moved,
                    Some(Healed {
                        moved: shift,
                        at: p_new,
                        what: format!("vertex #{}", raw.vertex_ids[v]),
                        surfaces: 0.0,
                    }),
                );
            }
        }
    }
    moved
}

/// Zips localized inverted bowtie tips on non-periodic faces where two adjacent manifold boundary
/// edges meeting at a shared vertex cross each other in UV space close to that vertex, sewing the
/// two neighbouring faces directly along the zipped tail.
fn zip_crossed_face_tips(
    ctx: &Ctx,
    raw: &mut Raw,
    pre_replaced: &mut Vec<usize>,
) -> Option<Healed> {
    let mut moved: Option<Healed> = None;
    let use_ends = |r: &Raw, u: &super::topology::Use| {
        let ed = &r.edges[u.edge];
        if !u.reversed {
            (ed.start, ed.end)
        } else {
            (ed.end, ed.start)
        }
    };
    let seg_cross = |a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2| -> Option<(f64, f64)> {
        let da = a1 - a0;
        let db = b1 - b0;
        let denom = da.x * db.y - da.y * db.x;
        if denom.abs() <= 1e-14 {
            return None;
        }
        let c = b0 - a0;
        let s = (c.x * db.y - c.y * db.x) / denom;
        let t = (c.x * da.y - c.y * da.x) / denom;
        if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
            Some((s, t))
        } else {
            None
        }
    };
    const MAX_ZIPS: usize = 16;
    for _ in 0..MAX_ZIPS {
        if ctx.poll().is_err() {
            break;
        }
        struct ZipPick {
            f: usize,
            v: usize,
            ea: usize,
            eb: usize,
            fa: usize,
            fb: usize,
            ta: f64,
            tb: f64,
            p_mid: Point3,
            keep_a_tail: bool,
            gap: f64,
            face_id: u64,
        }
        let mut choice: Option<ZipPick> = None;
        'faces: for f in 0..raw.faces.len() {
            let face = &raw.faces[f];
            if face.bounds.len() != 1 || !face.points.is_empty() {
                continue;
            }
            let sf = &face.surface;
            if sf.u_period().is_some() || sf.v_period().is_some() {
                continue;
            }
            let uses = &face.bounds[0].1;
            let n = uses.len();
            if n < 3 {
                continue;
            }
            for i in 0..n {
                let ua = uses[i];
                let ub = uses[(i + 1) % n];
                let (ea, eb) = (ua.edge, ub.edge);
                if ea == eb {
                    continue;
                }
                let (_, v) = use_ends(raw, &ua);
                let (vb, _) = use_ends(raw, &ub);
                if v != vb {
                    continue;
                }
                let (eda, edb) = (&raw.edges[ea], &raw.edges[eb]);
                if eda.start == eda.end
                    || edb.start == edb.end
                    || eda.faces.len() != 2
                    || edb.faces.len() != 2
                {
                    continue;
                }
                let Some(fa) = eda.faces.iter().copied().find(|&x| x != f) else {
                    continue;
                };
                let Some(fb) = edb.faces.iter().copied().find(|&x| x != f) else {
                    continue;
                };
                if fa == fb {
                    continue;
                }
                let (Some(ra), Some(rb)) = (file_range(raw, ea), file_range(raw, eb)) else {
                    continue;
                };
                // Sample going AWAY from `v`:
                // `ua` ends at `v`, so leaving `v` into `ua`: if `!ua.reversed` start at `ra.1` -> `ra.0`; else `ra.0` -> `ra.1`.
                // `ub` starts at `v`, so leaving `v` into `ub`: if `!ub.reversed` start at `rb.0` -> `rb.1`; else `rb.1` -> `rb.0`.
                const M: usize = 32;
                let sample_away = |ed: &super::topology::RawEdge,
                                   r: (f64, f64),
                                   from_start: bool|
                 -> Vec<(f64, Vec2)> {
                    let span = (r.1 - r.0) * 0.45;
                    (0..=M)
                        .map(|k| {
                            let frac = k as f64 / M as f64;
                            let t = if from_start {
                                r.0 + span * frac
                            } else {
                                r.1 - span * frac
                            };
                            (t, sf.project(ed.curve.eval(t)))
                        })
                        .collect()
                };
                let sa = sample_away(eda, ra, ua.reversed);
                let sb = sample_away(edb, rb, !ub.reversed);
                let mut best: Option<(usize, f64, f64)> = None;
                for ia in 0..M {
                    for ib in 0..M {
                        if ia == 0 && ib == 0 {
                            continue;
                        }
                        if let Some((pa_f, pb_f)) =
                            seg_cross(sa[ia].1, sa[ia + 1].1, sb[ib].1, sb[ib + 1].1)
                        {
                            let ta = sa[ia].0 + (sa[ia + 1].0 - sa[ia].0) * pa_f;
                            let tb = sb[ib].0 + (sb[ib + 1].0 - sb[ib].0) * pb_f;
                            let score = ia + ib;
                            if best.is_none_or(|b| score > b.0) {
                                best = Some((score, ta, tb));
                            }
                        }
                    }
                }
                let Some((_, ta, tb)) = best else {
                    continue;
                };
                if (ta - ra.0).min(ra.1 - ta) <= 1e-9 * (ra.1 - ra.0)
                    || (tb - rb.0).min(rb.1 - tb) <= 1e-9 * (rb.1 - rb.0)
                {
                    continue;
                }
                let pa3 = eda.curve.eval(ta);
                let pb3 = edb.curve.eval(tb);
                if pa3.dist(raw.points[v]) <= 1e-4 || pb3.dist(raw.points[v]) <= 1e-4 {
                    continue;
                }
                let cross_gap = pa3.dist(pb3);
                if cross_gap > 0.05 {
                    continue;
                }
                let p_mid = pa3 + (pb3 - pa3) * 0.5;
                let tail_len = p_mid.dist(raw.points[v]);
                if tail_len <= 1e-3 || tail_len > 5.0 {
                    continue;
                }
                let ta_range = if ua.reversed { (ra.0, ta) } else { (ta, ra.1) };
                let tb_range = if !ub.reversed { (rb.0, tb) } else { (tb, rb.1) };
                let gap_a = curve_gap(&eda.curve, ta_range, &raw.faces[fa].surface).max(curve_gap(
                    &eda.curve,
                    ta_range,
                    &raw.faces[fb].surface,
                ));
                let gap_b = curve_gap(&edb.curve, tb_range, &raw.faces[fa].surface).max(curve_gap(
                    &edb.curve,
                    tb_range,
                    &raw.faces[fb].surface,
                ));
                let best_gap = gap_a.min(gap_b);
                if best_gap > 0.05 {
                    continue;
                }
                choice = Some(ZipPick {
                    f,
                    v,
                    ea,
                    eb,
                    fa,
                    fb,
                    ta,
                    tb,
                    p_mid,
                    keep_a_tail: gap_a <= gap_b,
                    gap: best_gap.max(cross_gap),
                    face_id: face.id,
                });
                break 'faces;
            }
        }
        let Some(ZipPick {
            f,
            v,
            ea,
            eb,
            fa,
            fb,
            ta,
            tb,
            p_mid,
            keep_a_tail,
            gap,
            face_id,
        }) = choice
        else {
            break;
        };
        let (va, half_a) = super::topology::split_read_edge(raw, ea, ta);
        let tail_a = if raw.edges[ea].start == v || raw.edges[ea].end == v {
            ea
        } else {
            half_a
        };
        let (vb, half_b) = super::topology::split_read_edge(raw, eb, tb);
        let tail_b = if raw.edges[eb].start == v || raw.edges[eb].end == v {
            eb
        } else {
            half_b
        };
        // Merge split vertices `va` and `vb` into `va` at `p_mid`, and remove `vb`.
        raw.points[va] = p_mid;
        for ed in &mut raw.edges {
            if ed.start == vb {
                ed.start = va;
            }
            if ed.end == vb {
                ed.end = va;
            }
        }
        for face in &mut raw.faces {
            for pv in &mut face.points {
                if *pv == vb {
                    *pv = va;
                }
            }
        }
        // Remove `tail_a` and `tail_b` from face `f`.
        for (_, uses) in &mut raw.faces[f].bounds {
            uses.retain(|u| u.edge != tail_a && u.edge != tail_b);
        }
        raw.edges[tail_a].faces.retain(|&fi| fi != f);
        raw.edges[tail_b].faces.retain(|&fi| fi != f);
        // Sew `fa` and `fb` directly across `keep_tail`, dropping `drop_tail`.
        let (keep_tail, drop_tail, drop_face) = if keep_a_tail {
            (tail_a, tail_b, fb)
        } else {
            (tail_b, tail_a, fa)
        };
        let (drop_start, drop_end) = (raw.edges[drop_tail].start, raw.edges[drop_tail].end);
        let keep_start = raw.edges[keep_tail].start;
        for (_, uses) in &mut raw.faces[drop_face].bounds {
            for u in uses {
                if u.edge == drop_tail {
                    let want_s = if !u.reversed { drop_start } else { drop_end };
                    u.edge = keep_tail;
                    u.reversed = keep_start != want_s;
                }
            }
        }
        raw.edges[keep_tail].faces.push(drop_face);
        // Mark split edges as replaced so stale pcurves are dropped if needed.
        for ei in [ea, half_a, eb, half_b] {
            if !pre_replaced.contains(&ei) {
                pre_replaced.push(ei);
            }
        }
        // Remove `drop_tail` and remap edge indices > `drop_tail`.
        raw.edges.remove(drop_tail);
        for face in &mut raw.faces {
            for (_, uses) in &mut face.bounds {
                for u in uses {
                    if u.edge > drop_tail {
                        u.edge -= 1;
                    }
                }
            }
        }
        let old_held = std::mem::take(&mut raw.held_edges);
        for (ei, tol_e) in old_held {
            if ei == drop_tail {
                continue;
            }
            let ni = if ei > drop_tail { ei - 1 } else { ei };
            raw.held_edges.insert(ni, tol_e);
        }
        *pre_replaced = pre_replaced
            .iter()
            .filter_map(|&ei| {
                if ei == drop_tail {
                    None
                } else if ei > drop_tail {
                    Some(ei - 1)
                } else {
                    Some(ei)
                }
            })
            .collect();
        // Remove unused vertex `vb` and remap vertex indices > `vb`.
        raw.points.remove(vb);
        raw.vertex_ids.remove(vb);
        if vb < raw.vertex_sources.len() {
            raw.vertex_sources.remove(vb);
        }
        for ed in &mut raw.edges {
            if ed.start > vb {
                ed.start -= 1;
            }
            if ed.end > vb {
                ed.end -= 1;
            }
        }
        for face in &mut raw.faces {
            for pv in &mut face.points {
                if *pv > vb {
                    *pv -= 1;
                }
            }
        }
        let old_vheld = std::mem::take(&mut raw.held);
        for (vi, tol_v) in old_vheld {
            if vi == vb {
                continue;
            }
            let ni = if vi > vb { vi - 1 } else { vi };
            raw.held.insert(ni, tol_v);
        }
        moved = farther_move(
            moved,
            Some(Healed {
                moved: gap,
                at: p_mid,
                what: format!("face #{face_id}"),
                surfaces: 0.0,
            }),
        );
    }
    moved
}

/// Keeps a solid's geometry as the file has it where healing could not make it meet within
/// [`tol::LINEAR`]: each edge and vertex that misses its faces by more gets a local tolerance that
/// holds the gap it measures, as the exporting system's own does. What the file states as its
/// uncertainty does not bound that: exporters write gaps wider than they state. An edge that
/// misses by more than `stated`, or too far for a short edge meeting it to hold, takes a curve
/// [`midway`] between its faces where that one misses by less; a file pcurve looser than a short
/// edge at its ends can hold is dropped so the builder projects the 3-D curve instead. A short
/// edge whose ends lie closer than its own tolerance allows (within `stated`) collapses into one
/// vertex, and a long edge whose interior gap would inflate a short-edge vertex splits near that
/// vertex so each piece carries its own local tolerance. A tolerance past [`MAX_SHARE`] of an edge
/// it holds is an error.
///
/// Polls `ctx` at each edge and vertex, and gives up at a cancel, which its caller's next poll
/// reports.
pub(super) fn tolerate(
    ctx: &Ctx,
    raw: &mut Raw,
    stated: Option<f64>,
) -> std::result::Result<Tolerated, String> {
    tolerate_with(ctx, raw, stated, false, true)
}

pub(super) fn tolerate_with(
    ctx: &Ctx,
    raw: &mut Raw,
    stated: Option<f64>,
    preserve: bool,
    repair_topology: bool,
) -> std::result::Result<Tolerated, String> {
    const MAX_ROUNDS: usize = 64;
    let collapse_limit = stated.unwrap_or(1e-2).min(MAX_HEAL);
    let mut pre_replaced: Vec<usize> = Vec::new();
    let mut face_origin: Vec<usize> = (0..raw.faces.len()).collect();
    let mut extra_moved: Option<Healed> = if repair_topology {
        let mut m = snap_near_pole_vertices(raw, stated);
        m = farther_move(m, fix_tangent_circle_cusps(raw));
        m = farther_move(m, zip_crossed_face_tips(ctx, raw, &mut pre_replaced));
        farther_move(
            m,
            collapse_degenerate_strip_faces(ctx, raw, &mut pre_replaced, &mut face_origin),
        )
    } else {
        None
    };
    let widened = |gap: f64| {
        if gap <= tol::LINEAR {
            tol::LINEAR
        } else {
            GAP_MARGIN * gap
        }
    };
    let preserve_cap = preserve_tolerance_cap(stated, raw.ours);
    let mut force_midway_ids: BTreeSet<u64> = BTreeSet::new();
    'round: for round in 0..MAX_ROUNDS {
        let pass_file = raw.clone();
        let mut ranges = Vec::with_capacity(raw.edges.len());
        let mut replaced: Vec<usize> = pre_replaced.clone();
        let mut dropped_pcurves = Vec::new();
        let mut edges = Vec::with_capacity(raw.edges.len());
        let mut vertices = vec![tol::LINEAR; raw.points.len()];
        let v_room = if preserve {
            Some(same_shell_vertex_room(raw, preserve_cap))
        } else {
            None
        };
        let mut file_ranges = Vec::with_capacity(raw.edges.len());
        let mut file_shortest = v_room
            .clone()
            .unwrap_or_else(|| vec![f64::INFINITY; raw.points.len()]);
        for e in 0..raw.edges.len() {
            if ctx.poll().is_err() {
                return Err(CANCELED.into());
            }
            let Some(r) = file_range_with(raw, e, preserve) else {
                return Err(format!(
                    "edge #{} has no stretch between its vertices",
                    raw.edges[e].id
                ));
            };
            let length = edge_length(&raw.edges[e].curve, r);
            let edge = &raw.edges[e];
            file_shortest[edge.start] = file_shortest[edge.start].min(length);
            file_shortest[edge.end] = file_shortest[edge.end].min(length);
            file_ranges.push((r, length));
        }
        let mut shortest = v_room
            .clone()
            .unwrap_or_else(|| vec![f64::INFINITY; raw.points.len()]);
        for e in 0..raw.edges.len() {
            if ctx.poll().is_err() {
                return Err(CANCELED.into());
            }
            let (mut r, mut length) = file_ranges[e];
            let mut faces = raw.edges[e].faces.clone();
            faces.sort_unstable();
            faces.dedup();
            let nbr_limit = length
                .min(file_shortest[raw.edges[e].start])
                .min(file_shortest[raw.edges[e].end]);
            let limit =
                if preserve && raw.edges[e].id != 0 && !force_midway_ids.contains(&raw.edges[e].id)
                {
                    length
                } else {
                    nbr_limit
                };
            let too_wide = |g: f64| {
                let t = widened(g);
                t > tol::LINEAR && t > MAX_SHARE * limit
            };
            let already_replaced = pre_replaced.contains(&e);
            let (kept_pg, dropped, pc_gaps) = if already_replaced {
                (0.0, Vec::new(), Vec::new())
            } else {
                pcurve_gaps(raw, e, &faces, r, stated, preserve, too_wide)
            };
            let mut gap = faces
                .iter()
                .map(|&f| {
                    if already_replaced {
                        curve_gap(&raw.edges[e].curve, r, &raw.faces[f].surface)
                    } else {
                        curve_gap_with(&raw.edges[e].curve, r, &raw.faces[f].surface, |t| {
                            file_distance(raw, e, f, r, t, &dropped, true, preserve)
                                .unwrap_or(f64::INFINITY)
                        })
                    }
                })
                .fold(0.0, f64::max);
            let end_gap = raw.edges[e]
                .curve
                .eval(r.0)
                .dist(raw.points[raw.edges[e].start])
                .max(
                    raw.edges[e]
                        .curve
                        .eval(r.1)
                        .dist(raw.points[raw.edges[e].end]),
                );
            let mut replaced_now = false;
            let try_accept = |raw: &mut Raw,
                              c: Curve,
                              rm: (f64, f64),
                              r: &mut (f64, f64),
                              gap: &mut f64,
                              length: &mut f64,
                              replaced: &mut Vec<usize>,
                              replaced_now: &mut bool| {
                let gm = faces
                    .iter()
                    .map(|&f| curve_gap(&c, rm, &raw.faces[f].surface))
                    .fold(0.0, f64::max);
                let new_end_gap = c
                    .eval(rm.0)
                    .dist(raw.points[raw.edges[e].start])
                    .max(c.eval(rm.1).dist(raw.points[raw.edges[e].end]));
                if gm.max(new_end_gap) < gap.max(end_gap) {
                    *r = rm;
                    *gap = gm;
                    *length = edge_length(&c, rm);
                    if !already_replaced {
                        replaced.push(e);
                    }
                    *replaced_now = true;
                    raw.edges[e].curve = c;
                    true
                } else {
                    false
                }
            };
            if (if preserve {
                gap <= preserve_cap
            } else {
                gap <= stated.unwrap_or(tol::LINEAR)
            }) && !too_wide(gap)
                && too_wide(end_gap)
                && raw.edges[e].start != raw.edges[e].end
            {
                let mut ts = sample_params(&raw.edges[e].curve, r, 8);
                ts.sort_by(f64::total_cmp);
                ts.dedup_by(|x, y| (*x - *y).abs() <= 1e-9 * (r.1 - r.0));
                if ts.len() >= 2 {
                    let last = ts.len() - 1;
                    let pts: Vec<Point3> = ts
                        .iter()
                        .enumerate()
                        .map(|(i, &t)| match i {
                            0 => raw.points[raw.edges[e].start],
                            i if i == last => raw.points[raw.edges[e].end],
                            _ => raw.edges[e].curve.eval(t),
                        })
                        .collect();
                    if let Ok(sp) = BSpline::interpolate(&pts) {
                        let c = Curve::BSpline(sp);
                        let rm = c.domain();
                        try_accept(
                            raw,
                            c,
                            rm,
                            &mut r,
                            &mut gap,
                            &mut length,
                            &mut replaced,
                            &mut replaced_now,
                        );
                    }
                }
            }
            let needs_midway = if preserve {
                gap > preserve_cap || too_wide(gap.max(end_gap))
            } else {
                gap > stated.unwrap_or(tol::LINEAR) || too_wide(gap.max(end_gap))
            };
            if !replaced_now
                && needs_midway
                && let Some((c, rm)) = midway(ctx, raw, e, r, gap.max(end_gap))
            {
                try_accept(
                    raw,
                    c,
                    rm,
                    &mut r,
                    &mut gap,
                    &mut length,
                    &mut replaced,
                    &mut replaced_now,
                );
            }
            if !already_replaced && !replaced_now {
                gap = gap.max(kept_pg);
                dropped_pcurves.extend(dropped.into_iter().map(|idx| (e, idx)));
            }
            let t = widened(gap);
            if !already_replaced && !replaced_now {
                for &(idx, pc_gap) in &pc_gaps {
                    if (!pc_gap.is_finite() || pc_gap > t) && !dropped_pcurves.contains(&(e, idx)) {
                        dropped_pcurves.push((e, idx));
                    }
                }
            }
            if t > tol::LINEAR && t > MAX_SHARE * length {
                if repair_topology && round + 1 < MAX_ROUNDS {
                    extra_moved =
                        farther_move(extra_moved, movement(&pass_file, raw, &BTreeSet::new()));
                    pre_replaced = replaced;
                    if let Some(m) =
                        try_collapse_short_edge(raw, e, collapse_limit, &mut pre_replaced)
                    {
                        extra_moved = farther_move(extra_moved, Some(m));
                        continue 'round;
                    }
                }
                return Err(format!(
                    "edge #{} misses its faces by {gap:.1e} mm, too far for an edge {length:.1e} mm long",
                    raw.edges[e].id
                ));
            }
            let edge = &raw.edges[e];
            for (v, at) in [(edge.start, r.0), (edge.end, r.1)] {
                let p = raw.points[v];
                let far = faces
                    .iter()
                    .map(|&f| surface_gap(&raw.faces[f].surface, p))
                    .fold(edge.curve.eval(at).dist(p), f64::max);
                vertices[v] = vertices[v].max(t).max(widened(far));
                shortest[v] = shortest[v].min(length);
            }
            ranges.push(r);
            edges.push(t);
        }
        // Measure movement before any edge split so replaced curves are sampled over their full span.
        let pass_moved = movement(&pass_file, raw, &BTreeSet::new());
        let orig_vertices = vertices.len();
        for v in 0..orig_vertices {
            if ctx.poll().is_err() {
                return Err(CANCELED.into());
            }
            if vertices[v] > tol::LINEAR
                && vertices[v] > MAX_SHARE * shortest[v]
                && try_split_for_vertex(
                    raw,
                    v,
                    stated,
                    preserve,
                    &mut ranges,
                    &mut edges,
                    &mut replaced,
                    &mut dropped_pcurves,
                    &shortest,
                )
            {
                let refreshed = if preserve {
                    Some(same_shell_vertex_room(raw, preserve_cap))
                } else {
                    None
                };
                (vertices, shortest) =
                    recompute_vertices(raw, &ranges, &edges, refreshed.as_deref());
            }
        }
        if preserve && round + 1 < MAX_ROUNDS {
            let mut added_force = false;
            for (v, &t) in vertices.iter().enumerate() {
                if t > tol::LINEAR && t > MAX_SHARE * shortest[v] {
                    let v_budget = MAX_SHARE * shortest[v];
                    for (ie, ed) in raw.edges.iter().enumerate() {
                        if (ed.start == v || ed.end == v) && ed.id != 0 {
                            let r_ie = ranges[ie];
                            let at = if ed.start == v { r_ie.0 } else { r_ie.1 };
                            let end_d = widened(ed.curve.eval(at).dist(raw.points[v]));
                            if (edges[ie] > v_budget || end_d > v_budget)
                                && force_midway_ids.insert(ed.id)
                            {
                                added_force = true;
                            }
                        }
                    }
                }
            }
            if added_force {
                *raw = pass_file;
                continue 'round;
            }
        }
        for (v, &t) in vertices.iter().enumerate() {
            if ctx.poll().is_err() {
                return Err(CANCELED.into());
            }
            if t > tol::LINEAR && t > MAX_SHARE * shortest[v] {
                if repair_topology && round + 1 < MAX_ROUNDS {
                    let mut next_replaced = replaced.clone();
                    if let Some(m) =
                        try_snap_vertex(raw, v, shortest[v], collapse_limit, &mut next_replaced)
                    {
                        extra_moved = farther_move(extra_moved, farther_move(pass_moved, Some(m)));
                        pre_replaced = next_replaced;
                        continue 'round;
                    }
                }
                return Err(format!(
                    "vertex #{} lies {:.1e} mm off its edges and faces, too far for an edge {:.1e} mm \
                     long that ends at it",
                    raw.vertex_ids[v],
                    t / GAP_MARGIN,
                    shortest[v]
                ));
            }
        }
        if repair_topology {
            // If tolerant curve replacement collapsed any 2-edge strip onto a zero-area UV needle,
            // collapse that strip now and re-verify the remaining topology.
            let mut next_pre = pre_replaced.clone();
            for &e in &replaced {
                if !next_pre.contains(&e) {
                    next_pre.push(e);
                }
            }
            if let Some(m) =
                collapse_degenerate_strip_faces(ctx, raw, &mut next_pre, &mut face_origin)
            {
                pre_replaced = next_pre;
                extra_moved = farther_move(extra_moved, farther_move(pass_moved, Some(m)));
                continue 'round;
            }
        }
        return Ok(Tolerated {
            ranges,
            replaced,
            dropped_pcurves,
            face_origin,
            vertices,
            edges,
            moved: farther_move(extra_moved, pass_moved),
        });
    }
    Err(String::from("tolerant healing did not converge"))
}

/// Measures every original edge in `before` whose 3-D curve was replaced, whose endpoint vertices
/// moved, or that was collapsed/removed in `after` by more than [`tol::LINEAR`].
pub(super) fn measure_refitted_edges(
    before: &Raw,
    after: &Raw,
    after_ranges: &[(f64, f64)],
    default_reason: &str,
) -> Vec<RawRefittedEdge> {
    let dist_to_curve = |c: &Curve, r: (f64, f64), p: Point3| -> f64 {
        let t = if r.1 > r.0 && r.0.is_finite() && r.1.is_finite() {
            c.project(p, r.0, r.1)
        } else {
            param_of(c, p)
        };
        c.eval(t).dist(p)
    };
    let mut groups: Vec<(u64, Vec<usize>)> = Vec::new();
    let mut group_idx: std::collections::BTreeMap<u64, usize> = std::collections::BTreeMap::new();
    for (ei, orig) in before.edges.iter().enumerate() {
        if orig.id == 0 || orig.sources.is_empty() {
            continue;
        }
        if let Some(&gi) = group_idx.get(&orig.id) {
            groups[gi].1.push(ei);
        } else {
            group_idx.insert(orig.id, groups.len());
            groups.push((orig.id, vec![ei]));
        }
    }
    let mut out = Vec::new();
    for (step_id, before_pieces) in groups {
        let before_ranges: Vec<(f64, f64)> = before_pieces
            .iter()
            .map(|&bi| {
                file_range_with(before, bi, true).unwrap_or_else(|| before.edges[bi].curve.domain())
            })
            .collect();
        let (ps, second, closed, outer_targets) = if let [only_bi] = before_pieces.as_slice() {
            let orig = &before.edges[*only_bi];
            let orig_r = before_ranges[0];
            let p0 = before.points[orig.start];
            let p1 = before.points[orig.end];
            let is_closed = orig.start == orig.end;
            let sec = if is_closed && orig_r.0.is_finite() && orig_r.1.is_finite() {
                orig.curve.eval(0.5 * (orig_r.0 + orig_r.1))
            } else {
                p1
            };
            let targets = if is_closed { Vec::new() } else { vec![p0, p1] };
            (p0, sec, is_closed, targets)
        } else {
            // Edge was pre-split during STEP topological read (e.g. across a seam); find open chain
            // outer endpoints (odd-degree vertices across `before_pieces`).
            let mut v_counts: std::collections::BTreeMap<usize, usize> =
                std::collections::BTreeMap::new();
            for &bi in &before_pieces {
                *v_counts.entry(before.edges[bi].start).or_insert(0) += 1;
                *v_counts.entry(before.edges[bi].end).or_insert(0) += 1;
            }
            let odd: Vec<Point3> = v_counts
                .into_iter()
                .filter(|&(_, cnt)| cnt % 2 == 1)
                .map(|(vi, _)| before.points[vi])
                .collect();
            if odd.len() >= 2 {
                (odd[0], odd[1], false, odd)
            } else {
                let first_e = &before.edges[before_pieces[0]];
                let second_e = &before.edges[before_pieces[1]];
                let p0 = before.points[first_e.start];
                let p1 = if before.points[first_e.end].dist(p0) > tol::LINEAR {
                    before.points[first_e.end]
                } else {
                    before.points[second_e.end]
                };
                (p0, p1, true, Vec::new())
            }
        };
        let pieces: Vec<usize> = (0..after.edges.len())
            .filter(|&ai| {
                after.edges[ai].id == step_id
                    || after.edges[ai].sources.iter().any(|s| s.step_id == step_id)
            })
            .collect();
        if pieces.is_empty() {
            let mut moved = if closed { 0.0 } else { ps.dist(second) };
            for (&bi, &br) in before_pieces.iter().zip(&before_ranges) {
                let bc = &before.edges[bi];
                moved = moved.max(before.points[bc.start].dist(before.points[bc.end]));
                if br.0.is_finite() && br.1.is_finite() && br.1 > br.0 {
                    let mid = bc.curve.eval(0.5 * (br.0 + br.1));
                    let nearest = after
                        .points
                        .iter()
                        .map(|q| q.dist(mid))
                        .fold(f64::INFINITY, f64::min);
                    if nearest.is_finite() {
                        moved = moved.max(nearest);
                    }
                }
            }
            if moved > tol::LINEAR {
                out.push(RawRefittedEdge {
                    edge_step_id: step_id,
                    endpoints: [ps, second],
                    closed,
                    moved,
                    reason: "collapsed degenerate or sub-tolerance edge".into(),
                });
            }
            continue;
        }
        let exact_piecewise_match =
            pieces.len() == before_pieces.len()
                && before_pieces.iter().zip(&before_ranges).zip(&pieces).all(
                    |((&bi, &br), &ai)| {
                        let be = &before.edges[bi];
                        let ae = &after.edges[ai];
                        let ar = after_ranges[ai];
                        let same_trim = !br.0.is_finite()
                            || !br.1.is_finite()
                            || !ar.0.is_finite()
                            || !ar.1.is_finite()
                            || (be.curve.eval(br.0).dist(ae.curve.eval(ar.0)) <= tol::LINEAR
                                && be.curve.eval(br.1).dist(ae.curve.eval(ar.1)) <= tol::LINEAR);
                        ae.curve == be.curve
                            && same_trim
                            && after.points[ae.start] == before.points[be.start]
                            && after.points[ae.end] == before.points[be.end]
                    },
                );
        if exact_piecewise_match {
            continue;
        }
        let all_from_orig_curves = pieces.iter().all(|&ai| {
            before_pieces
                .iter()
                .any(|&bi| after.edges[ai].curve == before.edges[bi].curve)
        });
        let mut before_ends = Vec::with_capacity(2 * before_pieces.len());
        for &bi in &before_pieces {
            before_ends.push(before.points[before.edges[bi].start]);
            before_ends.push(before.points[before.edges[bi].end]);
        }
        let mut after_ends = Vec::with_capacity(2 * pieces.len());
        let mut after_curve_ends = Vec::with_capacity(2 * pieces.len());
        for &ai in &pieces {
            after_ends.push(after.points[after.edges[ai].start]);
            after_ends.push(after.points[after.edges[ai].end]);
            let ar = after_ranges[ai];
            if ar.0.is_finite() && ar.1.is_finite() {
                after_curve_ends.push(after.edges[ai].curve.eval(ar.0));
                after_curve_ends.push(after.edges[ai].curve.eval(ar.1));
            }
        }
        let before_trim_covered = before_pieces.iter().zip(&before_ranges).all(|(&bi, &br)| {
            !br.0.is_finite()
                || !br.1.is_finite()
                || [
                    before.edges[bi].curve.eval(br.0),
                    before.edges[bi].curve.eval(br.1),
                ]
                .into_iter()
                .all(|p| after_curve_ends.iter().any(|q| q.dist(p) <= tol::LINEAR))
        });
        let dist_to_before = |p: Point3| -> f64 {
            before_pieces
                .iter()
                .zip(&before_ranges)
                .map(|(&bi, &br)| dist_to_curve(&before.edges[bi].curve, br, p))
                .fold(f64::INFINITY, f64::min)
        };
        if all_from_orig_curves
            && before_trim_covered
            && before_ends.iter().all(|bp| after_ends.contains(bp))
            && after_ends
                .iter()
                .all(|&q| before_ends.contains(&q) || dist_to_before(q) <= tol::LINEAR)
        {
            continue;
        }
        let dense_samples = |c: &Curve, r: (f64, f64)| -> Vec<f64> {
            let mut ts = sample_params(c, r, 8);
            ts.extend((0..=32).map(|k| r.0 + (r.1 - r.0) * (k as f64 / 32.0)));
            ts.sort_by(f64::total_cmp);
            ts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * (r.1 - r.0).abs().max(1.0));
            ts
        };
        let mut moved = 0.0_f64;
        for (&bi, &br) in before_pieces.iter().zip(&before_ranges) {
            if br.0.is_finite() && br.1.is_finite() && br.1 > br.0 {
                for t in dense_samples(&before.edges[bi].curve, br) {
                    let p = before.edges[bi].curve.eval(t);
                    let d = pieces
                        .iter()
                        .map(|&ai| dist_to_curve(&after.edges[ai].curve, after_ranges[ai], p))
                        .fold(f64::INFINITY, f64::min);
                    if d.is_finite() {
                        moved = moved.max(d);
                    }
                }
            }
        }
        for target in &outer_targets {
            let d = after_ends
                .iter()
                .map(|q| q.dist(*target))
                .fold(f64::INFINITY, f64::min);
            if d.is_finite() {
                moved = moved.max(d);
            }
        }
        for &q in &after_ends {
            let d = dist_to_before(q);
            if d.is_finite() {
                moved = moved.max(d);
            }
        }
        for &ai in &pieces {
            let ae = &after.edges[ai];
            let ar = after_ranges[ai];
            if ar.0.is_finite() && ar.1.is_finite() && ar.1 > ar.0 {
                for t in dense_samples(&ae.curve, ar) {
                    let q = ae.curve.eval(t);
                    let d = dist_to_before(q);
                    if d.is_finite() {
                        moved = moved.max(d);
                    }
                }
            }
        }
        if moved > tol::LINEAR {
            out.push(RawRefittedEdge {
                edge_step_id: step_id,
                endpoints: [ps, second],
                closed,
                moved,
                reason: default_reason.into(),
            });
        }
    }
    out
}

/// Where `raw` first disagrees with itself by more than [`tol::LINEAR`]: an edge that does not end
/// at its vertices or does not lie on one of its faces, sampled as [`heal`] samples it to decide
/// whether a file needs healing at all. `None` where the file agrees with itself.
pub(super) fn misfit(raw: &Raw) -> Option<String> {
    for e in 0..raw.edges.len() {
        let edge = &raw.edges[e];
        let Some(r) = range_of(raw, e) else {
            return Some(format!(
                "edge #{} does not run between its vertices",
                edge.id
            ));
        };
        if edge_fits(raw, e, Some(r)) {
            continue;
        }
        let c = &edge.curve;
        let ends = [(r.0, edge.start), (r.1, edge.end)]
            .iter()
            .map(|&(t, v)| (c.eval(t).dist(raw.points[v]), raw.vertex_ids[v]))
            .fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a });
        if ends.0 > tol::LINEAR {
            return Some(format!(
                "edge #{} ends {:.1e} mm from vertex #{}",
                edge.id, ends.0, ends.1
            ));
        }
        let (gap, f) = edge
            .faces
            .iter()
            .map(|&f| (curve_gap(c, r, &raw.faces[f].surface), raw.faces[f].id))
            .fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a });
        return Some(format!("edge #{} lies {gap:.1e} mm off face #{f}", edge.id));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Plane;
    use std::f64::consts::TAU;

    fn plane(o: Point3, n: Vec3) -> Surface {
        Surface::Plane(Plane {
            frame: Frame::from_axis(o, n).unwrap(),
        })
    }

    #[test]
    fn the_file_image_places_a_ruling_beside_a_fold() {
        use crate::geom::NurbsSurface;
        use crate::step::topology::{RawEdge, RawFace};
        // S(u,v) = (10000(u+v), 1e-4 v², 2e-4 v³). Its ruling at
        // v = -0.1 is the line (t, 1e-6, -2e-7) at u = 0.1 + t/10000.
        let third = 1.0 / 3.0;
        let row = |u: f64| {
            [
                (-1., 1., -1.),
                (-third, -third, 1.),
                (third, -third, -1.),
                (1., 1., 1.),
            ]
            .map(|(v, q, c)| Vec3::new(10000. * (u + v), 1e-4 * q, 2e-4 * c))
        };
        let knots = (vec![-1., -1., 1., 1.], [[-1.; 4], [1.; 4]].concat());
        let net = [row(-1.), row(1.)].concat();
        let n = NurbsSurface::new((1, 3), knots, (2, 4), net, None).unwrap();
        let curve = Curve::Line(Line {
            origin: Vec3::new(0., 1e-6, -2e-7),
            dir: Vec3::X,
        });
        let mut raw = Raw {
            points: vec![curve.eval(0.), curve.eval(0.02)],
            vertex_ids: vec![1, 2],
            ..Raw::default()
        };
        raw.edges.push(RawEdge {
            id: 3,
            curve,
            start: 0,
            end: 1,
            faces: vec![0],
            sources: vec![],
        });
        raw.faces.push(RawFace {
            id: 4,
            name: String::new(),
            surface: Surface::Nurbs(Box::new(n)),
            reversed: false,
            bounds: vec![],
            points: vec![],
        });
        raw.surface_ids.insert(4, 5);
        let pc = PCurve::Affine {
            origin: Vec2::new(0.1, -0.1),
            dir: Vec2::new(1e-4, 0.),
        };
        raw.pcurves.insert(3, vec![(5, pc)]);
        let t = tolerate(&Ctx::NONE, &mut raw, Some(tol::LINEAR)).unwrap();
        assert_eq!(t.edges, [tol::LINEAR]);

        // A line just outside the unit square is on the extrapolated
        // plane, but the patch still ends 1e-5 mm short of the line.
        let knots = vec![0., 0., 1., 1.];
        let net = vec![Vec3::ZERO, Vec3::Y, Vec3::X, Vec3::X + Vec3::Y];
        let square = NurbsSurface::new((1, 1), (knots.clone(), knots), (2, 2), net, None).unwrap();
        raw.faces[0].surface = Surface::Nurbs(Box::new(square));
        let y = 1.0 + 1e-5;
        raw.edges[0].curve = Curve::Line(Line {
            origin: Vec3::Y * y,
            dir: Vec3::X,
        });
        raw.points = vec![Vec3::Y * y, Vec3::Y * y + Vec3::X];
        let outside = PCurve::Affine {
            origin: Vec2::new(0., y),
            dir: Vec2::new(1., 0.),
        };
        raw.pcurves.insert(3, vec![(5, outside)]);
        let t = tolerate(&Ctx::NONE, &mut raw, Some(tol::LINEAR)).unwrap();
        assert!(t.edges[0] >= 1e-5);
    }

    // From any hint, near or across the torus, the walk's gap is the nearest point's where it is
    // above the threshold, and where it is not, it is the gap to a point of the torus within the
    // threshold, no less than the nearest's: comparing it with the threshold is comparing the gap.
    #[test]
    fn a_gap_found_from_a_hint_compares_with_its_threshold_as_the_nearest_point_s() {
        let s = Surface::Torus(crate::geom::Torus {
            frame: Frame::from_axis(Point3::new(0.5, -1.0, 2.0), Vec3::new(0.3, 0.4, 1.0)).unwrap(),
            major: 6.0,
            minor: 2.0,
        });
        let small = 1e-3;
        let mut near = 0;
        for i in 0..12 {
            for j in 0..12 {
                let (u, v) = (TAU * (i as f64 + 0.3) / 12.0, TAU * (j as f64 + 0.7) / 12.0);
                let (q, su, sv) = s.d1(u, v);
                let off = su.cross(sv).unit().unwrap() * [0.0, 2e-4, 5e-3, 1.5][(i + j) % 4];
                let p = q + off;
                let nearest = surface_gap(&s, p);
                for hint in [Vec2::new(u + 0.01, v - 0.02), Vec2::new(u + 3.0, v + 3.0)] {
                    let (d, uv) = Projecting::new(&s).gap_near(p, hint, small);
                    assert_eq!(s.eval(uv.x, uv.y).dist(p), d, "{u} {v} {hint:?}");
                    if d > small {
                        assert_eq!(d, nearest, "{u} {v} {hint:?}");
                    } else {
                        near += 1;
                        assert!(nearest <= small && d >= nearest - 1e-12, "{u} {v} {hint:?}");
                    }
                }
            }
        }
        assert!(near >= 100, "{near}");
    }

    #[test]
    fn touching_sheets_fix_a_point_midway_between_them_and_crossing_faces_fix_it_exactly() {
        // Planes z = 0 and z = d (one facing down) touch; x = 0.5 crosses them. The point is
        // midway between the sheets on the crossing plane, the least move from p0, d/2 from both.
        let d = 1e-7;
        let a = plane(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let b = plane(Point3::new(0.0, 0.0, d), Vec3::new(0.0, 0.0, -1.0));
        let c = plane(Point3::new(0.5, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        let p0 = Point3::new(0.5 + 3e-8, 0.2, 0.9 * d);
        let (x, r) = touching_centre(p0, &[&a, &b, &c]).unwrap();
        assert!(x.dist(Point3::new(0.5, 0.2, 0.5 * d)) <= 1e-15, "{x:?}");
        assert!((r - 0.5 * d).abs() <= 1e-15, "{r}");
        // Three crossing planes are not touching faces: the solver of crossing faces finds them.
        let e = plane(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        assert!(touching_centre(p0, &[&a, &c, &e]).is_none());
        // Four stacks overdetermine the point.
        let f = plane(Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0));
        assert!(touching_centre(p0, &[&a, &b, &c, &e, &f]).is_none());
    }
    #[test]
    fn a_vertex_held_too_wide_by_an_edge_beside_it_names_that_edge_s_tolerance() {
        // Its own ends meet (far ≈ 0), and an edge held beside it carries 1.5e-3 mm: past a
        // quarter of a 4e-3 mm edge there, the message names the held edge's tolerance.
        let why = held_too_wide(1e-12, tol::LINEAR, 1.5e-3, 1e-2, 4e-3);
        assert_eq!(
            why,
            "the faces at an end of this edge touch there, and an edge held beside it where its \
             faces touch has a tolerance of 1.5e-3 mm, which the vertex would need too, more than \
             a quarter of its shortest edge, 4.0e-3 mm long"
        );
        // Past what a hold may, it says so.
        let why = held_too_wide(1e-12, tol::LINEAR, 1.5e-3, 1e-3, 1.0);
        assert!(
            why.ends_with(
                "1.5e-3 mm, which the vertex would need too, more than the 1.0e-3 mm a hold may"
            ),
            "{why}"
        );
        // Where its own ends are further apart, they give its tolerance, as before.
        let why = held_too_wide(2e-3, 3e-3, 1.5e-3, 1e-3, 1.0);
        assert_eq!(
            why,
            "the faces at an end of this edge touch there, and its edges end 2.0e-3 mm apart on \
             them, which needs a tolerance of 3.0e-3 mm, more than the 1.0e-3 mm a hold may"
        );
    }
    #[test]
    fn faces_carried_onto_themselves_along_an_edge_hold_it_midway_on_its_line_or_circle() {
        use crate::geom::Cylinder;
        let g = 1e-4;
        let cyl = |r: f64, z: Vec3| {
            Surface::Cylinder(Cylinder {
                frame: Frame::from_axis(Point3::new(0.0, 0.0, 0.0), z).unwrap(),
                radius: r,
            })
        };
        let along = |o: Point3| {
            let pts: Vec<Point3> = (0..5).map(|k| o + Vec3::new(k as f64, 0.0, 0.0)).collect();
            pts
        };
        let x = Curve::Line(Line {
            origin: Point3::new(0.0, 1.0, 0.0),
            dir: Vec3::new(1.0, 0.0, 0.0),
        });
        let line_at = |c: Option<Curve>| match c {
            Some(Curve::Line(l)) => (l.origin, l.dir),
            c => panic!("{c:?}"),
        };
        // Parallel planes y = 1 and y = 1 + g: the line midway, y = 1 + g/2.
        let (a, b) = (
            plane(Point3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
            plane(Point3::new(0.0, 1.0 + g, 0.0), Vec3::new(0.0, -1.0, 0.0)),
        );
        let mid = Point3::new(0.0, 1.0 + 0.5 * g, 0.0);
        let (o, d) = line_at(symmetric_midway(&a, &b, &x, &along(mid)));
        assert_eq!(
            (o, d),
            (
                Point3::new(2.0, 1.0 + 0.5 * g, 0.0),
                Vec3::new(1.0, 0.0, 0.0)
            )
        );
        // A round of radius 1 along x against the wall y = 1 + g it is tangent to: the same line.
        let round = cyl(1.0, Vec3::new(1.0, 0.0, 0.0));
        let (o, _) = line_at(symmetric_midway(&round, &b, &x, &along(mid)));
        assert_eq!(o, Point3::new(2.0, 1.0 + 0.5 * g, 0.0));
        // Points off the line, as where a vertex is held elsewhere, keep the B-spline.
        let mut off = along(mid);
        off[4].z += 1e-6;
        assert!(symmetric_midway(&round, &b, &x, &off).is_none());
        // A wall that tilts along the edge is not carried along it.
        let tilted = plane(Point3::new(0.0, 1.0 + g, 0.0), Vec3::new(1e-3, -1.0, 0.0));
        assert!(symmetric_midway(&round, &tilted, &x, &along(mid)).is_none());
        // Coaxial cylinders of radii 1 and 1 + g about z, at a circle about z: the circle of
        // radius 1 + g/2, in the file's circle's frame.
        let frame = Frame::from_axis(Point3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 0.0, 1.0)).unwrap();
        let c = Curve::Circle(Circle { frame, radius: 1.0 });
        let r = 1.0 + 0.5 * g;
        let pts: Vec<Point3> = (0..5)
            .map(|k| {
                let t = k as f64;
                Point3::new(r * t.cos(), r * t.sin(), 2.0)
            })
            .collect();
        let (z, z2) = (
            cyl(1.0, Vec3::new(0.0, 0.0, 1.0)),
            cyl(1.0 + g, Vec3::new(0.0, 0.0, 1.0)),
        );
        match symmetric_midway(&z, &z2, &c, &pts) {
            Some(Curve::Circle(ci)) => {
                assert!((ci.radius - r).abs() <= 1e-15, "{ci:?}");
                assert_eq!((ci.frame.origin, ci.frame.z), (frame.origin, frame.z));
            }
            c => panic!("{c:?}"),
        }
        // Cylinders whose axes are parallel but apart are not carried round a circle.
        let apart = Surface::Cylinder(Cylinder {
            frame: Frame::from_axis(Point3::new(1e-3, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0)).unwrap(),
            radius: 1.0 + g,
        });
        assert!(symmetric_midway(&z, &apart, &c, &pts).is_none());
    }

    #[test]
    fn a_curve_within_stated_but_too_wide_for_a_short_neighbour_takes_midway() {
        use crate::step::topology::{RawEdge, RawFace};

        // Two planes z = 0 and y = 0 meet along the x axis. Edge #10 bows 6e-3 mm in z — well
        // within the stated uncertainty of 2e-2 mm, yet wider than a quarter of the 2e-2 mm edge
        // #11 ending at vertex #1.
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let bowed = Curve::BSpline(
            BSpline::new(
                2,
                knots,
                vec![
                    Point3::new(0.0, 0.0, 0.0),
                    Point3::new(5.0, 0.0, 0.012),
                    Point3::new(10.0, 0.0, 0.0),
                ],
            )
            .unwrap(),
        );
        let short = Curve::Line(Line {
            origin: Point3::ZERO,
            dir: Vec3::Y,
        });
        let mut raw = Raw {
            points: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(10.0, 0.0, 0.0),
                Point3::new(0.0, 0.02, 0.0),
            ],
            vertex_ids: vec![1, 2, 3],
            ..Raw::default()
        };
        raw.faces.push(RawFace {
            id: 4,
            name: String::new(),
            surface: plane(Point3::ZERO, Vec3::Z),
            reversed: false,
            bounds: vec![],
            points: vec![],
        });
        raw.faces.push(RawFace {
            id: 5,
            name: String::new(),
            surface: plane(Point3::ZERO, Vec3::Y),
            reversed: false,
            bounds: vec![],
            points: vec![],
        });
        raw.edges.push(RawEdge {
            id: 10,
            curve: bowed,
            start: 0,
            end: 1,
            faces: vec![0, 1],
            sources: vec![],
        });
        raw.edges.push(RawEdge {
            id: 11,
            curve: short,
            start: 0,
            end: 2,
            faces: vec![0],
            sources: vec![],
        });

        let t = tolerate(&Ctx::NONE, &mut raw, Some(0.02)).unwrap();
        assert_eq!(t.replaced, [0]);
        assert_eq!(t.edges, [tol::LINEAR, tol::LINEAR]);
        assert_eq!(t.vertices[0], tol::LINEAR);
    }

    #[test]
    fn a_pcurve_within_stated_but_too_wide_for_a_short_neighbour_is_dropped() {
        use crate::geom::NurbsSurface;
        use crate::step::topology::{RawEdge, RawFace};

        // Planar NURBS patch [0, 10] x [0, 10] at z = 0. Edge #10 lies exactly along y = 0, while
        // its file pcurve sits 6e-3 mm off in y — within stated = 2e-2 mm.
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let net = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 10.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
            Point3::new(10.0, 10.0, 0.0),
        ];
        let patch = NurbsSurface::new((1, 1), (knots.clone(), knots), (2, 2), net, None).unwrap();
        let make_raw = |neighbour_len: f64| {
            let mut raw = Raw {
                points: vec![
                    Point3::new(0.0, 0.0, 0.0),
                    Point3::new(10.0, 0.0, 0.0),
                    Point3::new(0.0, neighbour_len, 0.0),
                ],
                vertex_ids: vec![1, 2, 3],
                ..Raw::default()
            };
            raw.faces.push(RawFace {
                id: 4,
                name: String::new(),
                surface: Surface::Nurbs(Box::new(patch.clone())),
                reversed: false,
                bounds: vec![],
                points: vec![],
            });
            raw.surface_ids.insert(4, 5);
            raw.edges.push(RawEdge {
                id: 10,
                curve: Curve::Line(Line {
                    origin: Point3::ZERO,
                    dir: Vec3::X,
                }),
                start: 0,
                end: 1,
                faces: vec![0],
                sources: vec![],
            });
            raw.edges.push(RawEdge {
                id: 11,
                curve: Curve::Line(Line {
                    origin: Point3::ZERO,
                    dir: Vec3::Y,
                }),
                start: 0,
                end: 2,
                faces: vec![0],
                sources: vec![],
            });
            let loose_pc = PCurve::Affine {
                origin: Vec2::new(0.0, 6e-4),
                dir: Vec2::new(0.1, 0.0),
            };
            raw.pcurves.insert(10, vec![(5, loose_pc)]);
            raw
        };

        // Beside a 2e-2 mm neighbour, the 6e-3 mm pcurve gap (9e-3 mm widened) exceeds a quarter of
        // the neighbour, so only that loose file pcurve is dropped and the exact 3-D curve keeps
        // LINEAR.
        let mut short = make_raw(0.02);
        let t = tolerate(&Ctx::NONE, &mut short, Some(0.02)).unwrap();
        assert!(t.replaced.is_empty());
        assert_eq!(t.dropped_pcurves, [(0, 0)]);
        assert_eq!(t.edges, [tol::LINEAR, tol::LINEAR]);
        assert_eq!(t.vertices[0], tol::LINEAR);

        // Beside a 1 mm neighbour, the pcurve gap fits within a quarter of every incident edge, so
        // the file pcurve is kept and held by its widened tolerance.
        let mut long = make_raw(1.0);
        let t = tolerate(&Ctx::NONE, &mut long, Some(0.02)).unwrap();
        assert!(t.replaced.is_empty());
        assert!(t.dropped_pcurves.is_empty());
        assert!(
            (t.edges[0] - GAP_MARGIN * 6e-3).abs() < 1e-6,
            "{:?}",
            t.edges
        );
    }

    #[test]
    fn dropping_a_loose_pcurve_keeps_a_tight_pcurve_on_the_other_face() {
        use crate::geom::NurbsSurface;
        use crate::step::topology::{RawEdge, RawFace};

        // Face #4 is a folded NURBS patch whose ruling at v = -0.1 is the line (t, 1e-6, -2e-7)
        // at u = 0.1 + t/10000 (as in `the_file_image_places_a_ruling_beside_a_fold`), with an
        // exact pcurve. Face #6 is a planar NURBS patch holding the same line, with a loose
        // pcurve 6e-3 mm off — within stated = 2e-2 mm, yet too wide for the 2e-2 mm neighbour #11.
        let third = 1.0 / 3.0;
        let row = |u: f64| {
            [
                (-1., 1., -1.),
                (-third, -third, 1.),
                (third, -third, -1.),
                (1., 1., 1.),
            ]
            .map(|(v, q, c)| Vec3::new(10000. * (u + v), 1e-4 * q, 2e-4 * c))
        };
        let folded = NurbsSurface::new(
            (1, 3),
            (vec![-1., -1., 1., 1.], [[-1.; 4], [1.; 4]].concat()),
            (2, 4),
            [row(-1.), row(1.)].concat(),
            None,
        )
        .unwrap();
        let knots = vec![0., 0., 1., 1.];
        let planar = NurbsSurface::new(
            (1, 1),
            (knots.clone(), knots),
            (2, 2),
            vec![
                Point3::new(-1.0, -1.0, -2e-7),
                Point3::new(-1.0, 1.0, -2e-7),
                Point3::new(1.0, -1.0, -2e-7),
                Point3::new(1.0, 1.0, -2e-7),
            ],
            None,
        )
        .unwrap();
        let curve = Curve::Line(Line {
            origin: Point3::new(0., 1e-6, -2e-7),
            dir: Vec3::X,
        });
        let mut raw = Raw {
            points: vec![
                curve.eval(0.0),
                curve.eval(0.2),
                Point3::new(0.0, 1e-6 + 0.02, -2e-7),
            ],
            vertex_ids: vec![1, 2, 3],
            ..Raw::default()
        };
        raw.faces.push(RawFace {
            id: 4,
            name: String::new(),
            surface: Surface::Nurbs(Box::new(folded)),
            reversed: false,
            bounds: vec![],
            points: vec![],
        });
        raw.faces.push(RawFace {
            id: 6,
            name: String::new(),
            surface: Surface::Nurbs(Box::new(planar)),
            reversed: false,
            bounds: vec![],
            points: vec![],
        });
        raw.surface_ids.insert(4, 5);
        raw.surface_ids.insert(6, 7);
        raw.edges.push(RawEdge {
            id: 10,
            curve,
            start: 0,
            end: 1,
            faces: vec![0, 1],
            sources: vec![],
        });
        raw.edges.push(RawEdge {
            id: 11,
            curve: Curve::Line(Line {
                origin: Point3::new(0.0, 1e-6, -2e-7),
                dir: Vec3::Y,
            }),
            start: 0,
            end: 2,
            faces: vec![1],
            sources: vec![],
        });
        let tight_pc = PCurve::Affine {
            origin: Vec2::new(0.1, -0.1),
            dir: Vec2::new(1e-4, 0.0),
        };
        // On the [-1, 1] x [-1, 1] planar patch, v = 0.5 + (y/2); shifting v by +3e-3 shifts y by
        // +6e-3 mm.
        let loose_pc = PCurve::Affine {
            origin: Vec2::new(0.5, 0.5 + 0.5 * 1e-6 + 3e-3),
            dir: Vec2::new(0.5, 0.0),
        };
        raw.pcurves.insert(10, vec![(5, tight_pc), (7, loose_pc)]);

        let t = tolerate(&Ctx::NONE, &mut raw, Some(0.02)).unwrap();
        assert!(t.replaced.is_empty());
        assert_eq!(t.dropped_pcurves, [(0, 1)]);
        assert_eq!(t.edges, [tol::LINEAR, tol::LINEAR]);
        assert_eq!(t.vertices[0], tol::LINEAR);
    }

    #[test]
    fn a_dropped_pcurve_does_not_supply_file_distance() {
        use crate::geom::NurbsSurface;
        use crate::step::topology::{RawEdge, RawFace};

        // Same folded patch as above, with its pcurve tilted so it is loose (6e-3 mm off at
        // t = 0.02) and therefore dropped beside a 2e-2 mm neighbour. Once dropped, `file_distance` must
        // ignore it so `tolerate` measures the face purely by projection rather than borrowing the
        // dropped pcurve's smaller distance at t = 0.
        let third = 1.0 / 3.0;
        let row = |u: f64| {
            [
                (-1., 1., -1.),
                (-third, -third, 1.),
                (third, -third, -1.),
                (1., 1., 1.),
            ]
            .map(|(v, q, c)| Vec3::new(10000. * (u + v), 1e-4 * q, 2e-4 * c))
        };
        let folded = NurbsSurface::new(
            (1, 3),
            (vec![-1., -1., 1., 1.], [[-1.; 4], [1.; 4]].concat()),
            (2, 4),
            [row(-1.), row(1.)].concat(),
            None,
        )
        .unwrap();
        let curve = Curve::Line(Line {
            origin: Point3::new(0., 1e-6, -2e-7),
            dir: Vec3::X,
        });
        let make_raw = |with_loose_pc: bool| {
            let mut raw = Raw {
                points: vec![
                    curve.eval(0.0),
                    curve.eval(0.02),
                    Point3::new(0.0, 1e-6 + 0.02, -2e-7),
                ],
                vertex_ids: vec![1, 2, 3],
                ..Raw::default()
            };
            raw.faces.push(RawFace {
                id: 4,
                name: String::new(),
                surface: Surface::Nurbs(Box::new(folded.clone())),
                reversed: false,
                bounds: vec![],
                points: vec![],
            });
            raw.faces.push(RawFace {
                id: 6,
                name: String::new(),
                surface: plane(Point3::new(0.0, 1e-6, -2e-7), Vec3::Z),
                reversed: false,
                bounds: vec![],
                points: vec![],
            });
            raw.surface_ids.insert(4, 5);
            raw.edges.push(RawEdge {
                id: 10,
                curve: curve.clone(),
                start: 0,
                end: 1,
                faces: vec![0],
                sources: vec![],
            });
            raw.edges.push(RawEdge {
                id: 11,
                curve: Curve::Line(Line {
                    origin: Point3::new(0.0, 1e-6, -2e-7),
                    dir: Vec3::Y,
                }),
                start: 0,
                end: 2,
                faces: vec![1],
                sources: vec![],
            });
            if with_loose_pc {
                // Exact at t = 0, but shifts u by +6e-7 (6e-3 mm in x) by t = 0.02.
                let tilted = PCurve::Affine {
                    origin: Vec2::new(0.1, -0.1),
                    dir: Vec2::new(1e-4 + 3e-5, 0.0),
                };
                raw.pcurves.insert(10, vec![(5, tilted)]);
            }
            raw
        };

        let mut without_pc = make_raw(false);
        let mut with_dropped_pc = make_raw(true);
        let a = tolerate(&Ctx::NONE, &mut without_pc, Some(0.02)).unwrap();
        let b = tolerate(&Ctx::NONE, &mut with_dropped_pc, Some(0.02)).unwrap();
        assert_eq!(b.dropped_pcurves, [(0, 0)]);
        assert_eq!(a.edges, b.edges);
        assert_eq!(a.vertices, b.vertices);
    }

    fn bowed_nurbs_patch(x_len: f64, bow_at_mid: f64, bow_at_ends: f64) -> Surface {
        use crate::geom::NurbsSurface;

        let z_of = |u: f64| bow_at_ends + (bow_at_mid - bow_at_ends) * 4.0 * u * (1.0 - u);
        let us = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
        let mut net = Vec::new();
        for &u in &us {
            let x = x_len * u;
            let z = z_of(u);
            net.push(Vec3::new(x, -1.0, z));
            net.push(Vec3::new(x, 1.0, z));
        }
        Surface::Nurbs(Box::new(
            NurbsSurface::new(
                (3, 1),
                (vec![0., 0., 0., 0., 1., 1., 1., 1.], vec![0., 0., 1., 1.]),
                (4, 2),
                net,
                None,
            )
            .unwrap(),
        ))
    }

    #[test]
    fn a_long_edge_with_an_interior_gap_splits_near_a_short_neighbour_vertex() {
        use crate::step::read::EdgeSource;
        use crate::step::topology::{RawEdge, RawFace, Use};

        // Plane z = 0 and a cubic NURBS patch that meets z = 0 at x = 0 and x = 10, while bowing
        // to z = 4e-3 mm at x = 5. A 4e-3 mm neighbour edge ends at x = 0.
        let mut raw = Raw {
            points: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(10.0, 0.0, 0.0),
                Point3::new(0.0, 4e-3, 0.0),
            ],
            vertex_ids: vec![1, 2, 3],
            vertex_sources: vec![vec![1], vec![2], vec![3]],
            ..Raw::default()
        };
        raw.faces.push(RawFace {
            id: 10,
            name: String::new(),
            surface: plane(Point3::ZERO, Vec3::Z),
            reversed: false,
            bounds: vec![(
                true,
                vec![Use {
                    edge: 0,
                    reversed: false,
                }],
            )],
            points: vec![],
        });
        raw.faces.push(RawFace {
            id: 11,
            name: String::new(),
            surface: bowed_nurbs_patch(10.0, 4e-3, 0.0),
            reversed: false,
            bounds: vec![(
                true,
                vec![Use {
                    edge: 0,
                    reversed: true,
                }],
            )],
            points: vec![],
        });
        let src = EdgeSource {
            step_id: 20,
            reversed: false,
        };
        raw.edges.push(RawEdge {
            id: 20,
            curve: Curve::Line(Line {
                origin: Point3::ZERO,
                dir: Vec3::X,
            }),
            start: 0,
            end: 1,
            faces: vec![0, 1],
            sources: vec![src],
        });
        raw.edges.push(RawEdge {
            id: 21,
            curve: Curve::Line(Line {
                origin: Point3::ZERO,
                dir: Vec3::Y,
            }),
            start: 0,
            end: 2,
            faces: vec![0],
            sources: vec![EdgeSource {
                step_id: 21,
                reversed: false,
            }],
        });

        let t = tolerate(&Ctx::NONE, &mut raw, Some(0.01)).unwrap();
        assert_eq!(raw.edges.len(), 3, "long edge should split near vertex 0");
        assert!(
            t.vertices[0] <= MAX_SHARE * 4e-3,
            "v0 tol={}",
            t.vertices[0]
        );
        // Both split pieces preserve the original file edge source and midway curve choice.
        assert_eq!(raw.edges[0].sources, vec![src]);
        assert_eq!(raw.edges[2].sources, vec![src]);
        assert!(t.replaced.contains(&0) && t.replaced.contains(&2));
    }

    #[test]
    fn a_long_edge_with_an_interior_gap_splits_at_both_ends_for_two_short_neighbours() {
        use crate::step::read::EdgeSource;
        use crate::step::topology::{RawEdge, RawFace, Use};

        // Same bowed patch over x in [0, 10], with 4e-3 mm short neighbour edges at BOTH x = 0
        // and x = 10. Splitting near both ends produces 3 pieces (tight start, loose middle,
        // tight end), each keeping the original file edge source.
        let mut raw = Raw {
            points: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(10.0, 0.0, 0.0),
                Point3::new(0.0, 4e-3, 0.0),
                Point3::new(10.0, 4e-3, 0.0),
            ],
            vertex_ids: vec![1, 2, 3, 4],
            vertex_sources: vec![vec![1], vec![2], vec![3], vec![4]],
            ..Raw::default()
        };
        raw.faces.push(RawFace {
            id: 10,
            name: String::new(),
            surface: plane(Point3::ZERO, Vec3::Z),
            reversed: false,
            bounds: vec![(
                true,
                vec![Use {
                    edge: 0,
                    reversed: false,
                }],
            )],
            points: vec![],
        });
        raw.faces.push(RawFace {
            id: 11,
            name: String::new(),
            surface: bowed_nurbs_patch(10.0, 4e-3, 0.0),
            reversed: false,
            bounds: vec![(
                true,
                vec![Use {
                    edge: 0,
                    reversed: true,
                }],
            )],
            points: vec![],
        });
        let src = EdgeSource {
            step_id: 20,
            reversed: false,
        };
        raw.edges.push(RawEdge {
            id: 20,
            curve: Curve::Line(Line {
                origin: Point3::ZERO,
                dir: Vec3::X,
            }),
            start: 0,
            end: 1,
            faces: vec![0, 1],
            sources: vec![src],
        });
        raw.edges.push(RawEdge {
            id: 21,
            curve: Curve::Line(Line {
                origin: Point3::ZERO,
                dir: Vec3::Y,
            }),
            start: 0,
            end: 2,
            faces: vec![0],
            sources: vec![EdgeSource {
                step_id: 21,
                reversed: false,
            }],
        });
        raw.edges.push(RawEdge {
            id: 22,
            curve: Curve::Line(Line {
                origin: Point3::new(10.0, 0.0, 0.0),
                dir: Vec3::Y,
            }),
            start: 1,
            end: 3,
            faces: vec![0],
            sources: vec![EdgeSource {
                step_id: 22,
                reversed: false,
            }],
        });

        let t = tolerate(&Ctx::NONE, &mut raw, Some(0.01)).unwrap();
        assert_eq!(raw.edges.len(), 5, "long edge should split into 3 pieces");
        assert!(t.vertices[0] <= MAX_SHARE * 4e-3, "v0={}", t.vertices[0]);
        assert!(t.vertices[1] <= MAX_SHARE * 4e-3, "v1={}", t.vertices[1]);
        for piece in [0usize, 3, 4] {
            assert_eq!(raw.edges[piece].sources, vec![src]);
            assert!(t.replaced.contains(&piece));
        }
    }

    #[test]
    fn an_edge_that_cannot_be_split_is_refused() {
        use crate::step::topology::{RawEdge, RawFace, Use};

        // 1. Gap reaches the vertex itself (z = 3e-3 mm at x = 0 beside a 4e-3 mm short edge):
        //    splitting cannot reduce vertex 0's own face gap, so tolerate must refuse it.
        {
            let mut raw = Raw {
                points: vec![
                    Point3::new(0.0, 0.0, 0.0),
                    Point3::new(10.0, 0.0, 0.0),
                    Point3::new(0.0, 4e-3, 0.0),
                ],
                vertex_ids: vec![1, 2, 3],
                ..Raw::default()
            };
            raw.faces.push(RawFace {
                id: 10,
                name: String::new(),
                surface: plane(Point3::ZERO, Vec3::Z),
                reversed: false,
                bounds: vec![(
                    true,
                    vec![Use {
                        edge: 0,
                        reversed: false,
                    }],
                )],
                points: vec![],
            });
            raw.faces.push(RawFace {
                id: 11,
                name: String::new(),
                surface: bowed_nurbs_patch(10.0, 4e-3, 3e-3),
                reversed: false,
                bounds: vec![(
                    true,
                    vec![Use {
                        edge: 0,
                        reversed: true,
                    }],
                )],
                points: vec![],
            });
            raw.edges.push(RawEdge {
                id: 20,
                curve: Curve::Line(Line {
                    origin: Point3::ZERO,
                    dir: Vec3::X,
                }),
                start: 0,
                end: 1,
                faces: vec![0, 1],
                sources: vec![],
            });
            raw.edges.push(RawEdge {
                id: 21,
                curve: Curve::Line(Line {
                    origin: Point3::ZERO,
                    dir: Vec3::Y,
                }),
                start: 0,
                end: 2,
                faces: vec![0],
                sources: vec![],
            });
            assert!(tolerate(&Ctx::NONE, &mut raw, Some(0.01)).is_err());
        }

        // 2. Edge too short to fit two halves carrying the interior gap (0.02 mm long with 4e-3 mm
        //    mid-span bow, where each half would need > 0.012 mm): must be refused.
        {
            let mut raw = Raw {
                points: vec![
                    Point3::new(0.0, 0.0, 0.0),
                    Point3::new(0.02, 0.0, 0.0),
                    Point3::new(0.0, 4e-3, 0.0),
                ],
                vertex_ids: vec![1, 2, 3],
                ..Raw::default()
            };
            raw.faces.push(RawFace {
                id: 10,
                name: String::new(),
                surface: plane(Point3::ZERO, Vec3::Z),
                reversed: false,
                bounds: vec![(
                    true,
                    vec![Use {
                        edge: 0,
                        reversed: false,
                    }],
                )],
                points: vec![],
            });
            raw.faces.push(RawFace {
                id: 11,
                name: String::new(),
                surface: bowed_nurbs_patch(0.02, 4e-3, 0.0),
                reversed: false,
                bounds: vec![(
                    true,
                    vec![Use {
                        edge: 0,
                        reversed: true,
                    }],
                )],
                points: vec![],
            });
            raw.edges.push(RawEdge {
                id: 20,
                curve: Curve::Line(Line {
                    origin: Point3::ZERO,
                    dir: Vec3::X,
                }),
                start: 0,
                end: 1,
                faces: vec![0, 1],
                sources: vec![],
            });
            raw.edges.push(RawEdge {
                id: 21,
                curve: Curve::Line(Line {
                    origin: Point3::ZERO,
                    dir: Vec3::Y,
                }),
                start: 0,
                end: 2,
                faces: vec![0],
                sources: vec![],
            });
            assert!(tolerate(&Ctx::NONE, &mut raw, Some(0.01)).is_err());
        }
    }

    #[test]
    fn a_split_edge_keeps_its_file_pcurve_choices_on_every_piece() {
        use crate::step::topology::{RawEdge, RawFace, Use};
        use crate::topo::PCurve;

        // Two symmetrically bowed NURBS patches (±2e-3 mm at x = 5, meeting at x = 0 and x = 10),
        // so the file line z = 0 is already midway (not replaced by `midway()`), plus a planar
        // NURBS patch at z = 0 (surface #102). Surface #102 carries a tight pcurve, surface #101
        // carries a loose pcurve shifted 6e-3 mm in y (dropped as too wide for the short
        // neighbour), and surface #100 carries a pcurve shifted 15e-3 mm in y (above `stated =
        // 0.01`, dropped on the whole edge so it cannot resurrect on a split piece).
        let mut raw = Raw {
            points: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(10.0, 0.0, 0.0),
                Point3::new(0.0, 4e-3, 0.0),
            ],
            vertex_ids: vec![1, 2, 3],
            ..Raw::default()
        };
        raw.faces.push(RawFace {
            id: 10,
            name: String::new(),
            surface: bowed_nurbs_patch(10.0, -2e-3, 0.0),
            reversed: false,
            bounds: vec![(
                true,
                vec![Use {
                    edge: 0,
                    reversed: false,
                }],
            )],
            points: vec![],
        });
        raw.faces.push(RawFace {
            id: 11,
            name: String::new(),
            surface: bowed_nurbs_patch(10.0, 2e-3, 0.0),
            reversed: false,
            bounds: vec![(
                true,
                vec![Use {
                    edge: 0,
                    reversed: true,
                }],
            )],
            points: vec![],
        });
        raw.faces.push(RawFace {
            id: 12,
            name: String::new(),
            surface: bowed_nurbs_patch(10.0, 0.0, 0.0),
            reversed: false,
            bounds: vec![],
            points: vec![],
        });
        raw.surface_ids.insert(10, 100);
        raw.surface_ids.insert(11, 101);
        raw.surface_ids.insert(12, 102);
        raw.edges.push(RawEdge {
            id: 20,
            curve: Curve::Line(Line {
                origin: Point3::ZERO,
                dir: Vec3::X,
            }),
            start: 0,
            end: 1,
            faces: vec![0, 1, 2],
            sources: vec![],
        });
        raw.edges.push(RawEdge {
            id: 21,
            curve: Curve::Line(Line {
                origin: Point3::ZERO,
                dir: Vec3::Y,
            }),
            start: 0,
            end: 2,
            faces: vec![0],
            sources: vec![],
        });
        raw.pcurves.insert(
            20,
            vec![
                (
                    102,
                    PCurve::Affine {
                        origin: Vec2::new(0.0, 0.5),
                        dir: Vec2::new(0.1, 0.0),
                    },
                ),
                (
                    101,
                    PCurve::Affine {
                        origin: Vec2::new(0.0, 0.5 + 3e-3),
                        dir: Vec2::new(0.1, 0.0),
                    },
                ),
                (
                    100,
                    PCurve::Affine {
                        origin: Vec2::new(0.0, 0.5),
                        dir: Vec2::new(0.1, 7.5e-4),
                    },
                ),
            ],
        );

        let t = tolerate(&Ctx::NONE, &mut raw, Some(0.01)).unwrap();
        assert_eq!(raw.edges.len(), 3, "edge should split near vertex 0");
        assert!(
            !t.replaced.contains(&0) && !t.replaced.contains(&2),
            "already-midway file curve should not be replaced"
        );
        for piece in [0usize, 2] {
            assert!(
                !t.dropped_pcurves.contains(&(piece, 0)),
                "piece {piece} must keep tight pcurve 0: {:?}",
                t.dropped_pcurves
            );
            assert!(
                t.dropped_pcurves.contains(&(piece, 1)),
                "piece {piece} must drop loose pcurve 1: {:?}",
                t.dropped_pcurves
            );
            assert!(
                t.dropped_pcurves.contains(&(piece, 2)),
                "piece {piece} must drop over-stated pcurve 2: {:?}",
                t.dropped_pcurves
            );
        }
    }

    #[test]
    fn nurbs_surface_movement_detects_interior_deformation() {
        use crate::{
            geom::NurbsSurface,
            step::topology::{RawEdge, RawFace},
        };
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let mut net0 = Vec::with_capacity(9);
        let mut net1 = Vec::with_capacity(9);
        for iu in 0..3 {
            for iv in 0..3 {
                let p = Point3::new(iu as f64 * 5.0, iv as f64 * 5.0, 0.0);
                net0.push(p);
                let dz = if iu == 1 && iv == 1 { 0.04 } else { 0.0 };
                net1.push(Point3::new(p.x, p.y, dz));
            }
        }
        let s0 = Surface::Nurbs(Box::new(
            NurbsSurface::new((2, 2), (knots.clone(), knots.clone()), (3, 3), net0, None).unwrap(),
        ));
        let s1 = Surface::Nurbs(Box::new(
            NurbsSurface::new((2, 2), (knots.clone(), knots), (3, 3), net1, None).unwrap(),
        ));
        let make = |surface: Surface| {
            let mut raw = Raw {
                points: vec![Point3::new(0.0, 0.0, 0.0), Point3::new(10.0, 0.0, 0.0)],
                vertex_ids: vec![1, 2],
                vertex_sources: vec![vec![1], vec![2]],
                ..Raw::default()
            };
            raw.faces.push(RawFace {
                id: 3,
                name: String::new(),
                surface,
                reversed: false,
                bounds: vec![],
                points: vec![],
            });
            raw.edges.push(RawEdge {
                id: 10,
                curve: Curve::Line(Line {
                    origin: Point3::new(0.0, 0.0, 0.0),
                    dir: Vec3::X,
                }),
                start: 0,
                end: 1,
                faces: vec![0],
                sources: vec![],
            });
            raw
        };
        let file = make(s0.clone());
        let healed = make(s1.clone());
        let faces = BTreeSet::from([0]);
        let h = movement(&file, &healed, &faces).expect("interior NURBS deformation reported");
        // At (u, v) = (0.5, 0.5), B_1^2(0.5)^2 = 0.25, so a 0.04 mm centre pole shift moves
        // the interior by 0.01 mm while every boundary edge stays exact (0.0 mm).
        assert!(
            (h.surfaces - 0.01).abs() < 1e-6 && (h.moved - 0.01).abs() < 1e-6,
            "got {h:?}"
        );

        // Also check a small trimmed face `[0, 0.1] x [0, 0.1]` on a `[0, 1] x [0, 1]` spline
        // patch with double interior knots at `0.1` (Greville abscissae `[0, 0.05, 0.1, 0.55, 1]`).
        // 1. Shifting pole `(1, 1)` by `0.04` moves `(0.05, 0.05)` by `0.01 mm` while all 4 edges
        //    of `[0, 0.1]^2` and every untrimmed `1..8` sample on `[0, 1]^2` (`>= 0.125`) stay at
        //    exact `0.0` — proving the trimmed grid samples inside `[0, 0.1]^2`.
        // 2. Shifting pole `(3, 3)` by `0.5` (support `[0.1, 1.0]^2`, outside the trimmed face)
        //    reports `None` (`0.0` movement inside `[0, 0.1]^2`) — proving trimmed-away flaps are
        //    ignored.
        let tknots = vec![0.0, 0.0, 0.0, 0.1, 0.1, 1.0, 1.0, 1.0];
        let greville = [0.0, 0.05, 0.1, 0.55, 1.0];
        let build_trimmed = |shift: Option<(usize, usize, f64)>| {
            let mut net = Vec::with_capacity(25);
            for (iu, &gu) in greville.iter().enumerate() {
                for (iv, &gv) in greville.iter().enumerate() {
                    let dz = match shift {
                        Some((su, sv, d)) if iu == su && iv == sv => d,
                        _ => 0.0,
                    };
                    net.push(Point3::new(10.0 * gu, 10.0 * gv, dz));
                }
            }
            let surf = Surface::Nurbs(Box::new(
                NurbsSurface::new((2, 2), (tknots.clone(), tknots.clone()), (5, 5), net, None)
                    .unwrap(),
            ));
            let mut r = Raw {
                points: vec![
                    Point3::new(0.0, 0.0, 0.0),
                    Point3::new(1.0, 0.0, 0.0),
                    Point3::new(1.0, 1.0, 0.0),
                    Point3::new(0.0, 1.0, 0.0),
                ],
                vertex_ids: vec![1, 2, 3, 4],
                vertex_sources: vec![vec![1], vec![2], vec![3], vec![4]],
                ..Raw::default()
            };
            r.faces.push(RawFace {
                id: 3,
                name: String::new(),
                surface: surf,
                reversed: false,
                bounds: vec![],
                points: vec![],
            });
            for (id, (a, b, orig, dir)) in [
                (10, (0, 1, Point3::new(0.0, 0.0, 0.0), Vec3::X)),
                (11, (1, 2, Point3::new(1.0, 0.0, 0.0), Vec3::Y)),
                (12, (2, 3, Point3::new(1.0, 1.0, 0.0), -Vec3::X)),
                (13, (3, 0, Point3::new(0.0, 1.0, 0.0), -Vec3::Y)),
            ] {
                r.edges.push(RawEdge {
                    id,
                    curve: Curve::Line(Line { origin: orig, dir }),
                    start: a,
                    end: b,
                    faces: vec![0],
                    sources: vec![],
                });
            }
            r
        };
        let t_file = build_trimmed(None);
        let t_inside = build_trimmed(Some((1, 1, 0.04)));
        let h_in = movement(&t_file, &t_inside, &faces).expect("trimmed interior shift detected");
        assert!(
            (h_in.surfaces - 0.01).abs() < 1e-6 && (h_in.moved - 0.01).abs() < 1e-6,
            "expected exact 0.01 mm inside [0, 0.1]^2, got {h_in:?}"
        );
        let t_outside = build_trimmed(Some((3, 3, 0.5)));
        let h_out = movement(&t_file, &t_outside, &faces);
        assert!(
            h_out
                .as_ref()
                .is_none_or(|h| h.surfaces < 1e-12 && h.moved < 1e-12),
            "trimmed-away flap outside [0, 0.1]^2 should report zero movement, got {h_out:?}"
        );
    }

    #[test]
    fn a_short_edge_within_stated_that_cannot_hold_its_gap_collapses() {
        use crate::step::topology::{RawEdge, RawFace, Use};

        // Three-edge triangle on z = 0 where edge #20 is 4e-3 mm long and also borders a plane at
        // z = 3e-3 mm (so its midway gap of 1.5e-3 mm exceeds MAX_SHARE * 4e-3 mm), while the
        // other two edges are 10 mm long.
        let mut raw = Raw {
            points: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(4e-3, 0.0, 0.0),
                Point3::new(2e-3, 10.0, 0.0),
            ],
            vertex_ids: vec![1, 2, 3],
            vertex_sources: vec![vec![1], vec![2], vec![3]],
            ..Raw::default()
        };
        raw.faces.push(RawFace {
            id: 10,
            name: String::new(),
            surface: plane(Point3::ZERO, Vec3::Z),
            reversed: false,
            bounds: vec![(
                true,
                vec![
                    Use {
                        edge: 0,
                        reversed: false,
                    },
                    Use {
                        edge: 1,
                        reversed: false,
                    },
                    Use {
                        edge: 2,
                        reversed: false,
                    },
                ],
            )],
            points: vec![],
        });
        raw.faces.push(RawFace {
            id: 11,
            name: String::new(),
            surface: plane(Point3::new(0.0, 0.0, 3e-3), Vec3::Z),
            reversed: false,
            bounds: vec![],
            points: vec![],
        });
        raw.edges.push(RawEdge {
            id: 20,
            curve: Curve::Line(Line {
                origin: Point3::ZERO,
                dir: Vec3::X,
            }),
            start: 0,
            end: 1,
            faces: vec![0, 1],
            sources: vec![],
        });
        raw.edges.push(RawEdge {
            id: 21,
            curve: Curve::Line(Line::through(raw.points[1], raw.points[2]).unwrap().0),
            start: 1,
            end: 2,
            faces: vec![0],
            sources: vec![],
        });
        raw.edges.push(RawEdge {
            id: 22,
            curve: Curve::Line(Line::through(raw.points[2], raw.points[0]).unwrap().0),
            start: 2,
            end: 0,
            faces: vec![0],
            sources: vec![],
        });

        let t = tolerate(&Ctx::NONE, &mut raw, Some(0.01)).unwrap();
        assert_eq!(raw.edges.len(), 2, "short edge should collapse");
        assert_eq!(
            raw.points.len(),
            2,
            "endpoints should merge into one vertex"
        );
        assert!(t.moved.is_some());
    }

    #[test]
    fn an_edge_ending_short_of_its_vertex_takes_midway_when_too_wide_for_a_neighbour() {
        use crate::step::topology::{RawEdge, RawFace};

        // A bounded B-spline lying exactly on z = 0 and y = 0 over x in [0, 1], while its start
        // vertex sits at x = -2e-3 (2e-3 mm past the curve end) beside a 4e-3 mm neighbour edge.
        let curve = Curve::BSpline(
            BSpline::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
            )
            .unwrap(),
        );
        let mut raw = Raw {
            points: vec![
                Point3::new(-2e-3, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(-2e-3, 4e-3, 0.0),
            ],
            vertex_ids: vec![1, 2, 3],
            ..Raw::default()
        };
        raw.faces.push(RawFace {
            id: 10,
            name: String::new(),
            surface: plane(Point3::ZERO, Vec3::Z),
            reversed: false,
            bounds: vec![],
            points: vec![],
        });
        raw.faces.push(RawFace {
            id: 11,
            name: String::new(),
            surface: plane(Point3::ZERO, Vec3::Y),
            reversed: false,
            bounds: vec![],
            points: vec![],
        });
        raw.edges.push(RawEdge {
            id: 20,
            curve,
            start: 0,
            end: 1,
            faces: vec![0, 1],
            sources: vec![],
        });
        raw.edges.push(RawEdge {
            id: 21,
            curve: Curve::Line(Line {
                origin: raw.points[0],
                dir: Vec3::Y,
            }),
            start: 0,
            end: 2,
            faces: vec![0],
            sources: vec![],
        });

        let t = tolerate(&Ctx::NONE, &mut raw, Some(0.01)).unwrap();
        assert!(
            t.replaced.contains(&0),
            "short-ended edge should be refitted"
        );
        assert_eq!(t.vertices[0], tol::LINEAR);
    }

    #[test]
    fn a_vertex_just_off_a_sphere_pole_snaps_to_the_pole() {
        use crate::geom::Sphere;
        use crate::step::topology::{RawEdge, RawFace, Use};

        // Radius-2 sphere centred at the origin with its north pole at (0, 0, 2). Vertex #1 sits
        // 3e-7 mm off the pole on the meridian circle in the XZ plane, well within stated
        // uncertainty 1e-3 mm. Snapping it onto the exact pole removes the pole offset without
        // worsening any curve or face gap.
        let r = 2.0_f64;
        let off = 3e-7_f64;
        let pole = Point3::new(0.0, 0.0, r);
        let near_pole = Point3::new(off, 0.0, (r * r - off * off).sqrt());
        let eq = Point3::new(r, 0.0, 0.0);
        let meridian = Curve::Circle(Circle {
            frame: Frame::new(Point3::ZERO, Vec3::Y, Vec3::X).unwrap(),
            radius: r,
        });
        let mut raw = Raw {
            points: vec![eq, near_pole],
            vertex_ids: vec![1, 2],
            vertex_sources: vec![vec![1], vec![2]],
            ..Raw::default()
        };
        raw.faces.push(RawFace {
            id: 10,
            name: String::new(),
            surface: Surface::Sphere(Sphere {
                frame: Frame::WORLD,
                radius: r,
            }),
            reversed: false,
            bounds: vec![(
                true,
                vec![Use {
                    edge: 0,
                    reversed: false,
                }],
            )],
            points: vec![],
        });
        raw.edges.push(RawEdge {
            id: 20,
            curve: meridian,
            start: 0,
            end: 1,
            faces: vec![0],
            sources: vec![],
        });

        let healed = snap_near_pole_vertices(&mut raw, Some(1e-3)).expect("pole vertex snaps");
        assert!(raw.points[1].dist(pole) <= 1e-12, "pt={:?}", raw.points[1]);
        assert!((healed.moved - off).abs() < 1e-10);
    }
}
