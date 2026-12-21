//! One garment as extended position-based dynamics (XPBD, Macklin et al. 2016), one substep per MuJoCo step.
//! In MuJoCo's frame (Z-up).

use std::sync::Arc;

use bevy::math::{Vec2, Vec3};

use super::Fabric;
use super::colliders::{Collider, Form, Placed};
use super::pattern::Pattern;
use crate::weather::AIR_KG_M3;

/// Constraint passes per step. Contacts come after them.
const ITERATIONS: usize = 4;
/// A flat plate across the flow (Hoerner).
const CD_PLATE: f32 = 1.17;
/// Between the points where fingers sample the cloth.
const SAMPLE_M: f32 = 0.015;
/// Slower than this everywhere for [`SLEEP_S`], cloth sleeps.
const STILL_MPS: f32 = 0.01;
const SLEEP_S: f32 = 0.5;
/// Cloth that moves at least this fast pushes things that may sleep.
const MOVING_MPS: f32 = 0.02;

struct Edge {
    a: u32,
    b: u32,
    rest: f32,
    compliance: f32,
}

/// Bergou et al. 2006: for a cloth that bends without stretching, the bending energy at an edge is
/// `½·k·|Σ Kᵢ·xᵢ|²`, with `k = 3·B / (2·(A₀ + A₁))` (as in Bender's PositionBasedDynamics) and weights from
/// the cotangents of the flat pattern. On our grids it is 1.4 to 2.2 times as stiff as B, by direction.
struct Hinge {
    v: [u32; 4],
    k: [f32; 4],
    compliance: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Push {
    pub body: usize,
    pub at: Vec3,
    pub force: Vec3,
}

struct Contact {
    placed: usize,
    /// A point of the cloth, or a sample on a triangle.
    on: On,
    normal: Vec3,
    depth: f32,
    area: f32,
}

#[derive(Clone, Copy)]
enum On {
    Point(u32),
    Sample(u32, [f32; 3]),
}

pub(crate) struct ClothSim {
    pub fabric: Fabric,
    pub x: Vec<Vec3>,
    pub v: Vec<Vec3>,
    pub p: Vec<Vec3>,
    pub mass: Vec<f32>,
    pub w: Vec<f32>,
    pub area: Vec<f32>,
    edges: Vec<Edge>,
    hinges: Vec<Hinge>,
    pub triangles: Arc<Vec<[u32; 3]>>,
    /// Points within one edge of each point, itself included.
    pub ring: Vec<Vec<u32>>,
    samples: Vec<[f32; 3]>,
    pub radius: f32,
    pub asleep: bool,
    still_s: f32,
    pub max_speed: f32,
    pub low: Vec3,
    pub high: Vec3,
    pub pushes: Vec<Push>,
    pub touched: Vec<usize>,
    /// A point held in place, while a garment is being laid down.
    pub pin: Option<(u32, Vec3)>,
    near: Vec<usize>,
    contacts: Vec<Contact>,
    anchors: Vec<Anchor>,
    shift: Vec<Vec3>,
    shifts: Vec<u32>,
    lambda: Vec<f32>,
}

pub(crate) struct Env<'a> {
    pub h: f32,
    pub gravity: Vec3,
    pub wind: Vec3,
    pub colliders: &'a [Collider],
    pub placed: &'a [Placed],
}

/// Where a finger holds a triangle: static friction keeps that place of the cloth at that place of the geom
/// until the pull on it exceeds what friction can hold.
#[derive(Clone, Copy)]
struct Anchor {
    tri: u32,
    geom: usize,
    local: Vec3,
    /// The geom's normal there, in the geom's frame: the hold is only along its surface.
    normal: Vec3,
    b: [f32; 3],
    /// How far friction can hold it back in one step.
    cap_m: f32,
}

fn cot(a: Vec3, b: Vec3) -> f32 {
    a.dot(b) / a.cross(b).length().max(1e-12)
}

impl ClothSim {
    pub fn new(pattern: &Pattern, fabric: Fabric, start: Vec<Vec3>, h: f32) -> Self {
        let n = pattern.flat.len();
        let flat = |i: u32| {
            let f: Vec2 = pattern.flat[i as usize];
            f.extend(0.0)
        };
        let mut area = vec![0.0; n];
        let mut ring: Vec<Vec<u32>> = (0..n as u32).map(|i| vec![i]).collect();
        for t in &pattern.triangles {
            let [a, b, c] = t.map(flat);
            let share = (b - a).cross(c - a).length() / 6.0;
            for &v in t {
                area[v as usize] += share;
                for &u in t {
                    if !ring[v as usize].contains(&u) {
                        ring[v as usize].push(u);
                    }
                }
            }
        }
        // Adjacent triangles, for an edge's share of the area.
        let mut edge_area = std::collections::BTreeMap::new();
        for t in &pattern.triangles {
            let [a, b, c] = t.map(flat);
            let third = (b - a).cross(c - a).length() / 2.0;
            for k in 0..3 {
                let (p, q) = (t[k], t[(k + 1) % 3]);
                *edge_area.entry([p.min(q), p.max(q)]).or_insert(0.0) += third;
            }
        }
        let alpha = |k: f32| 1.0 / (k * h * h);
        let edges = pattern
            .edges
            .iter()
            .map(|&([a, b], rest)| {
                // Matches the stretching of a square grid of two triangles per cell.
                let k = 0.8 * fabric.stretch_n_per_m * edge_area[&[a, b]] / (rest * rest);
                Edge {
                    a,
                    b,
                    rest,
                    compliance: alpha(k),
                }
            })
            .collect();
        let hinges = pattern
            .hinges
            .iter()
            .map(|&v| {
                let [x0, x1, x2, x3] = v.map(flat);
                let (e0, e1, e2, e3, e4) = (x1 - x0, x2 - x0, x3 - x0, x2 - x1, x3 - x1);
                let (c01, c02, c03, c04) = (cot(e0, e1), cot(e0, e2), cot(-e0, e3), cot(-e0, e4));
                let areas = (e0.cross(e1).length() + e0.cross(e2).length()) / 2.0;
                Hinge {
                    v,
                    k: [c03 + c04, c01 + c02, -c01 - c03, -c02 - c04],
                    compliance: alpha(1.5 * fabric.bending_n_m / areas),
                }
            })
            .collect();
        let per_side = (pattern.spacing_m * 1.5 / SAMPLE_M).ceil().max(1.0) as usize;
        let mut samples = Vec::new();
        let s = per_side as f32;
        for i in 0..per_side {
            for j in 0..per_side - i {
                let (a, b) = ((i as f32 + 1.0 / 3.0) / s, (j as f32 + 1.0 / 3.0) / s);
                samples.push([a, b, 1.0 - a - b]);
                if i + j + 1 < per_side {
                    let (a, b) = ((i as f32 + 2.0 / 3.0) / s, (j as f32 + 2.0 / 3.0) / s);
                    samples.push([a, b, 1.0 - a - b]);
                }
            }
        }
        let w = pattern.mass_kg.iter().map(|m| 1.0 / m).collect();
        let mut sim = Self {
            radius: fabric.thickness_m / 2.0,
            fabric,
            v: vec![Vec3::ZERO; n],
            p: start.clone(),
            x: start,
            mass: pattern.mass_kg.clone(),
            w,
            area,
            lambda: vec![0.0; pattern.edges.len() + pattern.hinges.len()],
            edges,
            hinges,
            triangles: Arc::new(pattern.triangles.clone()),
            ring,
            samples,
            asleep: false,
            still_s: 0.0,
            max_speed: 0.0,
            low: Vec3::ZERO,
            high: Vec3::ZERO,
            pushes: Vec::new(),
            touched: Vec::new(),
            pin: None,
            near: Vec::new(),
            contacts: Vec::new(),
            anchors: Vec::new(),
            shift: vec![Vec3::ZERO; n],
            shifts: vec![0; n],
        };
        sim.bounds();
        sim
    }

    fn bounds(&mut self) {
        let points = self.x.iter().chain(&self.p);
        self.low = points.clone().copied().fold(Vec3::INFINITY, Vec3::min);
        self.high = points.copied().fold(Vec3::NEG_INFINITY, Vec3::max);
    }

    pub fn region(&self, margin: f32) -> (Vec3, Vec3) {
        (self.low - margin, self.high + margin)
    }

    pub fn wake(&mut self) {
        self.asleep = false;
        self.still_s = 0.0;
    }

    /// Gravity, air and the place each point would reach.
    pub fn predict(&mut self, env: &Env) {
        let h = env.h;
        for (v, w) in self.v.iter_mut().zip(&self.w) {
            if *w > 0.0 {
                *v += env.gravity * h;
            }
        }
        for t in self.triangles.iter() {
            let [a, b, c] = t.map(|i| self.x[i as usize]);
            let cross = (b - a).cross(c - a);
            let area = cross.length() / 2.0;
            if area < 1e-12 {
                continue;
            }
            let n = cross / (2.0 * area);
            let mean = t.iter().map(|&i| self.v[i as usize]).sum::<Vec3>() / 3.0;
            let across = (env.wind - mean).dot(n);
            let force = 0.5 * AIR_KG_M3 * CD_PLATE * area * across * across.abs() * n;
            for &i in t {
                self.v[i as usize] += force / 3.0 * self.w[i as usize] * h;
            }
        }
        if let Some((i, _)) = self.pin {
            self.w[i as usize] = 0.0;
            self.v[i as usize] = Vec3::ZERO;
        }
        for ((p, x), v) in self.p.iter_mut().zip(&self.x).zip(&self.v) {
            *p = *x + *v * h;
        }
        if let Some((i, at)) = self.pin {
            self.p[i as usize] = at;
        }
        self.bounds();
        let (low, high) = self.region(self.radius + 0.01);
        self.near.clear();
        for (k, placed) in env.placed.iter().enumerate() {
            let c = &env.colliders[placed.collider];
            let closest = placed.pos.clamp(low, high);
            if matches!(c.form, Form::Plane) || closest.distance(placed.pos) <= c.rbound {
                self.near.push(k);
            }
        }
    }

    /// Stretching and bending, with the cloth that fingers hold held in the same loop: friction outside the
    /// loop would lose every step to the stiff seams.
    pub fn solve(&mut self, env: &Env) {
        self.lambda.fill(0.0);
        let held: Vec<(Anchor, Vec3, Vec3)> = self
            .anchors
            .iter()
            .filter_map(|a| {
                let placed = env
                    .placed
                    .iter()
                    .find(|p| env.colliders[p.collider].geom == a.geom)?;
                Some((*a, placed.pos + placed.rot * a.local, placed.rot * a.normal))
            })
            .collect();
        let mut pulled = vec![Vec3::ZERO; held.len()];
        for _ in 0..ITERATIONS {
            for (e, lambda) in self.edges.iter().zip(&mut self.lambda) {
                let (a, b) = (e.a as usize, e.b as usize);
                let (wa, wb) = (self.w[a], self.w[b]);
                let d = self.p[a] - self.p[b];
                let len = d.length();
                if len < 1e-9 || wa + wb == 0.0 {
                    continue;
                }
                let n = d / len;
                let c = len - e.rest;
                let dl = (-c - e.compliance * *lambda) / (wa + wb + e.compliance);
                *lambda += dl;
                self.p[a] += wa * dl * n;
                self.p[b] -= wb * dl * n;
            }
            let lambdas = &mut self.lambda[self.edges.len()..];
            for (hinge, lambda) in self.hinges.iter().zip(lambdas) {
                let v = hinge.v.map(|i| i as usize);
                let sum: Vec3 = (0..4).map(|k| hinge.k[k] * self.p[v[k]]).sum();
                let c = sum.length();
                if c < 1e-9 {
                    continue;
                }
                let n = sum / c;
                let weights: f32 = (0..4).map(|k| self.w[v[k]] * hinge.k[k] * hinge.k[k]).sum();
                if weights == 0.0 {
                    continue;
                }
                let dl = (-c - hinge.compliance * *lambda) / (weights + hinge.compliance);
                *lambda += dl;
                for k in 0..4 {
                    self.p[v[k]] += self.w[v[k]] * hinge.k[k] * dl * n;
                }
            }
            for ((a, at, normal), total) in held.iter().zip(&mut pulled) {
                let on = On::Sample(a.tri, a.b);
                let slip = self.point(on) - *at;
                let want = *total + slip - slip.dot(*normal) * *normal;
                let held_back = want * (a.cap_m / want.length().max(a.cap_m));
                self.move_by(on, *total - held_back);
                *total = held_back;
            }
        }
    }

    fn sample(&self, tri: u32, b: [f32; 3]) -> (Vec3, Vec3, f32) {
        let t = self.triangles[tri as usize];
        let at = |pos: &[Vec3]| (0..3).map(|k| b[k] * pos[t[k] as usize]).sum::<Vec3>();
        let weight: f32 = (0..3).map(|k| b[k] * b[k] * self.w[t[k] as usize]).sum();
        (at(&self.p), at(&self.x), weight)
    }

    fn move_by(&mut self, on: On, by: Vec3) {
        match on {
            On::Point(i) => self.p[i as usize] += by,
            On::Sample(tri, b) => {
                let t = self.triangles[tri as usize];
                let weight: f32 = (0..3).map(|k| b[k] * b[k] * self.w[t[k] as usize]).sum();
                if weight > 0.0 {
                    for k in 0..3 {
                        self.p[t[k] as usize] += b[k] * self.w[t[k] as usize] / weight * by;
                    }
                }
            }
        }
    }

    fn spread(&mut self, on: On, by: Vec3) {
        match on {
            On::Point(i) => {
                self.shift[i as usize] += by;
                self.shifts[i as usize] += 1;
            }
            On::Sample(tri, b) => {
                let t = self.triangles[tri as usize];
                let weight: f32 = (0..3).map(|k| b[k] * b[k] * self.w[t[k] as usize]).sum();
                if weight > 0.0 {
                    for k in 0..3 {
                        let i = t[k] as usize;
                        self.shift[i] += b[k] * self.w[i] / weight * by;
                        self.shifts[i] += 1;
                    }
                }
            }
        }
    }

    fn apply_shifts(&mut self) {
        for ((p, s), n) in self.p.iter_mut().zip(&mut self.shift).zip(&mut self.shifts) {
            if *n > 0 {
                *p += *s / *n as f32;
            }
            *s = Vec3::ZERO;
            *n = 0;
        }
    }

    /// Contacts with MuJoCo's geoms, their friction, and the forces that the cloth puts on the bodies.
    pub fn collide(&mut self, env: &Env) {
        let h = env.h;
        let r = self.radius;
        self.contacts.clear();
        for &k in &self.near {
            let placed = &env.placed[k];
            let c = &env.colliders[placed.collider];
            let reach = c.rbound + r;
            let plane = matches!(c.form, Form::Plane);
            if c.grips {
                for (tri, t) in self.triangles.iter().enumerate() {
                    let corners = t.map(|i| self.p[i as usize]);
                    let mid = (corners[0] + corners[1] + corners[2]) / 3.0;
                    let size = corners.iter().map(|q| q.distance(mid)).fold(0.0, f32::max);
                    if mid.distance(placed.pos) > reach + size {
                        continue;
                    }
                    // One contact per triangle: where its samples that touch are, on average.
                    let (mut count, mut bary, mut normal, mut depth) =
                        (0, Vec3::ZERO, Vec3::ZERO, 0.0);
                    for &b in &self.samples {
                        let point: Vec3 = (0..3).map(|k| b[k] * corners[k]).sum();
                        let q = placed.rot.transpose() * (point - placed.pos);
                        let (d, n) = c.form.distance(q);
                        if d < r {
                            count += 1;
                            bary += Vec3::from_array(b);
                            normal += placed.rot * n;
                            depth += r - d;
                        }
                    }
                    if count > 0 {
                        let share = count as f32 / self.samples.len() as f32;
                        let held = self
                            .anchors
                            .iter()
                            .find(|a| a.tri == tri as u32 && a.geom == c.geom);
                        let b = held.map_or((bary / count as f32).to_array(), |a| a.b);
                        self.contacts.push(Contact {
                            placed: k,
                            on: On::Sample(tri as u32, b),
                            normal: normal.normalize_or(Vec3::Z),
                            depth: depth / count as f32,
                            area: self.tri_area(tri) * share,
                        });
                    }
                }
                continue;
            }
            for i in 0..self.p.len() {
                let point = self.p[i];
                if !plane && point.distance(placed.pos) > reach {
                    continue;
                }
                let q = placed.rot.transpose() * (point - placed.pos);
                let (d, n) = c.form.distance(q);
                if d < r {
                    self.contacts.push(Contact {
                        placed: k,
                        on: On::Point(i as u32),
                        normal: placed.rot * n,
                        depth: r - d,
                        area: self.area[i],
                    });
                }
            }
        }
        // Compliant, as the cloth gives under pressure, and Jacobi: a point squeezed from two sides stays in
        // the middle, and keeps being squeezed.
        let solid = r - self.fabric.solid_thickness_m() / 2.0;
        for k in 0..self.contacts.len() {
            let c = &self.contacts[k];
            let weight = match c.on {
                On::Point(i) => self.w[i as usize],
                On::Sample(tri, b) => self.sample(tri, b).2,
            };
            let compliance = 1.0 / (self.stiffness(c.area) * h * h);
            let give = c.depth * weight / (weight + compliance);
            let shift = give.max(c.depth - solid);
            let (on, by) = (c.on, c.normal * shift);
            self.spread(on, by);
        }
        let before: Vec<Vec3> = self.contacts.iter().map(|c| self.point(c.on)).collect();
        self.apply_shifts();
        self.pushes.clear();
        self.touched.clear();
        let push_resting = self.max_speed > MOVING_MPS;
        let mut anchors = Vec::new();
        for k in 0..self.contacts.len() {
            let (on, normal, depth, area) = {
                let c = &self.contacts[k];
                (c.on, c.normal, c.depth, c.area)
            };
            let placed = &env.placed[self.contacts[k].placed];
            let collider = &env.colliders[placed.collider];
            // Fingers hold a place on the cloth until it slips (static friction); elsewhere friction only
            // resists the slip of this step.
            let anchor = match on {
                On::Sample(tri, _) => self
                    .anchors
                    .iter()
                    .find(|a| a.tri == tri && a.geom == collider.geom)
                    .map(|a| placed.pos + placed.rot * a.local),
                On::Point(_) => None,
            };
            let (now, start, weight) = match on {
                On::Point(i) => (self.p[i as usize], self.x[i as usize], self.w[i as usize]),
                On::Sample(tri, b) => self.sample(tri, b),
            };
            if weight == 0.0 {
                continue;
            }
            // Samples share their triangle's points: the push that moved one moved only its share of
            // the cloth, while slipping it drags the points.
            let mass = 1.0 / weight;
            let share = match on {
                On::Point(_) => mass,
                On::Sample(..) => area * self.fabric.g_per_m2 / 1000.0,
            };
            let moved = (now - before[k]).dot(normal).max(0.0);
            let squeezed = self.stiffness(area) * (depth - moved).max(0.0);
            let normal_n = (share * moved / (h * h)).max(squeezed);
            let mu = if collider.first {
                collider.friction
            } else {
                collider.friction.max(self.fabric.friction)
            };
            let slip = match anchor {
                Some(held) => now - held,
                None => (now - start) - placed.surface_velocity(now) * h,
            };
            let slip = slip - slip.dot(normal) * normal;
            let cap = mu * normal_n * h * h / mass;
            let len = slip.length();
            let removed = if len <= cap { slip } else { slip * (cap / len) };
            self.move_by(on, -removed);
            if let On::Sample(tri, _) = on {
                anchors.push((tri, collider.geom, k, cap));
            }
            if !self.touched.contains(&collider.body) {
                self.touched.push(collider.body);
            }
            if placed.awake && (!collider.may_sleep || push_resting) {
                self.pushes.push(Push {
                    body: collider.body,
                    at: now,
                    force: -normal * normal_n + removed * mass / (h * h),
                });
            }
        }
        // Where the fingers hold the cloth now.
        self.anchors = anchors
            .into_iter()
            .map(|(tri, geom, k, cap_m)| {
                let placed = &env.placed[self.contacts[k].placed];
                let on = self.contacts[k].on;
                let b = match on {
                    On::Sample(_, b) => b,
                    On::Point(_) => [1.0 / 3.0; 3],
                };
                Anchor {
                    tri,
                    geom,
                    local: placed.rot.transpose() * (self.point(on) - placed.pos),
                    normal: placed.rot.transpose() * self.contacts[k].normal,
                    b,
                    cap_m,
                }
            })
            .collect();
    }

    /// Of a patch of cloth pressed against a surface (N/m): it gives on its own side, half its thickness.
    fn stiffness(&self, area: f32) -> f32 {
        2.0 * self.fabric.compression_pa_per_m() * area
    }

    fn point(&self, on: On) -> Vec3 {
        match on {
            On::Point(i) => self.p[i as usize],
            On::Sample(tri, b) => self.sample(tri, b).0,
        }
    }

    fn tri_area(&self, tri: usize) -> f32 {
        let [a, b, c] = self.triangles[tri].map(|i| self.p[i as usize]);
        (b - a).cross(c - a).length() / 2.0
    }

    /// New velocities, and sleep.
    pub fn finish(&mut self, h: f32) {
        let mut fastest: f32 = 0.0;
        for ((v, p), x) in self.v.iter_mut().zip(&self.p).zip(&mut self.x) {
            *v = (*p - *x) / h;
            *x = *p;
            fastest = fastest.max(v.length_squared());
        }
        if let Some((i, _)) = self.pin {
            self.w[i as usize] = 1.0 / self.mass[i as usize];
        }
        self.max_speed = fastest.sqrt();
        if self.max_speed < STILL_MPS && self.pin.is_none() {
            self.still_s += h;
            if self.still_s > SLEEP_S {
                self.asleep = true;
                self.v.fill(Vec3::ZERO);
                self.pushes.clear();
            }
        } else {
            self.still_s = 0.0;
        }
    }

    /// Points that cloth-to-cloth contacts move, before [`Self::settle_shifts`].
    pub fn shift_point(&mut self, i: usize, by: Vec3) {
        self.shift[i] += by;
        self.shifts[i] += 1;
    }

    pub fn settle_shifts(&mut self) {
        self.apply_shifts();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloth::GarmentKind;

    #[test]
    fn bending_energy_matches_a_bent_plate() {
        // A strip bent into a cylinder of radius R: energy ½·B·A/R².
        let kind = GarmentKind::HandTowel;
        let fabric = kind.fabric();
        let pattern = kind.cut().pattern(&fabric);
        let radius = 0.5;
        for turn in [0.0, 0.3, 0.785, 1.571] {
            let dir = Vec2::from_angle(turn);
            let bent: Vec<Vec3> = pattern
                .flat
                .iter()
                .map(|f| {
                    let along = f.dot(dir);
                    let across = f.perp_dot(dir);
                    let angle = along / radius;
                    let u = radius * angle.sin();
                    let p = dir * u + dir.perp() * -across;
                    Vec3::new(p.x, p.y, radius * (1.0 - angle.cos()))
                })
                .collect();
            let sim = ClothSim::new(&pattern, fabric.clone(), bent.clone(), 1.0);
            let energy: f32 = sim
                .hinges
                .iter()
                .map(|hinge| {
                    let sum: Vec3 = (0..4).map(|k| hinge.k[k] * bent[hinge.v[k] as usize]).sum();
                    0.5 / hinge.compliance * sum.length_squared()
                })
                .sum();
            let expected = 0.5 * fabric.bending_n_m * 0.5 * 0.9 / (radius * radius);
            let ratio = energy / expected;
            assert!(
                (1.0..2.5).contains(&ratio),
                "{ratio} times as stiff at {turn}"
            );
        }
    }
}
