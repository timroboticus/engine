//! Clothes, towels and blankets: cloth of our own beside MuJoCo, coupled to it by contact forces
//! ([ADR 0030](https://github.com/timroboticus/robots/blob/main/docs/decisions/0030-cloth.md)).
//!
//! Spawn a [`Garment`] with a `Transform`. On the next update the engine lays it down there and lets it
//! settle, then simulates it in every physics step and shows it as [`ClothShape`].

mod colliders;
mod fabric;
mod pattern;
mod solver;
#[cfg(test)]
mod tests;
pub(crate) mod view;

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex};

use bevy::prelude::*;
use mujoco_rs::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub use fabric::Fabric;
pub use pattern::GarmentKind;

use crate::mj::{point_from_mj, point_to_mj};
use crate::scene::SpawnOrder;
use crate::sim::Data;
use colliders::{Collider, Placed, place};
use solver::{ClothSim, Env};

/// How many steps the forces on bodies take to follow the cloth.
const FORCE_LAG_STEPS: f32 = 4.0;
const GRAVITY: Vec3 = Vec3::new(0.0, 0.0, -9.81);

/// How a garment is put down at its pose.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lay {
    /// Spread out, dropped from 2 cm above the pose: on a bed, a table or the floor.
    Flat,
    /// Held up by one point, lowered in small circles and let go, so it lies in a heap.
    Crumpled,
    /// Folded in half this many times, width first, and put down.
    Folded(u8),
    /// Spread out above the pose and let fall over what is below, such as a chair's back, a rail or a hook.
    /// Put the pose at the top of it.
    Hung,
}

/// A piece of cloth. Spawn it with a `Transform`: the middle of the garment, laid out flat, with its top
/// (collar, waist, the open end) towards the pose's −Z and its front up (+Y).
#[derive(Component, Clone, Debug)]
#[require(SpawnOrder, Transform, Visibility)]
pub struct Garment {
    pub kind: GarmentKind,
    pub fabric: Fabric,
    pub color: Color,
    pub lay: Lay,
    /// How a crumpled one falls. The same seed in the same place gives the same heap.
    pub seed: u64,
}

impl Garment {
    /// Of its usual fabric, lying flat.
    pub fn new(kind: GarmentKind) -> Self {
        Self {
            kind,
            fabric: kind.fabric(),
            color: Color::srgb(0.7, 0.7, 0.75),
            lay: Lay::Flat,
            seed: 0,
        }
    }

    pub fn laid(mut self, lay: Lay) -> Self {
        self.lay = lay;
        self
    }

    pub fn colored(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    pub fn seeded(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Where a garment is, in the world (Bevy frame). The engine adds it once the garment is laid down,
/// and sets the garment's `Transform` to identity.
#[derive(Component, Clone, Debug)]
pub struct ClothShape {
    pub points: Vec<Vec3>,
    pub triangles: Arc<Vec<[u32; 3]>>,
    /// Kilograms per point.
    pub mass_kg: Arc<Vec<f32>>,
    /// At rest and not simulated until something moves near it.
    pub asleep: bool,
    /// Bodies of trees that it touched in the last update.
    pub touching: Vec<Entity>,
}

impl ClothShape {
    pub fn center_of_mass(&self) -> Vec3 {
        let total: f32 = self.mass_kg.iter().sum();
        let sum: Vec3 = self
            .points
            .iter()
            .zip(self.mass_kg.iter())
            .map(|(p, m)| *p * *m)
            .sum();
        sum / total
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        let low = self.points.iter().copied().fold(Vec3::INFINITY, Vec3::min);
        let high = self
            .points
            .iter()
            .copied()
            .fold(Vec3::NEG_INFINITY, Vec3::max);
        (low, high)
    }
}

/// All garments of a world.
#[derive(Resource, Default)]
pub(crate) struct ClothWorld {
    sims: Vec<(Entity, ClothSim)>,
    colliders: Vec<Collider>,
    model: usize,
    placed: Vec<Placed>,
    qfrc: Vec<f64>,
    /// Forces and torques on bodies (about their centre of mass), as MuJoCo gets them.
    forces: Vec<(usize, Vec3, Vec3)>,
    faces: Vec<Face>,
    cells: Vec<(u64, u32)>,
    starts: Vec<usize>,
    sorted: Vec<u32>,
    hits: Vec<(usize, usize, Vec3)>,
    colors: Vec<Vec3>,
    /// What cameras see, until a garment moves.
    picture: Option<Arc<Vec<ClothLook>>>,
}

/// A garment as robot cameras see it: where its points are (Bevy frame), its triangles and its linear
/// sRGB reflectance.
#[derive(Clone, Debug)]
pub(crate) struct ClothLook {
    pub points: Vec<Vec3>,
    pub triangles: Arc<Vec<[u32; 3]>>,
    pub albedo: Vec3,
}

/// A triangle for cloth-to-cloth contacts in this step.
struct Face {
    sim: u32,
    tri: [u32; 3],
    a: Vec3,
    b: Vec3,
    c: Vec3,
    n: Vec3,
    area2: f32,
    a0: Vec3,
    n0: Vec3,
    low: Vec3,
    high: Vec3,
}

/// Cells of the grid that finds triangles near a point.
const CELL_M: f32 = 0.05;
const BUCKETS: usize = 1 << 13;

type Settled = Arc<Vec<Vec<Vec3>>>;

/// Laid-down garments by what they are, where, and what is around them.
static SETTLED: Mutex<Option<HashMap<u64, Settled>>> = Mutex::new(None);
const SETTLED_KEPT: usize = 256;

impl ClothWorld {
    pub fn active(&self) -> bool {
        !self.sims.is_empty()
    }

    /// Lays down new garments and forgets those that are gone.
    pub fn adopt(&mut self, world: &mut World, model: &Arc<MjModel>, data: &Data, h: f32) {
        let key = Arc::as_ptr(model) as usize;
        if key != self.model {
            self.model = key;
            self.colliders = colliders::colliders(model);
        }
        let before = self.sims.len();
        let mut kept = self.sims.iter().map(|(e, _)| world.get_entity(*e).is_ok());
        self.colors.retain(|_| kept.next().unwrap_or(false));
        self.sims.retain(|(e, _)| world.get_entity(*e).is_ok());
        if self.sims.len() != before {
            self.picture = None;
        }
        let mut new: Vec<(SpawnOrder, Entity, Garment, Transform)> = world
            .query_filtered::<(&SpawnOrder, Entity, &Garment, &Transform), Without<ClothShape>>()
            .iter(world)
            .map(|(o, e, g, t)| (*o, e, g.clone(), *t))
            .collect();
        if new.is_empty() {
            return;
        }
        new.sort_by_key(|n| n.0);
        let laid: Vec<(Garment, Transform)> = new.iter().map(|n| (n.2.clone(), n.3)).collect();
        let settled = self.lay_down(&laid, data, h);
        for ((_, entity, garment, _), points) in new.into_iter().zip(settled.iter()) {
            let pattern = garment.kind.cut().pattern(&garment.fabric);
            let mut sim = ClothSim::new(&pattern, garment.fabric.clone(), points.clone(), h);
            sim.asleep = true;
            let shape = ClothShape {
                points: points.iter().map(|p| point_from_mj(*p)).collect(),
                triangles: sim.triangles.clone(),
                mass_kg: Arc::new(pattern.mass_kg.clone()),
                asleep: true,
                touching: Vec::new(),
            };
            world
                .entity_mut(entity)
                .insert((shape, Transform::IDENTITY));
            self.sims.push((entity, sim));
            let c = garment.color.to_linear();
            self.colors.push(Vec3::new(c.red, c.green, c.blue));
        }
        self.picture = None;
    }

    /// The garments as they are now, for robot cameras.
    pub fn picture(&mut self) -> Arc<Vec<ClothLook>> {
        if self.sims.iter().any(|(_, s)| !s.asleep) {
            self.picture = None;
        }
        self.picture
            .get_or_insert_with(|| {
                let looks = self.sims.iter().zip(&self.colors);
                Arc::new(
                    looks
                        .map(|((_, sim), color)| ClothLook {
                            points: sim.x.iter().map(|p| point_from_mj(*p)).collect(),
                            triangles: sim.triangles.clone(),
                            albedo: *color,
                        })
                        .collect(),
                )
            })
            .clone()
    }

    fn lay_down(&mut self, garments: &[(Garment, Transform)], data: &Data, h: f32) -> Settled {
        let mut sims: Vec<(Entity, ClothSim)> = Vec::new();
        let mut scripts = Vec::new();
        for (garment, pose) in garments {
            let pattern = garment.kind.cut().pattern(&garment.fabric);
            let (start, script) = start(garment, *pose, &pattern);
            let sim = ClothSim::new(&pattern, garment.fabric.clone(), start, h);
            sims.push((Entity::PLACEHOLDER, sim));
            scripts.push(script);
        }
        let regions: Vec<(Vec3, Vec3)> = sims.iter().map(|(_, s)| s.region(1.0)).collect();
        place(&self.colliders, data, &regions, h, &mut self.placed);
        for p in &mut self.placed {
            p.velocity = Vec3::ZERO;
            p.spin = Vec3::ZERO;
            p.awake = false;
            p.moving = false;
        }
        let mut hasher = DefaultHasher::new();
        for ((garment, pose), _) in garments.iter().zip(&sims) {
            (garment.kind, garment.fabric.name, garment.lay, garment.seed).hash(&mut hasher);
            for x in pose
                .translation
                .to_array()
                .iter()
                .chain(&pose.rotation.to_array())
            {
                x.to_bits().hash(&mut hasher);
            }
        }
        for p in &self.placed {
            let c = &self.colliders[p.collider];
            for x in p.pos.to_array().iter().chain(&p.rot.to_cols_array()) {
                x.to_bits().hash(&mut hasher);
            }
            (c.rbound.to_bits(), c.geom).hash(&mut hasher);
        }
        let key = hasher.finish();
        if let Some(done) = SETTLED.lock().unwrap().as_ref().and_then(|m| m.get(&key)) {
            return done.clone();
        }
        let steps = scripts.iter().map(|s| s.steps(h)).max().unwrap_or(0);
        std::mem::swap(&mut self.sims, &mut sims);
        for k in 0..steps {
            let t = k as f32 * h;
            for ((_, sim), script) in self.sims.iter_mut().zip(&scripts) {
                sim.pin = script.pin(t);
            }
            self.advance(h, Vec3::ZERO);
        }
        std::mem::swap(&mut self.sims, &mut sims);
        let done: Settled = Arc::new(sims.into_iter().map(|(_, s)| s.x).collect());
        let mut cache = SETTLED.lock().unwrap();
        let cache = cache.get_or_insert_with(HashMap::new);
        if cache.len() >= SETTLED_KEPT {
            cache.clear();
        }
        cache.insert(key, done.clone());
        done
    }

    /// Adds the forces of cloth on bodies to MuJoCo's applied forces, before a step. Pressed cloth is as stiff
    /// as a solid, which a force applied from outside MuJoCo can't follow from step to step; the forces
    /// follow what the cloth gives over [`FORCE_LAG_STEPS`] steps.
    pub fn push(&mut self, data: &mut Data) {
        let mut target: Vec<(usize, Vec3, Vec3)> = Vec::new();
        for (_, sim) in &self.sims {
            for push in &sim.pushes {
                let center = Vec3::from_array(data.xipos()[push.body].map(|x| x as f32));
                let torque = (push.at - center).cross(push.force);
                match target.iter_mut().find(|b| b.0 == push.body) {
                    Some(b) => {
                        b.1 += push.force;
                        b.2 += torque;
                    }
                    None => target.push((push.body, push.force, torque)),
                }
            }
        }
        if target.is_empty() && self.forces.is_empty() {
            return;
        }
        for &(body, ..) in &target {
            if !self.forces.iter().any(|f| f.0 == body) {
                self.forces.push((body, Vec3::ZERO, Vec3::ZERO));
            }
        }
        let share = 1.0 / FORCE_LAG_STEPS;
        for (body, force, torque) in &mut self.forces {
            let (f, t) = target
                .iter()
                .find(|b| b.0 == *body)
                .map_or((Vec3::ZERO, Vec3::ZERO), |b| (b.1, b.2));
            *force += (f - *force) * share;
            *torque += (t - *torque) * share;
        }
        self.forces
            .retain(|(_, f, t)| f.length() > 1e-4 || t.length() > 1e-6);
        let nv = data.model().ffi().nv as usize;
        self.qfrc.clear();
        self.qfrc.resize(nv, 0.0);
        for &(body, force, torque) in &self.forces {
            let center = data.xipos()[body];
            let f = force.to_array().map(f64::from);
            let t = torque.to_array().map(f64::from);
            data.apply_ft(&f, &t, &center, body, &mut self.qfrc)
                .expect("a body of the model");
        }
        data.qfrc_applied_mut().copy_from_slice(&self.qfrc);
    }

    /// One physics step of all garments, after MuJoCo's.
    pub fn step(&mut self, data: &Data, wind: Vec3, h: f32) {
        let regions: Vec<(Vec3, Vec3)> = self.sims.iter().map(|(_, s)| s.region(0.02)).collect();
        place(&self.colliders, data, &regions, h, &mut self.placed);
        self.advance(h, point_to_mj(wind));
    }

    fn advance(&mut self, h: f32, wind: Vec3) {
        let windy = wind != Vec3::ZERO;
        let moving: Vec<(Vec3, Vec3)> = self
            .sims
            .iter()
            .filter(|(_, s)| !s.asleep && s.max_speed > 0.02)
            .map(|(_, s)| s.region(0.01))
            .collect();
        for (_, sim) in &mut self.sims {
            if !sim.asleep {
                continue;
            }
            let (low, high) = sim.region(0.01);
            let bodies = self.placed.iter().any(|p| {
                let reach = self.colliders[p.collider].rbound;
                p.moving && p.pos.clamp(low, high).distance(p.pos) <= reach
            });
            let cloth = moving
                .iter()
                .any(|(l, hi)| l.cmple(high).all() && hi.cmpge(low).all());
            if windy || bodies || cloth || sim.pin.is_some() {
                sim.wake();
            }
        }
        let env = Env {
            h,
            gravity: GRAVITY,
            wind,
            colliders: &self.colliders,
            placed: &self.placed,
        };
        for (_, sim) in self.sims.iter_mut().filter(|(_, s)| !s.asleep) {
            sim.predict(&env);
        }
        for (_, sim) in self.sims.iter_mut().filter(|(_, s)| !s.asleep) {
            sim.solve(&env);
        }
        self.cloth_contacts(h);
        let env = Env {
            h,
            gravity: GRAVITY,
            wind,
            colliders: &self.colliders,
            placed: &self.placed,
        };
        for (_, sim) in self.sims.iter_mut() {
            if sim.asleep {
                sim.pushes.clear();
                sim.touched.clear();
                continue;
            }
            sim.collide(&env);
            sim.finish(h);
        }
    }

    /// Points against triangles, of the same garment and of others, on the side where they were.
    fn cloth_contacts(&mut self, h: f32) {
        let awake: Vec<usize> = (0..self.sims.len())
            .filter(|&s| !self.sims[s].1.asleep)
            .collect();
        if awake.is_empty() {
            return;
        }
        let regions: Vec<(Vec3, Vec3)> = self.sims.iter().map(|(_, s)| s.region(0.01)).collect();
        let involved: Vec<usize> = (0..self.sims.len())
            .filter(|&s| {
                awake.iter().any(|&a| {
                    let (l, h) = regions[a];
                    let (l2, h2) = regions[s];
                    l.cmple(h2).all() && h.cmpge(l2).all()
                })
            })
            .collect();
        let bucket = |c: IVec3| {
            let h = (c.x as u32).wrapping_mul(73_856_093)
                ^ (c.y as u32).wrapping_mul(19_349_663)
                ^ (c.z as u32).wrapping_mul(83_492_791);
            (h as usize) & (BUCKETS - 1)
        };
        let key = |p: Vec3| bucket((p / CELL_M).floor().as_ivec3());
        self.faces.clear();
        self.cells.clear();
        for &s in &involved {
            let sim = &self.sims[s].1;
            for tri in sim.triangles.iter() {
                let [a, b, c] = tri.map(|i| sim.p[i as usize]);
                let cross = (b - a).cross(c - a);
                let area2 = cross.length();
                if area2 < 1e-10 {
                    continue;
                }
                let [a0, b0, c0] = tri.map(|i| sim.x[i as usize]);
                let margin = sim.radius * 2.0;
                let low = a.min(b).min(c) - margin;
                let high = a.max(b).max(c) + margin;
                let face = Face {
                    sim: s as u32,
                    tri: *tri,
                    a,
                    b,
                    c,
                    n: cross / area2,
                    area2,
                    a0,
                    n0: (b0 - a0).cross(c0 - a0).normalize_or_zero(),
                    low,
                    high,
                };
                let id = self.faces.len() as u32;
                self.faces.push(face);
                let (lo, hi) = (
                    (low / CELL_M).floor().as_ivec3(),
                    (high / CELL_M).floor().as_ivec3(),
                );
                for i in lo.x..=hi.x {
                    for j in lo.y..=hi.y {
                        for k in lo.z..=hi.z {
                            self.cells.push((bucket(IVec3::new(i, j, k)) as u64, id));
                        }
                    }
                }
            }
        }
        // Sorted by bucket, by counting.
        self.starts.clear();
        self.starts.resize(BUCKETS + 1, 0);
        for &(b, _) in &self.cells {
            self.starts[b as usize + 1] += 1;
        }
        for b in 0..BUCKETS {
            self.starts[b + 1] += self.starts[b];
        }
        self.sorted.clear();
        self.sorted.resize(self.cells.len(), 0);
        let mut next = self.starts.clone();
        for &(b, id) in &self.cells {
            self.sorted[next[b as usize]] = id;
            next[b as usize] += 1;
        }
        self.hits.clear();
        for &s in &awake {
            let sim = &self.sims[s].1;
            for i in 0..sim.p.len() {
                if sim.w[i] == 0.0 {
                    continue;
                }
                let q = sim.p[i];
                let k = key(q);
                for &id in &self.sorted[self.starts[k]..self.starts[k + 1]] {
                    let f = &self.faces[id as usize];
                    if q.cmplt(f.low).any() || q.cmpgt(f.high).any() {
                        continue;
                    }
                    let s2 = f.sim as usize;
                    let tri = f.tri;
                    if s2 == s && tri.iter().any(|v| sim.ring[i].contains(v)) {
                        continue;
                    }
                    let other = &self.sims[s2].1;
                    let gap = sim.radius + other.radius;
                    let (a, b, c, n, area2) = (f.a, f.b, f.c, f.n, f.area2);
                    let dist = (q - a).dot(n);
                    if dist.abs() >= gap {
                        continue;
                    }
                    let on = q - dist * n;
                    let bu = (c - b).cross(on - b).dot(n) / area2;
                    let bv = (a - c).cross(on - c).dot(n) / area2;
                    let bw = 1.0 - bu - bv;
                    if bu < 0.0 || bv < 0.0 || bw < 0.0 {
                        continue;
                    }
                    let bary = [bu, bv, bw];
                    let before = (sim.x[i] - f.a0).dot(f.n0);
                    let side = if before.abs() > 1e-7 {
                        before.signum()
                    } else {
                        dist.signum()
                    };
                    let short = gap - side * dist;
                    if short <= 0.0 {
                        continue;
                    }
                    let ws: [f32; 3] = std::array::from_fn(|k| {
                        if other.asleep {
                            0.0
                        } else {
                            other.w[tri[k] as usize]
                        }
                    });
                    let total = sim.w[i] + (0..3).map(|k| bary[k] * bary[k] * ws[k]).sum::<f32>();
                    // Both layers give, one after the other.
                    let pa_per_m = sim
                        .fabric
                        .compression_pa_per_m()
                        .min(other.fabric.compression_pa_per_m());
                    let compliance = 1.0 / (pa_per_m * sim.area[i] * h * h);
                    let solid = gap
                        - (sim.fabric.solid_thickness_m() + other.fabric.solid_thickness_m()) / 2.0;
                    let give = (short * total / (total + compliance)).max(short - solid);
                    let along = side * n * give / total;
                    // Friction between the layers, as much as the push allows.
                    let moved_tri: Vec3 = (0..3)
                        .map(|k| bary[k] * (other.p[tri[k] as usize] - other.x[tri[k] as usize]))
                        .sum();
                    let slip = (q - sim.x[i]) - moved_tri;
                    let slip = slip - slip.dot(n) * n;
                    let cap = sim.fabric.friction.max(other.fabric.friction) * give;
                    let len = slip.length();
                    let stop = if len <= cap { slip } else { slip * cap / len } / total;
                    self.hits.push((s, i, sim.w[i] * (along - stop)));
                    for k in 0..3 {
                        if ws[k] > 0.0 {
                            let by = -bary[k] * ws[k] * (along - stop);
                            self.hits.push((s2, tri[k] as usize, by));
                        }
                    }
                }
            }
        }
        for &(s, i, by) in &self.hits {
            self.sims[s].1.shift_point(i, by);
        }
        for &s in &awake {
            self.sims[s].1.settle_shifts();
        }
    }

    /// Writes where the garments are into their [`ClothShape`]s.
    pub fn sync(&self, world: &mut World, bodies: &[(Entity, usize)]) {
        for (entity, sim) in &self.sims {
            let Some(mut shape) = world.get_mut::<ClothShape>(*entity) else {
                continue;
            };
            if shape.asleep && sim.asleep {
                continue;
            }
            shape.asleep = sim.asleep;
            for (out, p) in shape.points.iter_mut().zip(&sim.x) {
                *out = point_from_mj(*p);
            }
            shape.touching = sim
                .touched
                .iter()
                .filter_map(|&id| bodies.iter().find(|b| b.1 == id).map(|b| b.0))
                .collect();
        }
    }
}

/// How a garment is held while it is laid down.
enum Script {
    Free {
        seconds: f32,
    },
    Lowered {
        point: u32,
        from: Vec3,
        to: Vec3,
        circle_m: f32,
        phase: f32,
    },
}

const HANG_S: f32 = 0.8;
const LOWER_MPS: f32 = 0.4;
const SETTLE_S: f32 = 1.5;

impl Script {
    fn lowering_s(from: Vec3, to: Vec3) -> f32 {
        (from.z - to.z).max(0.0) / LOWER_MPS
    }

    fn steps(&self, h: f32) -> usize {
        let seconds = match self {
            Script::Free { seconds } => *seconds,
            Script::Lowered { from, to, .. } => HANG_S + Self::lowering_s(*from, *to) + SETTLE_S,
        };
        (seconds / h).ceil() as usize
    }

    fn pin(&self, t: f32) -> Option<(u32, Vec3)> {
        let Script::Lowered {
            point,
            from,
            to,
            circle_m,
            phase,
        } = self
        else {
            return None;
        };
        let down = Self::lowering_s(*from, *to);
        if t < HANG_S {
            return Some((*point, *from));
        }
        let s = t - HANG_S;
        if s > down {
            return None;
        }
        let share = s / down.max(1e-3);
        let turn = std::f32::consts::TAU * s + phase;
        let around = Vec3::new(turn.cos(), turn.sin(), 0.0) * circle_m * share;
        Some((*point, from.lerp(*to, share) + around))
    }
}

/// Points of a garment where it starts to be laid down (MuJoCo frame), and how it is held.
fn start(garment: &Garment, pose: Transform, pattern: &pattern::Pattern) -> (Vec<Vec3>, Script) {
    let t = garment.fabric.thickness_m;
    let lift = |layer: u8| if layer == 0 { t } else { 0.0 };
    let world = |local: Vec3| point_to_mj(pose.transform_point(local));
    let flat = |up: f32| -> Vec<Vec3> {
        pattern
            .flat
            .iter()
            .zip(&pattern.layer)
            .map(|(f, &l)| world(Vec3::new(f.x, up + lift(l), -f.y)))
            .collect()
    };
    match garment.lay {
        Lay::Flat | Lay::Hung => (flat(0.02), Script::Free { seconds: SETTLE_S }),
        Lay::Folded(times) => {
            let mut uv: Vec<Vec2> = pattern.flat.clone();
            let mut level: Vec<u32> = pattern.layer.iter().map(|&l| u32::from(l == 0)).collect();
            let mut levels = if pattern.layer.contains(&1) { 2 } else { 1 };
            for fold in 0..times {
                let axis = usize::from(fold % 2 == 1);
                let mid = {
                    let (lo, hi) = uv
                        .iter()
                        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| {
                            (lo.min(p[axis]), hi.max(p[axis]))
                        });
                    (lo + hi) / 2.0
                };
                for (p, l) in uv.iter_mut().zip(&mut level) {
                    if p[axis] > mid + 1e-6 {
                        p[axis] = 2.0 * mid - p[axis];
                        *l = 2 * levels - 1 - *l;
                    }
                }
                levels *= 2;
            }
            let low = uv.iter().copied().fold(Vec2::INFINITY, Vec2::min);
            let high = uv.iter().copied().fold(Vec2::NEG_INFINITY, Vec2::max);
            let mid = (low + high) / 2.0;
            let points = uv
                .iter()
                .zip(&level)
                .map(|(f, &l)| {
                    world(Vec3::new(
                        f.x - mid.x,
                        0.002 + (l as f32 + 0.5) * t,
                        mid.y - f.y,
                    ))
                })
                .collect();
            (points, Script::Free { seconds: 0.5 })
        }
        Lay::Crumpled => {
            let mut rng = ChaCha8Rng::seed_from_u64(garment.seed);
            let point = rng.random_range(0..pattern.flat.len()) as u32;
            let size = pattern
                .flat
                .iter()
                .fold(Vec2::ZERO, |m, f| m.max(f.abs()))
                .max_element()
                * 2.0;
            let hold = point_to_mj(pose.translation);
            let lifted = size * 0.6 + 0.1;
            let pinned = pattern.flat[point as usize];
            let points: Vec<Vec3> = flat(lifted)
                .into_iter()
                .map(|p| {
                    p - (world(Vec3::new(pinned.x, lifted, -pinned.y)) - hold - Vec3::Z * lifted)
                })
                .collect();
            let script = Script::Lowered {
                point,
                from: hold + Vec3::Z * lifted,
                to: hold + Vec3::Z * 0.03,
                circle_m: rng.random_range(0.04..0.1) * size,
                phase: rng.random_range(0.0..std::f32::consts::TAU),
            };
            (points, script)
        }
    }
}
