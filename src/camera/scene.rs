//! What the renderer gets to see: the geoms and lamps of one world, and how they moved while a
//! picture was being taken.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bevy::prelude::*;

use crate::light::{Lamp, Sky};
use crate::mesh::Bounds;
use crate::scene::{BodyDef, GeomDef, Shape, Tiles};

/// Poses per body and picture, evenly spaced from the first to the last moment of it.
pub(crate) const KEYS: usize = 8;
/// Distance between the points of [`Scene::light_grid`].
pub(crate) const GRID_M: Vec3 = Vec3::new(0.5, 0.45, 0.5);
/// Moving bodies are remembered this often.
const RECORD_S: f64 = 1.0 / 240.0;
const MEMORY_S: f64 = 0.12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pose(pub Vec3, pub Quat);

#[derive(Clone, Debug)]
pub(crate) struct Prim {
    pub shape: Shape,
    pub pose: Transform,
    /// Linear sRGB reflectance.
    pub albedo: Vec3,
    pub roughness: Option<f32>,
    pub tiles: Option<Tiles>,
}

impl Prim {
    pub fn new(geom: &GeomDef, pose: Transform) -> Self {
        let c = geom.color.to_linear();
        Self {
            shape: geom.shape.looks(),
            pose,
            albedo: Vec3::new(c.red, c.green, c.blue),
            roughness: geom.material.roughness,
            tiles: geom.texture.clone(),
        }
    }

    /// In the frame that `pose` is relative to.
    pub fn bounds(&self) -> Bounds {
        let around = |half: Vec3| Bounds(-half, half);
        let own = match &self.shape {
            Shape::Box(size) => around(*size / 2.0),
            Shape::Sphere(r) => around(Vec3::splat(*r)),
            Shape::Cylinder { radius, length } => around(Vec3::new(*radius, length / 2.0, *radius)),
            Shape::Mesh(mesh) => Bounds(mesh.bounds().0, mesh.bounds().1),
            Shape::Heightfield(field) => Bounds(field.bounds().0, field.bounds().1),
        };
        own.moved(self.pose.rotation, self.pose.translation)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Body {
    pub prims: Vec<Prim>,
}

impl Body {
    fn new(def: &BodyDef) -> Self {
        Self {
            prims: (def.geoms.iter().filter(|g| !g.hidden))
                .map(|g| Prim::new(g, g.pose))
                .collect(),
        }
    }

    /// Around everywhere that the body is while it moves from pose to pose.
    pub fn bounds_during(&self, motion: &[Pose; KEYS]) -> Bounds {
        if self.prims.is_empty() {
            return Bounds(Vec3::ZERO, Vec3::ZERO);
        }
        let own = self.prims.iter().map(Prim::bounds);
        let own = own.fold(Bounds::EMPTY, Bounds::and);
        let at_keys = motion.iter().map(|pose| own.moved(pose.1, pose.0));
        // Between two poses a turning corner follows an arc, which leaves the box around its ends
        // by at most this.
        let reach = own.0.abs().max(own.1.abs()).length();
        let least = motion
            .windows(2)
            .map(|pair| pair[0].1.dot(pair[1].1).abs())
            .fold(1.0, f32::min);
        at_keys
            .fold(Bounds::EMPTY, Bounds::and)
            .padded(reach * (1.0 - least))
    }
}

/// Doesn't change while the world's geoms and lamps stay the same, so the renderer keeps the light
/// it computed for it.
#[derive(Debug)]
pub(crate) struct Scene {
    pub id: u64,
    pub fixed: Vec<Prim>,
    pub bodies: Vec<Body>,
    pub lamps: Vec<(Lamp, Transform)>,
    pub sky: Sky,
}

impl Scene {
    pub fn new(
        fixed: Vec<Prim>,
        trees: &[(Entity, BodyDef)],
        lamps: Vec<(Lamp, Transform)>,
        sky: Sky,
    ) -> Self {
        fn add(def: &BodyDef, bodies: &mut Vec<Body>) {
            bodies.push(Body::new(def));
            for child in &def.children {
                add(child, bodies);
            }
        }
        let mut bodies = Vec::new();
        for (_, def) in trees {
            add(def, &mut bodies);
        }
        Self {
            id: next_id(),
            fixed,
            bodies,
            lamps,
            sky,
        }
    }
}

impl Scene {
    /// Where the light of the room is stored for shapes that don't store their own: the lowest
    /// point of a grid and its points along x, y and z. `None` in simple scenes, which make do with
    /// the light at the center.
    pub fn light_grid(&self) -> Option<(Vec3, [u32; 3])> {
        let is_mesh = |p: &Prim| matches!(p.shape, Shape::Mesh(_));
        if !self.fixed.iter().any(is_mesh) {
            return None;
        }
        let reach = |p: &Prim| p.pose.translation.abs().xz().max_element();
        let side = self
            .fixed
            .iter()
            .map(reach)
            .fold(0.0, f32::max)
            .clamp(1.0, 5.0);
        let n = (2.0 * side / GRID_M.x).ceil() as u32 + 1;
        let start = -(n as f32 - 1.0) * GRID_M.x / 2.0;
        Some((Vec3::new(start, 0.08, start), [n, 4, n]))
    }

    pub fn with_sky(&self, sky: Sky) -> Self {
        Self {
            id: next_id(),
            fixed: self.fixed.clone(),
            bodies: self.bodies.clone(),
            lamps: self.lamps.clone(),
            sky,
        }
    }
}

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The recent past of a world with cameras.
#[derive(Default)]
pub(crate) struct Film {
    pub scene: Option<Arc<Scene>>,
    /// Share of light that dust takes per metre.
    pub haze_per_m: f32,
    /// Garments, if there are any.
    pub cloth: Option<Arc<Vec<crate::cloth::ClothLook>>>,
    history: VecDeque<(f64, Vec<Pose>)>,
}

impl Film {
    pub fn load(&mut self, scene: Option<Scene>) {
        self.scene = scene.map(Arc::new);
        self.history.clear();
    }

    pub fn wants(&self, now: f64) -> bool {
        self.scene.is_some()
            && self
                .history
                .back()
                .is_none_or(|(t, _)| now - t > RECORD_S - 1e-6)
    }

    pub fn record(&mut self, now: f64, poses: impl Iterator<Item = Pose>) {
        // Reuses the oldest entry's memory.
        let mut entry = match self.history.front() {
            Some((t, _)) if now - t > MEMORY_S => self.history.pop_front().expect("has a front").1,
            _ => Vec::new(),
        };
        entry.clear();
        entry.extend(poses);
        self.history.push_back((now, entry));
    }

    /// Every body at [`KEYS`] moments from `from` to `to`, body by body.
    pub fn motion(&self, from: f64, to: f64) -> Vec<[Pose; KEYS]> {
        let bodies = self.history.back().map_or(0, |(_, poses)| poses.len());
        let keys: [_; KEYS] = std::array::from_fn(|k| {
            let t = from + (to - from) * k as f64 / (KEYS - 1) as f64;
            let next = self.history.partition_point(|(at, _)| *at < t);
            let b = next.min(self.history.len().saturating_sub(1));
            let a = next.saturating_sub(1).min(b);
            let (ta, tb) = (self.history[a].0, self.history[b].0);
            let mix = if tb > ta { (t - ta) / (tb - ta) } else { 0.0 };
            (a, b, mix.clamp(0.0, 1.0) as f32)
        });
        (0..bodies)
            .map(|body| {
                keys.map(|(a, b, mix)| {
                    let (p, q) = (&self.history[a].1[body], &self.history[b].1[body]);
                    Pose(p.0.lerp(q.0, mix), p.1.slerp(q.1, mix))
                })
            })
            .collect()
    }
}
