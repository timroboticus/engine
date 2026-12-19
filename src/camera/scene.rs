//! What the renderer gets to see: the geoms and lamps of one world, and how they moved while a
//! picture was being taken.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bevy::prelude::*;

use crate::light::{Lamp, Sky};
use crate::scene::{BodyDef, GeomDef, Shape};

/// Poses per body and picture, evenly spaced from the first to the last moment of it.
pub(crate) const KEYS: usize = 8;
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
}

impl Prim {
    pub fn new(geom: &GeomDef, pose: Transform) -> Self {
        let c = geom.color.to_linear();
        Self {
            shape: geom.shape,
            pose,
            albedo: Vec3::new(c.red, c.green, c.blue),
            roughness: geom.material.roughness,
        }
    }

    fn radius(&self) -> f32 {
        match self.shape {
            Shape::Box(size) => size.length() / 2.0,
            Shape::Sphere(r) => r,
            Shape::Cylinder { radius, length } => radius.hypot(length / 2.0),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Body {
    pub prims: Vec<Prim>,
    /// Bounding sphere in the body's frame.
    pub center: Vec3,
    pub radius: f32,
}

impl Body {
    fn new(def: &BodyDef) -> Self {
        let prims: Vec<Prim> = def.geoms.iter().map(|g| Prim::new(g, g.pose)).collect();
        let points = || prims.iter().map(|p| p.pose.translation);
        let low = points().reduce(Vec3::min).unwrap_or_default();
        let high = points().reduce(Vec3::max).unwrap_or_default();
        let center = (low + high) / 2.0;
        let radius = prims
            .iter()
            .map(|p| p.pose.translation.distance(center) + p.radius())
            .fold(0.0, f32::max);
        Self {
            prims,
            center,
            radius,
        }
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
