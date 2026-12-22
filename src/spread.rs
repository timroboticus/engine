//! Every robot built slightly differently: its parts and materials, drawn within their tolerances (ADR 0039).

use bevy::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::catalog::{DEFAULT_DENSITY_TOLERANCE, MaterialSpec, PartSpec};
use crate::scene::BodyDef;

/// How far robots differ from their nominal build. The shapes of every robot with a
/// [`Circuit`](crate::circuit::Circuit) take it when the scene compiles; its parts take it through
/// [`Circuit::vary`](crate::circuit::Circuit::vary), which should get the same numbers.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct Spread {
    /// 0 not at all, 1 by the full tolerance of their parts and materials.
    pub amount: f32,
    /// Of the build: the same seed builds the same robot.
    pub seed: u64,
}

/// What one part turned out as: factors on its nominal values, and its zero offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartDraw {
    pub torque_constant: f32,
    pub winding_resistance: f32,
    pub friction: f32,
    pub gear_efficiency: f32,
    pub zero_offset_rad: f32,
    pub internal_resistance: f32,
    pub capacity: f32,
}

impl Default for PartDraw {
    fn default() -> Self {
        Self {
            torque_constant: 1.0,
            winding_resistance: 1.0,
            friction: 1.0,
            gear_efficiency: 1.0,
            zero_offset_rad: 0.0,
            internal_resistance: 1.0,
            capacity: 1.0,
        }
    }
}

const PART_SALT: u64 = 0x5B7E;
const SHAPE_SALT: u64 = 0x5B7E_5A9E;

/// One draw per part, such as those of a [`Netlist`](crate::assembly::Netlist), in their order. Each part takes
/// as many numbers whatever it is, so a part keeps its draw when another one changes kind.
pub fn draw(parts: &[(String, PartSpec)], amount: f32, seed: u64) -> Vec<PartDraw> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ PART_SALT);
    parts
        .iter()
        .map(|(_, spec)| {
            let t = spec.tolerance();
            let mut either = || rng.random_range(-1.0f32..=1.0);
            let mut by = |share: f32| 1.0 + amount * share * either();
            let torque_constant = by(t.torque_constant);
            let winding_resistance = by(t.winding_resistance);
            let friction = by(t.friction);
            let gear_efficiency = by(t.gear_efficiency);
            let internal_resistance = by(t.internal_resistance);
            let zero_offset_rad = amount * t.zero_offset_rad * either();
            let capacity = 1.0 - amount * t.capacity_fade * (either() + 1.0) / 2.0;
            PartDraw {
                torque_constant,
                winding_resistance,
                friction,
                gear_efficiency,
                zero_offset_rad,
                internal_resistance,
                capacity,
            }
        })
        .collect()
}

/// A stream of its own for each shape or body, so that a shape keeps its draw however many others there are.
fn keyed(seed: u64, key: &str) -> ChaCha8Rng {
    // FNV-1a: the same on every computer and Rust version.
    let hash = key.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    ChaCha8Rng::seed_from_u64(seed ^ SHAPE_SALT ^ hash)
}

/// Friction and mass factor of a shape named `key` (its body's name, a slash and its own).
pub fn shape_draw(material: &MaterialSpec, key: &str, amount: f32, seed: u64) -> (f32, f32) {
    let mut rng = keyed(seed, key);
    let (low, high) = material.friction_range();
    let friction = material.friction + amount * (rng.random_range(low..=high) - material.friction);
    let mass = 1.0 + amount * material.density_tolerance() * rng.random_range(-1.0f32..=1.0);
    (friction, mass)
}

/// Draws the friction and mass of every shape of `body` and its children, and the mass and inertia of those
/// that give theirs. Bodies with no shapes of their own take [`DEFAULT_DENSITY_TOLERANCE`].
pub fn vary_body(body: &mut BodyDef, amount: f32, seed: u64) {
    if amount == 0.0 {
        return;
    }
    if let Some(inertial) = &mut body.inertial {
        let tolerance = body
            .geoms
            .iter()
            .find(|g| !g.carried)
            .map_or(DEFAULT_DENSITY_TOLERANCE, |g| {
                g.material.density_tolerance()
            });
        let mut rng = keyed(seed, &body.name);
        let factor = 1.0 + amount * tolerance * rng.random_range(-1.0f32..=1.0);
        inertial.mass_kg *= factor;
        inertial.inertia_kg_m2 *= factor;
    }
    for geom in &mut body.geoms {
        let key = format!("{}/{}", body.name, geom.name);
        let (friction, mass) = shape_draw(&geom.material, &key, amount, seed);
        geom.material.friction = friction;
        geom.mass_kg *= mass;
    }
    for child in &mut body.children {
        vary_body(child, amount, seed);
    }
}
