use std::time::Duration;

use avian3d::prelude::*;
use bevy::{mesh::MeshPlugin, prelude::*, time::TimeUpdateStrategy};

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::circuit::{CircuitPlugin, SimRng};
use crate::motor::MotorPlugin;

pub const TIMESTEP_HZ: f64 = 60.0;

/// XPBD substeps per step. Jointed bodies (wheels) creep and wobble at avian's default of 6.
pub const SUBSTEPS: u32 = 12;

/// Seed for everything random in a simulation run (e.g. arena generation).
#[derive(Resource, Clone, Copy, Debug)]
pub struct SimSeed(pub u64);

/// Physics at a fixed 60 Hz step with [`SUBSTEPS`] substeps, gravity, motors and circuits. Works with or without a window.
pub struct SimPlugin {
    pub seed: u64,
}

impl Plugin for SimPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(SimSeed(self.seed))
            .insert_resource(SimRng(ChaCha8Rng::seed_from_u64(self.seed ^ 0x5EED)))
            .insert_resource(Time::<Fixed>::from_hz(TIMESTEP_HZ))
            .insert_resource(Gravity(Vec3::NEG_Y * 9.81))
            .insert_resource(SubstepCount(SUBSTEPS))
            .add_plugins((
                PhysicsPlugins::default().set(PhysicsInterpolationPlugin::interpolate_all()),
                MotorPlugin,
                CircuitPlugin,
            ));
    }
}

/// An app without window or renderer where every `update()` advances exactly one physics step.
/// After adding your own plugins, call `app.finish(); app.cleanup();` before the first `update()`.
pub fn headless_app(seed: u64) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        AssetPlugin::default(),
        MeshPlugin,
        SimPlugin { seed },
    ))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1.0 / TIMESTEP_HZ,
    )));
    app
}
