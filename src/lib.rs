//! Generic simulation primitives: MuJoCo rigid-body physics driven from Bevy, generated arenas,
//! a parts catalog schema, wiring validation, power/sensor/motor models, a controller host and
//! visuals. Nothing in here knows about specific robots or specific parts.

pub mod arena;
pub mod assembly;
pub mod catalog;
pub mod circuit;
pub mod computer;
mod mj;
pub mod scene;
pub mod sim;
pub mod visual;

pub use bevy;
pub use mujoco_rs;

pub mod prelude {
    pub use crate::arena::{Arena, ArenaConfig, ArenaLayout, ArenaPlugin, Block};
    pub use crate::assembly::{Assembly, Issue, IssueSeverity, Netlist, PartInstance, Report};
    pub use crate::catalog::{MaterialSpec, PartCatalog, PartSpec};
    pub use crate::circuit::{
        AmbientTemperature, Circuit, CircuitState, Controller, DcMotorParams, ImuReading, McuIo,
        MotorState, Radio,
    };
    pub use crate::computer::{ComputerState, PolicyCommand, Workload};
    pub use crate::scene::{
        BodyDef, BodyTree, GeomDef, JointDef, Shape, SimBody, StaticGeom, TreeBodies, ball_caster,
    };
    pub use crate::sim::{PHYSICS_HZ, Physics, SimPlugin, SimSeed, TIMESTEP_HZ, headless_app};
    pub use crate::visual::{CameraTarget, ChaseCamera, ShapeVisual, ViewerPlugin, VisualShape};
}
