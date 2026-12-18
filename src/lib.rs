//! Generic simulation primitives: physics, generated arenas, a parts catalog schema, wiring
//! validation, power/sensor/motor models, a controller host and visuals.
//! Nothing in here knows about specific robots or specific parts.

pub mod arena;
pub mod assembly;
pub mod catalog;
pub mod circuit;
pub mod motor;
pub mod sim;
pub mod visual;
pub mod wheel;

pub use avian3d;
pub use bevy;

pub mod prelude {
    pub use crate::arena::{Arena, ArenaConfig, ArenaLayout, ArenaPlugin, Block};
    pub use crate::assembly::{Assembly, Issue, IssueSeverity, Netlist, PartInstance, Report};
    pub use crate::catalog::{Material, PartCatalog, PartSpec};
    pub use crate::circuit::{
        Circuit, CircuitState, Controller, DcMotorParams, ImuReading, McuIo, MotorState, Radio,
    };
    pub use crate::motor::WheelMotor;
    pub use crate::sim::{SUBSTEPS, SimPlugin, SimSeed, TIMESTEP_HZ, headless_app};
    pub use crate::visual::{
        CameraTarget, ChaseCamera, ShapeVisual, ViewerPlugin, VisualShape, WheelVisual,
    };
    pub use crate::wheel::{Wheel, Wheels};
}
