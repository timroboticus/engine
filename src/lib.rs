//! Generic simulation primitives: physics setup, generated arenas, joint motors and visuals.
//! Nothing in here knows about specific robots.

pub mod arena;
pub mod motor;
pub mod sim;
pub mod visual;

pub use avian3d;
pub use bevy;

pub mod prelude {
    pub use crate::arena::{Arena, ArenaConfig, ArenaLayout, ArenaPlugin, Block};
    pub use crate::motor::WheelMotor;
    pub use crate::sim::{SUBSTEPS, SimPlugin, SimSeed, TIMESTEP_HZ, headless_app};
    pub use crate::visual::{CameraTarget, ShapeVisual, ViewerPlugin, VisualShape};
}
