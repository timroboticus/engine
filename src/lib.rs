//! Generic simulation primitives: MuJoCo rigid-body physics driven from Bevy, generated arenas,
//! a parts catalog schema, wiring validation, power/sensor/motor models, a controller host and
//! visuals. Nothing in here knows about specific robots or specific parts.

pub mod arena;
pub mod assembly;
pub mod camera;
pub mod catalog;
pub mod circuit;
pub mod cloth;
pub mod computer;
pub mod dirt;
pub mod footprint;
pub mod health;
pub mod imperfect;
pub mod light;
pub mod mesh;
mod mj;
pub mod panels;
pub mod scene;
pub mod sim;
pub mod spread;
pub mod terrain;
pub mod visual;
pub mod weather;

pub use bevy;
pub use mujoco_rs;

pub mod prelude {
    pub use crate::arena::{Arena, ArenaConfig, ArenaLayout, ArenaPlugin, Block, Floor, Stairs};
    pub use crate::assembly::{
        Assembly, Issue, IssueSeverity, Netlist, PartInstance, Report, Supply,
    };
    pub use crate::camera::{
        CameraPlugin, CameraSpec, CameraState, DepthFormat, DepthPicture, DepthSpec, Picture,
        PictureFormat,
    };
    pub use crate::catalog::{
        HeatSpec, Level, Limits, MaterialSpec, MaterialTolerance, Model, PartCatalog, PartSpec,
        PartTolerance, Pin, Strength, Tolerance,
    };
    pub use crate::circuit::{
        AmbientTemperature, Circuit, CircuitState, Clutch, Controller, DcMotorParams, ImuReading,
        JointControl, JointReading, McuIo, MotorState, Program, ProgramIo, Radio, Tag, TagFormat,
        TagPicture, TagSeen, encoder_counts_per_rad,
    };
    pub use crate::cloth::{ClothShape, Fabric, Garment, GarmentKind, Grasp, GraspKind, Lay};
    pub use crate::computer::{COMMAND_CHANNELS, ComputerState, PolicyCommand, Vision, Workload};
    pub use crate::dirt::{Carpet, Dirt, DirtKind, DirtPlugin, Nozzle, Plough, Speck, Wiper};
    pub use crate::health::{Cause, Damage, DamageEffects, Health, Wear, health_names};
    pub use crate::imperfect::{ImperfectRng, Imperfections};
    pub use crate::light::{Flicker, Lamp, Lighting, LightingConfig, LightingKind, Sky, Window};
    pub use crate::mesh::{MeshAsset, Surface, Texture, Triangle, Vertex};
    pub use crate::panels::{Mark, Panel, Panels};
    pub use crate::scene::{
        BodyDef, BodyTree, CARPET_ROLLING_M, Catch, Catches, GeomDef, Inertial, JointDef, Pad,
        Shape, SimBody, StaticGeom, TreeBodies, ball_caster, omni_wheel,
    };
    pub use crate::sim::{
        PHYSICS_HZ, Physics, PhysicsStep, SimPlugin, SimSeed, SpareBodies, TIMESTEP_HZ,
        export_mjcf, headless_app, reseed, start_penetrations,
    };
    pub use crate::spread::{PartDraw, Spread};
    pub use crate::terrain::{Ground, Heightfield, Terrain, TerrainConfig};
    pub use crate::visual::{CameraTarget, ChaseCamera, HealthView, ShapeVisual, ViewerPlugin};
    pub use crate::weather::{Air, Weather};
}
