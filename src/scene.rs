//! What is simulated: trees of rigid bodies connected by joints, made of geoms with real mass
//! and materials, plus static geoms. Bevy frame (Y-up, forward −Z), SI units.

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bevy::prelude::*;

use crate::catalog::{MaterialSpec, Model, PartSpec};
use crate::mesh::{MeshAsset, Texture};
use crate::terrain::Heightfield;

/// A mesh equals only itself.
#[derive(Clone, Debug)]
pub enum Shape {
    /// Full extents.
    Box(Vec3),
    Sphere(f32),
    /// Along the local Y axis.
    Cylinder {
        radius: f32,
        length: f32,
    },
    /// Cameras and people see its triangles, everything else its convex pieces.
    Mesh(Arc<MeshAsset>),
    /// Fixed ground only, in a [`StaticGeom`]: the base below its lowest point is solid.
    Heightfield(Arc<Heightfield>),
}

impl PartialEq for Shape {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Box(a), Self::Box(b)) => a == b,
            (Self::Sphere(a), Self::Sphere(b)) => a == b,
            (
                Self::Cylinder { radius, length },
                Self::Cylinder {
                    radius: r,
                    length: l,
                },
            ) => (radius, length) == (r, l),
            (Self::Mesh(a), Self::Mesh(b)) => a.id == b.id,
            (Self::Heightfield(a), Self::Heightfield(b)) => a.id == b.id,
            _ => false,
        }
    }
}

impl Shape {
    pub fn volume(&self) -> f32 {
        match self {
            Shape::Box(size) => size.x * size.y * size.z,
            Shape::Sphere(r) => 4.0 / 3.0 * PI * r * r * r,
            Shape::Cylinder { radius, length } => PI * radius * radius * length,
            Shape::Mesh(mesh) => mesh.volume(),
            Shape::Heightfield(_) => 0.0,
        }
    }

    /// What cameras and people see: a heightfield becomes its triangles.
    pub(crate) fn looks(&self) -> Shape {
        match self {
            Shape::Heightfield(field) => Shape::Mesh(field.looks()),
            shape => shape.clone(),
        }
    }
}

/// A texture that repeats over a surface. Its color is multiplied with the geom's.
#[derive(Clone, Debug)]
pub struct Tiles {
    pub texture: Arc<Texture>,
    /// Real size of one repetition.
    pub side_m: f32,
}

#[derive(Clone, Debug)]
pub struct GeomDef {
    pub name: String,
    pub shape: Shape,
    /// Relative to its body.
    pub pose: Transform,
    pub mass_kg: f32,
    pub material: MaterialSpec,
    pub color: Color,
    /// Covers boxes; meshes bring their own.
    pub texture: Option<Tiles>,
    /// False for geoms that only add mass and looks (e.g. a part fully inside another).
    pub collides: bool,
    /// For fingers: what it touches also resists twisting, and hardly creeps out of a grasp.
    pub grips: bool,
    /// For fingers whose friction was measured against what they hold. See [`Pad`].
    pub pad: Option<Pad>,
    /// It also touches the shapes of the parent body that are marked so, which bodies next to each other never do
    /// otherwise: a finger that closes on a fixed one, which then stops it instead of the joint's limit.
    pub touches_parent: bool,
    /// Not drawn, because other geoms show what it looks like.
    pub hidden: bool,
    /// How much it resists things rolling on it, as a length: a ball of radius r rolls on it as with a
    /// rolling resistance coefficient of `rolling_m / r`. 0 (the default) for hard floors. Carpet sets
    /// [`CARPET_ROLLING_M`] on its geoms.
    pub rolling_m: f32,
    /// A part that the body carries, such as a bearing or a motor: it weighs and collides, but it is not the
    /// structure whose sections [`crate::health`] judges, unless the body has nothing else.
    pub carried: bool,
}

/// Rolling resistance of a pile carpet, as a length (est.): a baseball (r 3.7 cm) rolls on it with a
/// coefficient of 0.027 and stops after 2.6 m from 1 m/s; billiard cloth, thin and tight, has 0.005–0.015
/// for its balls.
pub const CARPET_ROLLING_M: f32 = 0.001;

impl GeomDef {
    /// A colliding geom with the given mass.
    pub fn new(
        name: impl Into<String>,
        shape: Shape,
        mass_kg: f32,
        material: MaterialSpec,
    ) -> Self {
        Self {
            name: name.into(),
            shape,
            pose: Transform::IDENTITY,
            mass_kg,
            material,
            color: Color::srgb(0.6, 0.6, 0.6),
            texture: None,
            collides: true,
            grips: false,
            pad: None,
            touches_parent: false,
            hidden: false,
            rolling_m: 0.0,
            carried: false,
        }
    }

    /// A colliding geom whose mass comes from the material's density.
    pub fn solid(name: impl Into<String>, shape: Shape, material: MaterialSpec) -> Self {
        let mass = shape.volume() * material.density_kg_m3;
        Self::new(name, shape, mass, material)
    }

    pub fn at(mut self, pose: Transform) -> Self {
        self.pose = pose;
        self
    }

    pub fn textured(mut self, texture: Arc<Texture>, side_m: f32) -> Self {
        self.texture = Some(Tiles { texture, side_m });
        self
    }

    pub fn colored(mut self, color: Color) -> Self {
        self.color = color;
        self
    }
}

/// A finger pad, which grips as `grips` does, and also:
/// - its material's friction counts alone, instead of the higher of the two surfaces, so give it the
///   friction of the pad against what it will hold;
/// - it resists twisting as a flat patch of this radius does, with even pressure: 2/3 of friction times
///   radius times the push;
/// - friction in its world holds without creeping (MuJoCo's no-slip solver), which makes it slower.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pad {
    pub patch_radius_m: f32,
}

/// How a body moves relative to its parent (the world for a root).
#[derive(Clone, Debug, PartialEq)]
pub enum JointDef {
    /// Welded to the parent.
    Fixed,
    /// Six degrees of freedom; for roots.
    Free,
    /// Rotation about `axis` (body frame) through the body origin.
    Hinge {
        axis: Vec3,
        /// Extra inertia about the axis, e.g. a geared motor's rotor (J·N²).
        armature: f32,
        damping: f32,
        /// Dry friction torque.
        frictionloss: f32,
        /// Lowest and highest angle, where 0 is the pose in which the body is defined. Turns freely
        /// if `None`.
        limits_rad: Option<(f32, f32)>,
        /// Angle at spawn, counted from the pose in which the body is defined.
        start_rad: f32,
    },
    /// Free rotation about the body origin.
    Ball { damping: f32 },
    /// Movement along `axis` (body frame), such as a drawer on its runners.
    Slide {
        axis: Vec3,
        damping: f32,
        /// Dry friction force.
        frictionloss: f32,
        /// Pulls it back to 0, such as a drawer that closes by itself.
        spring_n_per_m: f32,
        /// Nearest and farthest place, where 0 is the pose in which the body is defined. Free if `None`.
        limits_m: Option<(f32, f32)>,
        /// Place at spawn.
        start_m: f32,
    },
}

impl JointDef {
    /// A hinge that turns freely and without friction.
    pub fn hinge(axis: Vec3) -> Self {
        Self::Hinge {
            axis,
            armature: 0.0,
            damping: 0.0,
            frictionloss: 0.0,
            limits_rad: None,
            start_rad: 0.0,
        }
    }
}

/// Scenes compile in this order. Entity ids won't do: they are recycled, so a reused world would
/// order the same scene differently than a fresh one, and contact forces would add up differently.
#[derive(Component, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SpawnOrder(u64);

impl Default for SpawnOrder {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// Mass properties of a body, such as from its CAD model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inertial {
    pub mass_kg: f32,
    /// Center of mass in the body's frame.
    pub center: Vec3,
    /// Symmetric, about the center of mass, along the axes of the body's frame.
    pub inertia_kg_m2: Mat3,
}

#[derive(Clone, Debug)]
pub struct BodyDef {
    /// Unique within its tree.
    pub name: String,
    /// Relative to the parent body; for a root, the world pose at spawn.
    pub pose: Transform,
    pub joint: JointDef,
    /// Replaces the mass of the geoms, which then only give the body its shape.
    pub inertial: Option<Inertial>,
    pub geoms: Vec<GeomDef>,
    pub children: Vec<BodyDef>,
}

impl BodyDef {
    pub fn new(name: impl Into<String>, joint: JointDef) -> Self {
        Self {
            name: name.into(),
            pose: Transform::IDENTITY,
            joint,
            inertial: None,
            geoms: Vec::new(),
            children: Vec::new(),
        }
    }

    pub fn at(mut self, pose: Transform) -> Self {
        self.pose = pose;
        self
    }

    pub fn find(&self, name: &str) -> Option<&BodyDef> {
        if self.name == name {
            return Some(self);
        }
        self.children.iter().find_map(|c| c.find(name))
    }

    pub fn total_mass(&self) -> f32 {
        let geoms = || self.geoms.iter().map(|g| g.mass_kg).sum::<f32>();
        self.inertial.map_or_else(geoms, |i| i.mass_kg)
            + self.children.iter().map(BodyDef::total_mass).sum::<f32>()
    }
}

/// Spawn this to simulate a tree of bodies. The entity becomes the root body: its `Transform`
/// follows the simulation, and it gets [`TreeBodies`] once compiled.
#[derive(Component, Clone, Debug)]
#[require(SpawnOrder, Transform, Visibility)]
pub struct BodyTree(pub BodyDef);

/// Catches, magnets and seals that hold a tree's doors and drawers shut: next to the tree's
/// [`BodyTree`].
#[derive(Component, Clone, Debug, Default)]
pub struct Catches(pub Vec<Catch>);

/// A force that holds the body named `body` at 0 on its hinge or slide, as a magnet holds a door
/// shut: `holds` (N on a slide, N·m on a hinge) at 0, less as it opens, nothing once it is
/// `within` (m or rad) open. The sign of `within` is the way the joint opens. Pulling harder than
/// `holds` opens it, and it then comes free at once, as a real catch does.
#[derive(Clone, Debug, PartialEq)]
pub struct Catch {
    pub body: String,
    pub holds: f32,
    pub within: f32,
}

impl Catch {
    /// The force (or torque) on the joint at `at`.
    pub fn force(&self, at: f32) -> f32 {
        let open = at / self.within;
        if (0.0..1.0).contains(&open) {
            -self.holds * (1.0 - open) * self.within.signum()
        } else if open < 0.0 {
            -self.holds * self.within.signum()
        } else {
            0.0
        }
    }
}

/// Entities of a tree's bodies by name, the root included. Every body entity carries a
/// `Transform` that follows the simulation and child entities that show its geoms.
#[derive(Component, Clone, Debug, Default)]
pub struct TreeBodies(pub HashMap<String, Entity>);

/// A body of a [`BodyTree`].
#[derive(Component, Clone, Debug)]
#[require(Transform, Visibility)]
pub struct SimBody {
    pub tree: Entity,
    pub name: String,
}

/// A geom fixed in the world (floors, walls, obstacles). Its pose is the entity's `Transform`
/// at spawn.
#[derive(Component, Clone, Debug)]
#[require(SpawnOrder, Transform, Visibility)]
pub struct StaticGeom(pub GeomDef);

pub(crate) fn matte(id: &str, friction: f32) -> MaterialSpec {
    MaterialSpec {
        id: id.into(),
        density_kg_m3: 1000.0,
        friction,
        restitution: 0.0,
        roughness: None,
        source: String::new(),
        ..default()
    }
}

/// A ball caster from a [`Model::BallCaster`] part, hanging below a mounting surface: a housing
/// welded to the parent (raised by `spacer_m` of standoffs) and a ball free to roll in it.
/// Put the returned body at the mounting point; its local −Y points to the ground.
pub fn ball_caster(
    name: &str,
    spec: &PartSpec,
    materials: &BTreeMap<String, MaterialSpec>,
    spacer_m: f32,
) -> Option<BodyDef> {
    let Model::BallCaster {
        ball_diameter_m,
        height_m,
        ball_material,
    } = &spec.model
    else {
        return None;
    };
    let ball_material = materials.get(ball_material)?.clone();
    let housing_material = materials.get(&spec.material)?.clone();
    let r = ball_diameter_m / 2.0;
    let ball = Shape::Sphere(r);
    let ball_mass = ball.volume() * ball_material.density_kg_m3;
    let housing_mass = (spec.mass_kg - ball_mass).max(0.0);
    // The housing reaches from the mounting surface down to the ball's equator.
    let drop = spacer_m + height_m - r;
    let housing_height = height_m - r;
    let width = ball_diameter_m + 0.006;

    let mut body = BodyDef::new(name, JointDef::Fixed);
    if spacer_m > 0.0 {
        body.geoms.push(
            GeomDef::new(
                format!("{name} spacer"),
                Shape::Cylinder {
                    radius: 0.0025,
                    length: spacer_m,
                },
                0.0,
                housing_material.clone(),
            )
            .at(Transform::from_xyz(0.0, -spacer_m / 2.0, 0.0))
            .colored(Color::srgb(0.85, 0.85, 0.8)),
        );
    }
    body.geoms.push(
        GeomDef::new(
            format!("{name} housing"),
            Shape::Box(Vec3::new(width, housing_height, width)),
            housing_mass,
            housing_material,
        )
        .at(Transform::from_xyz(
            0.0,
            -spacer_m - housing_height / 2.0,
            0.0,
        ))
        .colored(Color::srgb(0.1, 0.1, 0.1)),
    );
    let mut ball_body = BodyDef::new(format!("{name} ball"), JointDef::Ball { damping: 0.0 })
        .at(Transform::from_xyz(0.0, -drop, 0.0));
    ball_body.geoms.push(
        GeomDef::new(format!("{name} ball"), ball, ball_mass, ball_material)
            .colored(Color::srgb(0.75, 0.75, 0.8)),
    );
    body.children.push(ball_body);
    Some(body)
}

/// Spheres that make up one roller. Between them, a wheel of 10 cm is up to 0.2 mm lower.
const SPHERES: i32 = 3;

/// Geoms and rollers of a [`Model::OmniWheel`] part, for the body of a wheel that turns about its local Y axis.
pub fn omni_wheel(
    name: &str,
    spec: &PartSpec,
    materials: &BTreeMap<String, MaterialSpec>,
) -> Option<(Vec<GeomDef>, Vec<BodyDef>)> {
    let Model::OmniWheel {
        diameter_m,
        plates,
        plate_spacing_m,
        rollers_per_plate,
        roller_length_m,
        roller_diameter_m,
        roller_mass_kg,
        roller_material,
    } = &spec.model
    else {
        return None;
    };
    let hub = materials.get(&spec.material)?.clone();
    let rubber = materials.get(roller_material)?.clone();
    let (outer, thick) = (diameter_m / 2.0, roller_diameter_m / 2.0);
    let axle = outer - thick;
    let count = plates * rollers_per_plate;
    let rollers = (0..count).map(|i| {
        let (plate, place) = (i / rollers_per_plate, i % rollers_per_plate);
        let step = 2.0 * PI / *rollers_per_plate as f32;
        let turn = step * (place as f32 + plate as f32 / *plates as f32);
        let side = (plate as f32 - (plates - 1) as f32 / 2.0) * plate_spacing_m;
        let pose = Transform::from_rotation(Quat::from_rotation_y(turn));
        let pose = pose * Transform::from_xyz(axle, side, 0.0);
        let mut roller =
            BodyDef::new(format!("{name} roller {i}"), JointDef::hinge(Vec3::Z)).at(pose);
        roller.geoms.extend((0..SPHERES).map(|ball| {
            // Each touches the wheel's outline from inside. The last ones end where the roller does.
            let share = ball as f32 / (SPHERES - 1) as f32 * 2.0 - 1.0;
            let end = roller_length_m / 2.0;
            let last = end - (outer - (axle * axle + end * end).sqrt());
            let along = share * last;
            let radius = outer - (axle * axle + along * along).sqrt();
            let mass = roller_mass_kg / SPHERES as f32;
            let ball = format!("{name} roller {i} {ball}");
            GeomDef::new(ball, Shape::Sphere(radius), mass, rubber.clone())
                .at(Transform::from_xyz(0.0, 0.0, along))
                .colored(Color::srgb(0.45, 0.46, 0.48))
        }));
        roller
    });
    let shape = Shape::Cylinder {
        radius: axle,
        length: *plates as f32 * plate_spacing_m,
    };
    let mass = (spec.mass_kg - count as f32 * roller_mass_kg).max(0.0);
    let hub = GeomDef::new(format!("{name} hub"), shape, mass, hub);
    Some((
        vec![hub.colored(Color::srgb(0.1, 0.1, 0.1))],
        rollers.collect(),
    ))
}
