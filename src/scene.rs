//! What is simulated: trees of rigid bodies connected by joints, made of geoms with real mass
//! and materials, plus static geoms. Bevy frame (Y-up, forward −Z), SI units.

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bevy::prelude::*;

use crate::catalog::{MaterialSpec, Model, PartSpec};
use crate::mesh::{MeshAsset, Texture};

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
}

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
