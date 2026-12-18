//! Wheels whose spin and tire friction the engine simulates.
//!
//! A wheel's collider is a frictionless sphere that is part of the chassis body, so the physics
//! engine handles support and collisions. The normal load comes from that collider's contacts;
//! this module turns it into rolling, traction and side grip. Light wheels on separate jointed
//! bodies are unstable in avian's solver at real masses; this avoids them.

use avian3d::prelude::*;
use bevy::prelude::*;

#[derive(Clone, Debug)]
pub struct Wheel {
    /// The wheel's collider: a sphere of `radius`, child of the chassis, with zero friction.
    pub collider: Entity,
    /// Center, in the chassis frame.
    pub center: Vec3,
    /// Spin axis in the chassis frame; positive spin is right-handed about it.
    pub axis: Vec3,
    pub radius: f32,
    /// Tire friction coefficient, averaged with the ground's.
    pub friction: f32,
    /// Inertia about the spin axis, including anything geared to it (motor rotor).
    pub spin_inertia: f32,
    pub spin_rad_s: f32,
    pub angle_rad: f32,
    /// Torque applied by whatever drives the wheel this step (reset after each step).
    pub drive_torque_nm: f32,
    /// Normal force from the last step.
    pub load_n: f32,
}

impl Wheel {
    pub fn new(
        collider: Entity,
        center: Vec3,
        axis: Vec3,
        radius: f32,
        friction: f32,
        spin_inertia: f32,
    ) -> Self {
        Self {
            collider,
            center,
            axis: axis.normalize(),
            radius,
            friction,
            spin_inertia,
            spin_rad_s: 0.0,
            angle_rad: 0.0,
            drive_torque_nm: 0.0,
            load_n: 0.0,
        }
    }
}

/// The simulated wheels of a body. Put it on the chassis.
#[derive(Component, Default)]
pub struct Wheels {
    pub wheels: Vec<Wheel>,
    pending: Vec<(Vec3, Vec3)>,
    pending_torque: Vec3,
}

impl Wheels {
    pub fn new(wheels: Vec<Wheel>) -> Self {
        Self {
            wheels,
            ..default()
        }
    }
}

/// Tire impulses that cancel slip at each contact this step, limited by friction × load (a
/// friction circle). Wheels share one body, so they are solved together by a few sequential
/// passes over local copies of the body's velocity, like a contact solver.
#[allow(clippy::type_complexity)]
pub(crate) fn step_wheels(
    time: Res<Time>,
    collisions: Collisions,
    frictions: Query<&Friction>,
    mut bodies: Query<(
        &mut Wheels,
        &Position,
        &Rotation,
        &LinearVelocity,
        &AngularVelocity,
        &ComputedMass,
        &ComputedAngularInertia,
        &ComputedCenterOfMass,
    )>,
) {
    const PASSES: usize = 4;
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    for (mut wheels, position, rotation, velocity, spin, mass, inertia, com) in &mut bodies {
        let wheels = &mut *wheels;
        let inv_mass = mass.inverse();
        let inv_inertia = inertia.rotated(rotation.0).inverse().to_mat3();
        let com_world = position.0 + rotation.0 * com.0;
        let mut v = velocity.0;
        let mut w = spin.0;
        let mut rows = Vec::new();
        for (i, wheel) in wheels.wheels.iter_mut().enumerate() {
            let axis = rotation.0 * wheel.axis;
            let torque = std::mem::take(&mut wheel.drive_torque_nm);
            wheel.spin_rad_s += torque * dt / wheel.spin_inertia;
            w -= inv_inertia * axis * torque * dt;
            wheels.pending_torque -= axis * torque;
            let contact = ground_contact(&collisions, &frictions, wheel.collider, dt);
            wheel.load_n = contact.map_or(0.0, |c| c.load_n);
            if let Some(c) = contact {
                let forward = axis.cross(c.normal).normalize_or_zero();
                let lateral = (axis - c.normal * axis.dot(c.normal)).normalize_or_zero();
                // Traction acts on the body at the axle: its moment about the axle goes into
                // the wheel's spin. Side force acts at the contact patch.
                let axle = position.0 + rotation.0 * wheel.center - com_world;
                let patch = c.point - com_world;
                let inv_eff =
                    |r: Vec3, d: Vec3| inv_mass + r.cross(d).dot(inv_inertia * r.cross(d));
                rows.push(Row {
                    wheel: i,
                    axis,
                    axle,
                    patch,
                    forward,
                    lateral,
                    inv_long: inv_eff(axle, forward)
                        + wheel.radius * wheel.radius / wheel.spin_inertia,
                    inv_lat: inv_eff(patch, lateral),
                    limit: 0.5 * (wheel.friction + c.ground_friction) * c.load_n * dt,
                    impulse: Vec2::ZERO,
                });
            }
        }
        for _ in 0..PASSES {
            for row in &mut rows {
                let wheel = &mut wheels.wheels[row.wheel];
                let rolling = (wheel.spin_rad_s + w.dot(row.axis)) * wheel.radius;
                let slip = (v + w.cross(row.axle)).dot(row.forward) - rolling;
                let side = (v + w.cross(row.patch)).dot(row.lateral);
                let target = row.impulse + Vec2::new(-slip / row.inv_long, -side / row.inv_lat);
                let target = target.clamp_length_max(row.limit);
                let delta = target - row.impulse;
                row.impulse = target;
                let (long, lat) = (row.forward * delta.x, row.lateral * delta.y);
                v += (long + lat) * inv_mass;
                w += inv_inertia * (row.axle.cross(long) + row.patch.cross(lat));
                wheel.spin_rad_s -= delta.x * wheel.radius / wheel.spin_inertia;
            }
        }
        for row in &rows {
            wheels
                .pending
                .push((row.forward * row.impulse.x / dt, com_world + row.axle));
            wheels
                .pending
                .push((row.lateral * row.impulse.y / dt, com_world + row.patch));
        }
        for wheel in &mut wheels.wheels {
            wheel.angle_rad += wheel.spin_rad_s * dt;
        }
    }
}

/// One wheel's contact; positions are relative to the body's center of mass.
struct Row {
    wheel: usize,
    axis: Vec3,
    axle: Vec3,
    patch: Vec3,
    forward: Vec3,
    lateral: Vec3,
    inv_long: f32,
    inv_lat: f32,
    limit: f32,
    /// Accumulated (longitudinal, lateral) impulse.
    impulse: Vec2,
}

#[derive(Clone, Copy)]
struct Contact {
    point: Vec3,
    /// Pointing from the ground to the wheel.
    normal: Vec3,
    load_n: f32,
    ground_friction: f32,
}

fn ground_contact(
    collisions: &Collisions,
    frictions: &Query<&Friction>,
    collider: Entity,
    dt: f32,
) -> Option<Contact> {
    let mut best: Option<Contact> = None;
    for pair in collisions.collisions_with(collider) {
        let flip = if pair.collider1 == collider {
            -1.0
        } else {
            1.0
        };
        let other = if pair.collider1 == collider {
            pair.collider2
        } else {
            pair.collider1
        };
        for manifold in &pair.manifolds {
            // avian adds each substep's impulse twice (solve and relax passes) to this total.
            let load_n = manifold.total_normal_impulse() / (2.0 * dt);
            let Some(point) = manifold.points.first() else {
                continue;
            };
            if load_n <= 0.0 || best.is_some_and(|b| b.load_n >= load_n) {
                continue;
            }
            best = Some(Contact {
                point: point.point,
                normal: manifold.normal * flip,
                load_n,
                ground_friction: frictions.get(other).map_or(0.5, |f| f.dynamic_coefficient),
            });
        }
    }
    best
}

pub(crate) fn apply_wheel_forces(
    mut bodies: Query<(Entity, &mut Wheels)>,
    mut forces: Query<Forces>,
) {
    for (entity, mut wheels) in &mut bodies {
        let Ok(mut f) = forces.get_mut(entity) else {
            continue;
        };
        for (force, point) in wheels.pending.drain(..) {
            f.apply_force_at_point(force, point);
        }
        let torque = std::mem::take(&mut wheels.pending_torque);
        f.apply_torque(torque);
    }
}
