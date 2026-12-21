//! A hand on three slides with two jaws picks garments up, carries them and lets them go.

use std::f32::consts::FRAC_PI_2;

use bevy::prelude::*;

use super::*;
use crate::catalog::MaterialSpec;
use crate::scene::{BodyDef, BodyTree, GeomDef, JointDef, Pad, Shape, StaticGeom};
use crate::sim::{Physics, headless_app};

fn material(friction: f32) -> MaterialSpec {
    MaterialSpec {
        id: format!("friction {friction}"),
        density_kg_m3: 1000.0,
        friction,
        ..default()
    }
}

fn block(app: &mut App, size: Vec3, at: Vec3) {
    let geom = GeomDef::new("block", Shape::Box(size), 0.0, material(0.4));
    app.world_mut()
        .spawn((StaticGeom(geom), Transform::from_translation(at)));
}

/// An open box of 0.42 × 0.55 × 0.35 m, as a laundry basket.
const BASKET: Vec3 = Vec3::new(0.6, 0.0, 0.0);
/// A laundry basket of 60 × 35 × 45 cm, as half sizes.
const BASKET_HALF: Vec3 = Vec3::new(0.3, 0.175, 0.225);

fn room(app: &mut App) {
    block(app, Vec3::new(4.0, 0.1, 4.0), Vec3::new(0.0, -0.05, 0.0));
    let (w, h, d) = (BASKET_HALF * 2.0).into();
    for side in [-1.0, 1.0] {
        block(
            app,
            Vec3::new(0.01, h, d),
            BASKET + Vec3::new(side * w / 2.0, h / 2.0, 0.0),
        );
        block(
            app,
            Vec3::new(w, h, 0.01),
            BASKET + Vec3::new(0.0, h / 2.0, side * d / 2.0),
        );
    }
}

const SLIDE_DAMPING: f32 = 2000.0;
const SQUEEZE_N: f32 = 10.0;
const JAW_OPEN_M: f32 = 0.05;

fn slide(axis: Vec3, damping: f32, limits: Option<(f32, f32)>) -> JointDef {
    JointDef::Slide {
        axis,
        damping,
        frictionloss: 0.0,
        spring_n_per_m: 0.0,
        limits_m: limits,
        start_m: 0.0,
    }
}

fn weight(name: &str, kg: f32) -> GeomDef {
    let mut g = GeomDef::new(name, Shape::Sphere(0.01), kg, material(0.5));
    g.collides = false;
    g
}

/// A frame at `at` with slides along x, y and z, and a hand with two jaws of rubber pads that slide along x.
/// Only the jaws touch anything.
fn hand(at: Vec3) -> BodyDef {
    let mut frame = BodyDef::new("frame", JointDef::Fixed).at(Transform::from_translation(at));
    let mut x = BodyDef::new("x", slide(Vec3::X, SLIDE_DAMPING, None));
    x.geoms.push(weight("x", 0.5));
    let mut y = BodyDef::new("y", slide(Vec3::Y, SLIDE_DAMPING, None));
    y.geoms.push(weight("y", 0.5));
    let mut z = BodyDef::new("hand", slide(Vec3::Z, SLIDE_DAMPING, None));
    z.geoms.push(weight("palm", 0.2));
    for (name, side) in [("left", -1.0), ("right", 1.0)] {
        // Stops where the pads meet, with their rubber pressed in by 1 mm each.
        let reach = JAW_OPEN_M - 0.005 + 0.001;
        let limits = if side < 0.0 {
            (-0.07, reach)
        } else {
            (-reach, 0.07)
        };
        let mut jaw = BodyDef::new(name, slide(Vec3::X, 20.0, Some(limits)))
            .at(Transform::from_xyz(side * JAW_OPEN_M, 0.05, 0.0));
        let mut pad = GeomDef::new(
            name,
            Shape::Box(Vec3::new(0.01, 0.1, 0.03)),
            0.04,
            material(0.5),
        );
        pad.pad = Some(Pad {
            patch_radius_m: 0.01,
        });
        jaw.geoms.push(pad);
        z.children.push(jaw);
    }
    y.children.push(z);
    x.children.push(y);
    frame.children.push(x);
    frame
}

struct Rig {
    tree: Entity,
    target: Vec3,
    closed: bool,
    velocity: Vec3,
}

fn body_id(physics: &Physics, tree: Entity, name: &str) -> usize {
    let model = physics.model().unwrap();
    model
        .name_to_id(
            MjtObjBase::mjOBJ_BODY,
            &format!("{}/{name}", tree.to_bits()),
        )
        .unwrap()
}

/// Moves the hand towards its target at up to 0.3 m/s, speeding up and slowing down at up to 2 m/s², and
/// pushes the jaws: a velocity servo through the damping.
fn drive(app: &mut App, rig: &mut Rig) {
    let mut physics = app.world_mut().resource_mut::<Physics>();
    let ids = ["x", "y", "hand", "left", "right"].map(|n| body_id(&physics, rig.tree, n));
    let place = [
        physics.slide(rig.tree, "x").unwrap().0,
        physics.slide(rig.tree, "y").unwrap().0,
        physics.slide(rig.tree, "hand").unwrap().0,
    ];
    let data = physics.data_mut().unwrap();
    let held: f32 = (2..5)
        .map(|k| data.model().body_mass()[ids[k]] as f32)
        .sum::<f32>()
        + data.model().body_mass()[ids[1]] as f32;
    let error = rig.target - Vec3::from_array(place);
    let wanted = (error * 5.0).clamp_length_max(0.3);
    rig.velocity += (wanted - rig.velocity).clamp_length_max(2.0 / 60.0);
    let mut xfrc = [[0.0; 6]; 5];
    for (axis, k) in [(0usize, 0usize), (1, 1), (2, 2)] {
        let mut force = Vec3::ZERO;
        force[axis] = SLIDE_DAMPING * rig.velocity[axis];
        if axis == 1 {
            force.y += held * 9.81;
        }
        xfrc[k][..3].copy_from_slice(&crate::mj::vec_to_mj(force));
    }
    let squeeze = if rig.closed { SQUEEZE_N } else { -SQUEEZE_N };
    xfrc[3][0] = f64::from(squeeze);
    xfrc[4][0] = -f64::from(squeeze);
    for (k, id) in ids.iter().enumerate() {
        data.xfrc_applied_mut()[*id] = xfrc[k];
    }
}

fn shape(app: &mut App, garment: Entity) -> ClothShape {
    app.world().get::<ClothShape>(garment).unwrap().clone()
}

fn run(app: &mut App, rig: &mut Rig, seconds: f32) {
    for _ in 0..(seconds * 60.0) as usize {
        drive(app, rig);
        app.update();
    }
}

/// Goes through the hand's moves: where its jaw tips go, whether the jaws are closed, and for how long. Returns
/// the lowest point of the garment before it is let go (the last move) and where its middle ends up.
fn moves(app: &mut App, garment: Entity, start: Vec3, path: &[(Vec3, bool, f32)]) -> (f32, Vec3) {
    let tree = app.world_mut().spawn(BodyTree(hand(start))).id();
    app.update();
    let mut low = 0.0;
    let mut rig = Rig {
        tree,
        target: Vec3::ZERO,
        closed: false,
        velocity: Vec3::ZERO,
    };
    for (k, &(to, closed, seconds)) in path.iter().enumerate() {
        if k + 1 == path.len() {
            low = shape(app, garment).bounds().0.y;
        }
        rig.target = to - start;
        rig.closed = closed;
        run(app, &mut rig, seconds);
    }
    (low, shape(app, garment).center_of_mass())
}

fn laid(kind: GarmentKind, lay: Lay, pose: Transform, blocks: &[(Vec3, Vec3)]) -> (App, Entity) {
    let mut app = headless_app(0);
    room(&mut app);
    for &(size, at) in blocks {
        block(&mut app, size, at);
    }
    let garment = app
        .world_mut()
        .spawn((Garment::new(kind).laid(lay).seeded(1), pose))
        .id();
    app.finish();
    app.cleanup();
    app.update();
    (app, garment)
}

const ABOVE_BASKET: Vec3 = Vec3::new(BASKET.x, 1.1, BASKET.z);

fn in_basket(at: Vec3) -> bool {
    let local = at - BASKET;
    local.x.abs() < BASKET_HALF.x && local.z.abs() < BASKET_HALF.z && local.y < BASKET_HALF.y * 2.0
}

#[test]
fn a_towel_is_taken_off_a_rail_carried_and_dropped_into_the_basket() {
    let rail = Vec3::new(-0.5, 1.0, 0.0);
    let (mut app, towel) = laid(
        GarmentKind::HandTowel,
        Lay::Hung,
        Transform::from_translation(rail + Vec3::Y * 0.01)
            .with_rotation(Quat::from_rotation_y(FRAC_PI_2)),
        &[(Vec3::new(0.02, 0.02, 0.6), rail)],
    );
    let grip = rail + Vec3::new(0.0, -0.4, -0.15);
    let path = [
        (grip - Vec3::Z * 0.3, false, 1.5),
        (grip, false, 1.5),
        (grip, true, 1.0),
        (grip - Vec3::Z * 0.7, true, 3.0),
        (grip + Vec3::new(0.0, 0.4, -0.7), true, 2.0),
        (ABOVE_BASKET, true, 4.0),
        (ABOVE_BASKET, false, 3.0),
    ];
    let (low, end) = moves(&mut app, towel, grip - Vec3::Z * 0.3, &path);
    assert!(
        low > BASKET_HALF.y * 2.0,
        "carried above the basket's rim, lowest point at {low} m"
    );
    assert!(in_basket(end), "ends in the basket: {end}");
}

#[test]
fn a_shirt_is_picked_up_from_a_heap_carried_and_dropped_into_the_basket() {
    let (mut app, shirt) = laid(GarmentKind::TShirt, Lay::Crumpled, Transform::IDENTITY, &[]);
    let middle = shape(&mut app, shirt).center_of_mass();
    let grip = Vec3::new(middle.x, 0.02, middle.z);
    let path = [
        (grip + Vec3::Y * 0.2, false, 1.5),
        (grip, false, 1.5),
        (grip, true, 1.0),
        (grip + Vec3::Y * 0.05, true, 0.25),
        (grip + Vec3::Y * 0.1, true, 0.25),
        (grip + Vec3::Y * 0.2, true, 0.5),
        (grip + Vec3::Y * 0.6, true, 2.5),
        (ABOVE_BASKET, true, 3.0),
        (ABOVE_BASKET, false, 3.0),
    ];
    let (low, end) = moves(&mut app, shirt, grip + Vec3::Y * 0.5, &path);
    assert!(
        low > BASKET_HALF.y * 2.0,
        "carried above the basket's rim, lowest point at {low} m"
    );
    assert!(in_basket(end), "ends in the basket: {end}");
}

#[test]
fn a_crumpled_garment_rests_and_sleeps_where_it_was_put() {
    let mut app = headless_app(0);
    room(&mut app);
    let at = Vec3::new(-1.0, 0.0, 0.5);
    let garment = app
        .world_mut()
        .spawn((
            Garment::new(GarmentKind::TShirt).laid(Lay::Crumpled),
            Transform::from_translation(at),
        ))
        .id();
    app.finish();
    app.cleanup();
    app.update();
    let first = shape(&mut app, garment);
    for _ in 0..60 {
        app.update();
    }
    let later = shape(&mut app, garment);
    assert!(later.asleep);
    assert_eq!(first.points, later.points);
    let (low, high) = later.bounds();
    assert!(low.y > -0.001 && high.y < 0.3, "{low} {high}");
    assert!(later.center_of_mass().xz().distance(at.xz()) < 0.3);
}

#[test]
fn wind_blows_a_hanging_towel_aside() {
    let rail = Vec3::new(-0.5, 1.0, 0.0);
    let middle = |wind: f32| {
        let (mut app, towel) = laid(
            GarmentKind::HandTowel,
            Lay::Hung,
            Transform::from_translation(rail + Vec3::Y * 0.01)
                .with_rotation(Quat::from_rotation_y(FRAC_PI_2)),
            &[(Vec3::new(0.02, 0.02, 0.6), rail)],
        );
        app.world_mut()
            .resource_mut::<crate::weather::Weather>()
            .wind_mps = Vec3::X * wind;
        for _ in 0..120 {
            app.update();
        }
        shape(&mut app, towel).center_of_mass()
    };
    let aside = middle(8.0).x - middle(0.0).x;
    assert!(aside > 0.05, "blown aside by {aside} m");
}
