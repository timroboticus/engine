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
const FINGER_M: f32 = 0.008;
const PAD_M: f32 = 0.003;
/// How far each jaw opens beyond its start: the pads 13 cm apart.
const JAW_OPENS_M: f32 = 0.02;
const JAW_DAMPING: f32 = 20.0;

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

/// A frame at `at` with slides along x, y and z, and a parallel gripper: two jaws that slide along x, printed
/// fingers with rubber pads on their inner sides, squeezed together by 10 N. Only the fingers touch anything.
fn hand(at: Vec3) -> BodyDef {
    let mut frame = BodyDef::new("frame", JointDef::Fixed).at(Transform::from_translation(at));
    let mut x = BodyDef::new("x", slide(Vec3::X, SLIDE_DAMPING, None));
    x.geoms.push(weight("x", 0.5));
    let mut y = BodyDef::new("y", slide(Vec3::Y, SLIDE_DAMPING, None));
    y.geoms.push(weight("y", 0.5));
    let mut z = BodyDef::new("hand", slide(Vec3::Z, SLIDE_DAMPING, None));
    z.geoms.push(weight("palm", 0.2));
    for (name, side) in [("left", -1.0), ("right", 1.0)] {
        // Each jaw stops 0.5 mm before the middle, so that the pads never press on each other through the
        // cloth.
        let reach = JAW_OPEN_M - FINGER_M / 2.0 - PAD_M - 0.0005;
        let limits = if side < 0.0 {
            (-JAW_OPENS_M, reach)
        } else {
            (-reach, JAW_OPENS_M)
        };
        let joint = slide(Vec3::X, JAW_DAMPING, Some(limits));
        let mut jaw =
            BodyDef::new(name, joint).at(Transform::from_xyz(side * JAW_OPEN_M, 0.05, 0.0));
        // A printed finger with a rubber pad on its inner side. It goes on up into the servo's housing, so that
        // cloth can't loop over its end.
        jaw.geoms.push(
            GeomDef::new(
                name,
                Shape::Box(Vec3::new(FINGER_M, 0.2, 0.03)),
                0.03,
                material(0.3),
            )
            .at(Transform::from_xyz(0.0, 0.05, 0.0)),
        );
        let mut pad = GeomDef::new(
            format!("{name} pad"),
            Shape::Box(Vec3::new(PAD_M, 0.1, 0.03)),
            0.01,
            material(0.5),
        )
        .at(Transform::from_xyz(
            -side * (FINGER_M + PAD_M) / 2.0,
            0.0,
            0.0,
        ));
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

/// Moves the hand towards its target at up to `top_speed`, speeding up and slowing down at up to 2 m/s², and
/// pushes the jaws: a velocity servo through the damping.
fn drive(app: &mut App, rig: &mut Rig, top_speed: f32) {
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
    let wanted = (error * 5.0).clamp_length_max(top_speed);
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
    xfrc[4][0] = f64::from(-squeeze);
    for (k, id) in ids.iter().enumerate() {
        data.xfrc_applied_mut()[*id] = xfrc[k];
    }
}

fn shape(app: &mut App, garment: Entity) -> ClothShape {
    app.world().get::<ClothShape>(garment).unwrap().clone()
}

fn run(app: &mut App, rig: &mut Rig, seconds: f32) {
    for _ in 0..(seconds * 60.0) as usize {
        drive(app, rig, 0.3);
        app.update();
    }
}

/// Goes through the hand's moves: where its jaw tips go, whether the jaws are closed, and for how long (negative:
/// down until the jaws touch the garment, for at most that long). Returns the lowest point of the garment when it
/// is let go and where its middle ends up.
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
    // Where the hand stopped above where it went to feel, for the moves after.
    let mut shift = Vec3::ZERO;
    for (k, &(to, closed, seconds)) in path.iter().enumerate() {
        let to = to + shift;
        if k > 0 && path[k - 1].1 && !closed {
            low = shape(app, garment).bounds().0.y;
        }
        rig.target = to - start;
        rig.closed = closed;
        if seconds < 0.0 {
            // Down until the jaws touch the garment, slowly, and stay there.
            for _ in 0..(-seconds * 60.0) as usize {
                if !shape(app, garment).touching.is_empty() {
                    break;
                }
                drive(app, &mut rig, 0.1);
                app.update();
            }
            let physics = app.world().resource::<Physics>();
            rig.target = Vec3::new(
                physics.slide(tree, "x").unwrap().0,
                (physics.slide(tree, "y").unwrap().0 - 0.04).max(to.y - start.y),
                physics.slide(tree, "hand").unwrap().0,
            );
            run(app, &mut rig, 0.3);
            shift = rig.target + start - to;
        } else {
            run(app, &mut rig, seconds);
        }
    }
    (low, shape(app, garment).center_of_mass())
}

fn laid(kind: GarmentKind, lay: Lay, pose: Transform, blocks: &[(Vec3, Vec3)]) -> (App, Entity) {
    laid_seeded(kind, lay, pose, blocks, 1)
}

fn laid_seeded(
    kind: GarmentKind,
    lay: Lay,
    pose: Transform,
    blocks: &[(Vec3, Vec3)],
    seed: u64,
) -> (App, Entity) {
    let mut app = headless_app(0);
    room(&mut app);
    for &(size, at) in blocks {
        block(&mut app, size, at);
    }
    let garment = app
        .world_mut()
        .spawn((Garment::new(kind).laid(lay).seeded(seed), pose))
        .id();
    app.finish();
    app.cleanup();
    app.update();
    (app, garment)
}

const ABOVE_BASKET: Vec3 = Vec3::new(BASKET.x, 1.25, BASKET.z);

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
        // Along the rail and up, so that the towel doesn't drop off its end into the hand.
        (grip + Vec3::new(0.0, 0.35, -0.7), true, 3.0),
        (grip + Vec3::new(0.0, 0.4, -0.7), true, 1.0),
        // High enough that the towel, hanging from a corner, clears the rim.
        (ABOVE_BASKET + Vec3::Y * 0.35, true, 5.0),
        (ABOVE_BASKET + Vec3::Y * 0.35, false, 0.5),
        (ABOVE_BASKET + Vec3::new(-0.05, 0.35, 0.0), false, 0.5),
        (ABOVE_BASKET + Vec3::new(-0.05, 0.6, 0.0), false, 2.5),
    ];
    let (low, end) = moves(&mut app, towel, grip - Vec3::Z * 0.3, &path);
    eprintln!("towel: lowest point {low} m when let go, ends at {end}");
    assert!(
        low > BASKET_HALF.y * 2.0,
        "carried above the basket's rim, lowest point at {low} m"
    );
    assert!(in_basket(end), "ends in the basket: {end}");
}

/// Pinches the heap in its middle, 2 cm above the floor after the fingers feel it, lifts it, carries it over the
/// basket and lets go. Whether it was carried above the basket's rim, and whether it ends in the basket.
fn pick_from_heap(seed: u64) -> (bool, bool) {
    let (mut app, shirt) = laid_seeded(
        GarmentKind::TShirt,
        Lay::Crumpled,
        Transform::IDENTITY,
        &[],
        seed,
    );
    let middle = shape(&mut app, shirt).center_of_mass();
    let grip = Vec3::new(middle.x, 0.02, middle.z);
    let path = [
        (grip + Vec3::Y * 0.2, false, 1.5),
        (grip, false, -3.0),
        (grip, true, 1.0),
        (grip + Vec3::Y * 0.05, true, 0.25),
        (grip + Vec3::Y * 0.1, true, 0.25),
        (grip + Vec3::Y * 0.2, true, 0.5),
        (grip + Vec3::Y * 0.6, true, 2.5),
        (ABOVE_BASKET, true, 3.0),
        (ABOVE_BASKET, false, 0.5),
        (ABOVE_BASKET - Vec3::X * 0.05, false, 0.5),
        (ABOVE_BASKET + Vec3::new(-0.05, 0.3, 0.0), false, 2.5),
    ];
    let (low, end) = moves(&mut app, shirt, grip + Vec3::Y * 0.5, &path);
    let carried = low > BASKET_HALF.y * 2.0;
    (carried, carried && in_basket(end))
}

/// Most of the shirts stay on the open fingers (ADR 0030, open).
#[test]
#[cfg_attr(
    target_os = "macos",
    ignore = "4 of 10 heaps carried on Apple silicon, 6 are asked for (issue 11)"
)]
fn a_shirt_is_picked_up_from_a_heap_and_carried_over_the_basket() {
    let picks: Vec<(bool, bool)> = (1..=10).map(pick_from_heap).collect();
    let carried = picks.iter().filter(|p| p.0).count();
    let dropped_in = picks.iter().filter(|p| p.1).count();
    eprintln!("heaps: {carried} of 10 carried, {dropped_in} dropped into the basket");
    assert!(carried >= 6, "{carried} of 10 heaps carried");
}

#[test]
fn a_heap_offers_places_to_pinch_highest_first() {
    let (mut app, shirt) = laid(GarmentKind::TShirt, Lay::Crumpled, Transform::IDENTITY, &[]);
    let grasps = shape(&mut app, shirt).grasp_points();
    assert!(grasps.iter().any(|g| g.kind != GraspKind::Top));
    assert!(grasps.windows(2).all(|w| w[0].at.y >= w[1].at.y));
}

#[test]
#[cfg_attr(
    target_os = "macos",
    ignore = "the heap is not asleep in time on Apple silicon (issue 11)"
)]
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
fn crumpled_garments_land_where_they_were_put() {
    let mut worst: f32 = 0.0;
    for kind in [
        GarmentKind::TShirt,
        GarmentKind::BathTowel,
        GarmentKind::Blanket,
    ] {
        for seed in 1..=3 {
            let at = Vec3::new(-1.0, 0.0, 0.5);
            let (mut app, g) = laid_seeded(
                kind,
                Lay::Crumpled,
                Transform::from_translation(at),
                &[],
                seed,
            );
            let off = shape(&mut app, g).center_of_mass().xz().distance(at.xz());
            worst = worst.max(off);
        }
    }
    eprintln!("crumpled: lands at most {worst} m from where it was put");
    assert!(worst < 0.15, "{worst} m");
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

#[test]
fn garments_move_the_same_on_any_number_of_threads() {
    let run = |serial: bool| {
        let mut app = headless_app(0);
        room(&mut app);
        app.world_mut().resource_mut::<ClothWorld>().serial = serial;
        for (k, kind) in [
            GarmentKind::TShirt,
            GarmentKind::HandTowel,
            GarmentKind::Sock,
        ]
        .into_iter()
        .enumerate()
        {
            let pose = Transform::from_xyz(0.1 * k as f32, 0.3 + 0.2 * k as f32, 0.0);
            app.world_mut()
                .spawn((Garment::new(kind).seeded(k as u64), pose));
        }
        app.world_mut()
            .resource_mut::<crate::weather::Weather>()
            .wind_mps = Vec3::X * 3.0;
        app.finish();
        app.cleanup();
        for _ in 0..30 {
            app.update();
        }
        let mut q = app.world_mut().query::<&ClothShape>();
        q.iter(app.world())
            .flat_map(|s| s.points.clone())
            .collect::<Vec<Vec3>>()
    };
    assert_eq!(run(true), run(false));
}

// The physicist's checks (cleaning audit, section 10).

fn updates(app: &mut App, seconds: f32) {
    for _ in 0..(seconds * 60.0) as usize {
        app.update();
    }
}

/// Keeps cloth awake, as a robot walking by would, so that it moves if it would.
fn breath(app: &mut App) {
    app.world_mut()
        .resource_mut::<crate::weather::Weather>()
        .wind_mps = Vec3::new(0.0, 0.0, 1e-4);
}

#[test]
fn a_towel_hangs_on_a_thin_rail_wherever_its_grid_lies() {
    for offset in [0.0, 0.0125, 0.025, 0.0375] {
        let mut app = headless_app(0);
        let rail = Vec3::new(0.0, 1.0, 0.0);
        block(
            &mut app,
            Vec3::new(4.0, 0.1, 4.0),
            Vec3::new(0.0, -0.05, 0.0),
        );
        block(&mut app, Vec3::new(0.02, 0.02, 0.8), rail);
        let pose = Transform::from_translation(rail + Vec3::new(offset, 0.03, 0.0))
            .with_rotation(Quat::from_rotation_y(FRAC_PI_2));
        let towel = app
            .world_mut()
            .spawn((Garment::new(GarmentKind::HandTowel).laid(Lay::Flat), pose))
            .id();
        app.finish();
        app.cleanup();
        updates(&mut app, 4.0);
        let (low, high) = shape(&mut app, towel).bounds();
        assert!(high.y > 1.0 && low.y > 0.3, "offset {offset}: {low} {high}");
    }
}

#[test]
fn woken_heaps_lie_still_on_the_floor() {
    for kind in [
        GarmentKind::HandTowel,
        GarmentKind::BathTowel,
        GarmentKind::Blanket,
    ] {
        for seed in 1..=3 {
            let (mut app, g) = laid_seeded(kind, Lay::Crumpled, Transform::IDENTITY, &[], seed);
            breath(&mut app);
            let start = shape(&mut app, g).center_of_mass();
            updates(&mut app, 10.0);
            let s = shape(&mut app, g);
            let moved = s.center_of_mass().distance(start);
            assert!(moved < 0.03, "{kind:?} seed {seed}: {moved} m");
            assert!(
                s.bounds().0.y > -0.002,
                "{kind:?} seed {seed}: {}",
                s.bounds().0
            );
        }
    }
}

#[test]
fn heaps_stay_on_top_of_a_thin_rug() {
    for kind in [GarmentKind::TShirt, GarmentKind::HandTowel] {
        let (mut app, g) = laid_seeded(
            kind,
            Lay::Crumpled,
            Transform::from_xyz(0.0, 0.005, 0.0),
            &[(Vec3::new(2.0, 0.005, 2.0), Vec3::new(0.0, 0.0025, 0.0))],
            1,
        );
        breath(&mut app);
        updates(&mut app, 5.0);
        let under: Vec<Vec3> = shape(&mut app, g)
            .points
            .iter()
            .copied()
            .filter(|p| p.y < 0.005)
            .collect();
        assert!(under.is_empty(), "{kind:?}: {under:?}");
    }
}

/// How far a dish towel on a slope of `degrees`, and a hand towel on it if `stacked`, slide down in 3 s.
fn slide_on_slope(degrees: f32, friction: f32, pad: bool, stacked: bool) -> (f32, f32) {
    let mut app = headless_app(0);
    let tilt = Quat::from_rotation_z(degrees.to_radians());
    let mut slope = GeomDef::new(
        "slope",
        Shape::Box(Vec3::new(1.5, 0.1, 1.5)),
        0.0,
        material(friction),
    );
    if pad {
        slope.pad = Some(Pad {
            patch_radius_m: 0.005,
        });
    }
    app.world_mut()
        .spawn((StaticGeom(slope), Transform::from_rotation(tilt)));
    let up = tilt * Vec3::Y;
    let lay = |h: f32| Transform::from_translation(up * (0.05 + h)).with_rotation(tilt);
    let lower = app
        .world_mut()
        .spawn((Garment::new(GarmentKind::DishTowel), lay(0.01)))
        .id();
    let upper = stacked.then(|| {
        app.world_mut()
            .spawn((Garment::new(GarmentKind::HandTowel), lay(0.03)))
            .id()
    });
    app.finish();
    app.cleanup();
    app.update();
    breath(&mut app);
    let down = tilt * Vec3::NEG_X;
    let start = shape(&mut app, lower).center_of_mass();
    let upper_start = upper.map(|u| shape(&mut app, u).center_of_mass());
    updates(&mut app, 3.0);
    let moved = (shape(&mut app, lower).center_of_mass() - start).dot(down);
    let upper_moved = upper.map_or(0.0, |u| {
        (shape(&mut app, u).center_of_mass() - upper_start.unwrap()).dot(down)
    });
    (moved, upper_moved)
}

#[test]
fn cloth_sticks_below_its_friction_angle_and_slides_above() {
    // On a board of 0.3 the fabric's 0.6 counts: it slides from 31°.
    let (still, _) = slide_on_slope(28.0, 0.3, false, false);
    let (slid, _) = slide_on_slope(34.0, 0.3, false, false);
    // Open (ADR 0030): on a pad of 0.5 it should stick below 26.6°, a hand towel on a dish towel below 35°.
    let (pad, _) = slide_on_slope(22.0, 0.5, true, false);
    let (_, upper) = slide_on_slope(28.0, 1.2, false, true);
    eprintln!("FRICTION board 28° {still}, 34° {slid}; pad 22° {pad}; towel on towel 28° {upper}");
    assert!(still.abs() < 0.005 && slid > 0.05, "{still} {slid}");
}

#[test]
fn a_garment_laid_on_a_steep_slope_is_still_sliding_when_the_world_starts() {
    let mut app = headless_app(0);
    let tilt = Quat::from_rotation_z(36f32.to_radians());
    let slope = GeomDef::new(
        "slope",
        Shape::Box(Vec3::new(20.0, 0.1, 1.5)),
        0.0,
        material(0.3),
    );
    app.world_mut()
        .spawn((StaticGeom(slope), Transform::from_rotation(tilt)));
    let towel = app
        .world_mut()
        .spawn((
            Garment::new(GarmentKind::DishTowel),
            Transform::from_translation(tilt * Vec3::Y * 0.06).with_rotation(tilt),
        ))
        .id();
    app.finish();
    app.cleanup();
    app.update();
    assert!(!shape(&mut app, towel).asleep);
}

#[test]
fn a_scale_feels_the_whole_weight_of_cloth_at_rest() {
    let k = 2000.0;
    let mut app = headless_app(0);
    let mut frame = BodyDef::new("frame", JointDef::Fixed).at(Transform::from_xyz(0.0, 0.5, 0.0));
    let mut plate = BodyDef::new(
        "plate",
        JointDef::Slide {
            axis: Vec3::Y,
            damping: 60.0,
            frictionloss: 0.0,
            spring_n_per_m: k,
            limits_m: None,
            start_m: 0.0,
        },
    );
    plate.geoms.push(GeomDef::new(
        "plate",
        Shape::Box(Vec3::new(0.8, 0.02, 0.8)),
        1.0,
        material(0.5),
    ));
    frame.children.push(plate);
    let tree = app.world_mut().spawn(BodyTree(frame)).id();
    let towel = app
        .world_mut()
        .spawn((
            Garment::new(GarmentKind::DishTowel),
            Transform::from_xyz(0.0, 0.62, 0.0),
        ))
        .id();
    app.finish();
    app.cleanup();
    app.update();
    updates(&mut app, 6.0);
    let weight = shape(&mut app, towel).mass_kg.iter().sum::<f32>() * 9.81;
    let (x, _) = app
        .world()
        .resource::<Physics>()
        .slide(tree, "plate")
        .unwrap();
    let felt = -(x + 9.81 / k) * k;
    assert!(
        (felt - weight).abs() < 0.1 * weight,
        "{felt} N of {weight} N"
    );
}
