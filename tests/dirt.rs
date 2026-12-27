use engine::bevy::prelude::*;
use engine::prelude::*;

fn material(friction: f32) -> MaterialSpec {
    MaterialSpec {
        id: format!("friction {friction}"),
        density_kg_m3: 1000.0,
        friction,
        ..default()
    }
}

/// A floor of 4 x 4 m whose top is at 0, and dirt.
fn world(friction: f32) -> App {
    let mut app = headless_app(0);
    app.add_plugins(DirtPlugin);
    let floor = GeomDef::new(
        "floor",
        Shape::Box(Vec3::new(4.0, 0.1, 4.0)),
        0.0,
        material(friction),
    );
    app.world_mut().spawn((
        Floor,
        StaticGeom(floor),
        Transform::from_xyz(0.0, -0.05, 0.0),
    ));
    app.finish();
    app.cleanup();
    app
}

/// A box of 30 x 2 x 10 cm sliding ahead (−Z) from the middle of the floor.
fn sled(app: &mut App, mass_kg: f32, friction: f32) -> Entity {
    let mut body = BodyDef::new("sled", JointDef::Free).at(Transform::from_xyz(0.0, 0.0105, 0.0));
    body.geoms.push(GeomDef::new(
        "sled",
        Shape::Box(Vec3::new(0.3, 0.02, 0.1)),
        mass_kg,
        material(friction),
    ));
    app.world_mut().spawn(BodyTree(body)).id()
}

fn scatter(app: &mut App, kind: &str, count: u32) {
    let mut dirt = app.world_mut().resource_mut::<Dirt>();
    let kind = dirt.kind(kind).unwrap();
    dirt.scatter(kind, count, Vec2::new(-0.2, -0.5), Vec2::new(0.2, 0.1));
}

fn swept(app: &App) -> usize {
    let dirt = app.world().resource::<Dirt>();
    dirt.count_in(Vec2::new(-0.09, -0.2), Vec2::new(0.09, -0.06))
}

fn vacuum(height_m: f32) -> (usize, usize, f32) {
    let mut app = world(0.02);
    let sled = sled(&mut app, 1.0, 0.02);
    let opening = Transform::from_xyz(0.0, -0.01 + height_m, -0.06);
    app.world_mut().entity_mut(sled).insert(Nozzle {
        at: opening,
        airflow_m3_s: 0.03,
        width_m: 0.25,
        depth_m: 0.03,
        collected_kg: 0.0,
    });
    scatter(&mut app, "sand", 4000);
    app.update();
    let before = swept(&app);
    app.world_mut()
        .resource_mut::<Physics>()
        .shove(sled, Vec3::new(0.0, 0.0, -0.5));
    for _ in 0..90 {
        app.update();
    }
    let collected = app.world().get::<Nozzle>(sled).unwrap().collected_kg;
    (before, swept(&app), collected)
}

#[test]
fn a_nozzle_takes_sand_close_to_the_floor_and_none_from_high_up() {
    let (before, after, collected) = vacuum(0.003);
    assert!(before > 300, "{before} grains under its way");
    // Each grain is taken by chance: over 8 seeds 12 to 20 % are left.
    assert!(
        (after as f32) < 0.25 * before as f32,
        "{after} of {before} left"
    );
    assert!(collected > 0.0);
    let (before, after, collected) = vacuum(0.04);
    assert_eq!((after, collected), (before, 0.0), "air at 4 cm is too slow");
}

#[test]
fn a_pressed_cloth_takes_dust_and_pushes_the_rest_ahead() {
    let mut app = world(0.3);
    let sled = sled(&mut app, 2.0, 0.3);
    let pad = Wiper::new(Transform::from_xyz(0.0, -0.01, 0.0), 0.3, 0.1, 0.01);
    app.world_mut().entity_mut(sled).insert(pad);
    scatter(&mut app, "dust", 4000);
    app.update();
    let before = swept(&app);
    app.world_mut()
        .resource_mut::<Physics>()
        .shove(sled, Vec3::new(0.0, 0.0, -1.0));
    for _ in 0..60 {
        app.update();
    }
    let held = app.world().get::<Wiper>(sled).unwrap().held_kg;
    let left = swept(&app);
    assert!(held > 0.0);
    assert!(
        (left as f32) < 0.5 * before as f32,
        "{left} of {before} left"
    );
}

#[test]
fn dust_settles_from_dusty_air() {
    let mut app = world(0.5);
    app.world_mut().resource_mut::<Weather>().visibility_m = Some(10.0);
    for _ in 0..60 {
        app.update();
    }
    // 3.912 / 10 m / 600 m²/kg in the air, falling at 6 mm/s onto 16 m², in parcels of 1 mg: 63 per second.
    let count = app.world().resource::<Dirt>().count();
    assert!((55..=70).contains(&count), "{count} parcels");
}

#[test]
fn a_ball_rolls_down_a_gentle_slope_but_not_on_carpet() {
    // A baseball, on a slope of 1.5 %; carpet resists with about 2.7 %.
    let rolled_m = |carpet: bool| {
        let mut app = headless_app(0);
        let tilt = Quat::from_rotation_z(0.015_f32.atan());
        let floor = GeomDef::new(
            "floor",
            Shape::Box(Vec3::new(2.0, 0.1, 2.0)),
            0.0,
            material(0.8),
        );
        let floor = app
            .world_mut()
            .spawn((StaticGeom(floor), Transform::from_rotation(tilt)))
            .id();
        if carpet {
            app.world_mut().entity_mut(floor).insert(Carpet);
        }
        let start = tilt * Vec3::new(0.0, 0.05 + 0.037, 0.0);
        let mut ball = BodyDef::new("ball", JointDef::Free).at(Transform::from_translation(start));
        ball.geoms.push(GeomDef::new(
            "ball",
            Shape::Sphere(0.037),
            0.145,
            material(0.5),
        ));
        let ball = app.world_mut().spawn(BodyTree(ball)).id();
        app.finish();
        app.cleanup();
        for _ in 0..120 {
            app.update();
        }
        let place = app.world().get::<Transform>(ball).unwrap().translation;
        place.distance(start)
    };
    assert!(rolled_m(false) > 0.1);
    assert!(rolled_m(true) < 0.005);
}

#[derive(Resource, Default)]
struct Counted(usize);

#[test]
fn a_system_after_the_physics_step_sees_the_dirt_of_this_step() {
    let mut app = headless_app(0);
    // Added before the dirt's own system: without an order it would run first.
    let count = |dirt: Res<Dirt>, mut counted: ResMut<Counted>| counted.0 = dirt.count();
    app.init_resource::<Counted>()
        .add_systems(FixedUpdate, count.after(PhysicsStep))
        .add_plugins(DirtPlugin);
    let floor = GeomDef::new(
        "floor",
        Shape::Box(Vec3::new(4.0, 0.1, 4.0)),
        0.0,
        material(0.5),
    );
    let pose = Transform::from_xyz(0.0, -0.05, 0.0);
    app.world_mut().spawn((Floor, StaticGeom(floor), pose));
    app.finish();
    app.cleanup();
    scatter(&mut app, "dust", 20);
    app.update();
    assert_eq!(app.world().resource::<Counted>().0, 20);
}
