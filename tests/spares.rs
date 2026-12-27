use engine::bevy::prelude::*;
use engine::prelude::*;

fn material() -> MaterialSpec {
    MaterialSpec {
        id: "wood".into(),
        density_kg_m3: 600.0,
        friction: 0.5,
        ..default()
    }
}

fn crate_at(at: Vec3, turned: Quat) -> BodyTree {
    let pose = Transform::from_translation(at).with_rotation(turned);
    let mut body = BodyDef::new("crate", JointDef::Free).at(pose);
    let shape = Shape::Box(Vec3::new(0.4, 0.2, 0.3));
    body.geoms.push(GeomDef::new("box", shape, 3.0, material()));
    BodyTree(body)
}

fn world(spares: usize) -> App {
    let mut app = headless_app(0);
    app.insert_resource(SpareBodies(spares));
    let floor = GeomDef::new(
        "floor",
        Shape::Box(Vec3::new(20.0, 0.2, 20.0)),
        0.0,
        material(),
    );
    app.world_mut().spawn((
        Floor,
        StaticGeom(floor),
        Transform::from_xyz(0.0, -0.1, 0.0),
    ));
    app.finish();
    app.cleanup();
    app
}

fn run(app: &mut App, updates: usize) {
    for _ in 0..updates {
        app.update();
    }
}

fn pose(app: &App, entity: Entity) -> Transform {
    *app.world().get::<Transform>(entity).unwrap()
}

fn spares(app: &App) -> usize {
    app.world().resource::<Physics>().spares()
}

#[test]
fn a_box_takes_a_spare_and_gives_it_back() {
    let mut app = world(4);
    run(&mut app, 30);
    let first = app
        .world_mut()
        .spawn(crate_at(Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY))
        .id();
    run(&mut app, 120);
    let second = app
        .world_mut()
        .spawn(crate_at(Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY))
        .id();
    run(&mut app, 120);
    assert_eq!(spares(&app), 2);
    // Each rests on what is below it, and they touch.
    assert!(
        (pose(&app, first).translation.y - 0.1).abs() < 0.002,
        "{:?}",
        pose(&app, first)
    );
    assert!(
        (pose(&app, second).translation.y - 0.3).abs() < 0.004,
        "{:?}",
        pose(&app, second)
    );
    let physics = app.world().resource::<Physics>();
    assert!(physics.touching(second).any(|other| other == first));
    assert!(app.world().get::<TreeBodies>(first).is_some());

    app.world_mut().entity_mut(first).despawn();
    run(&mut app, 120);
    assert_eq!(spares(&app), 3);
    assert!(
        (pose(&app, second).translation.y - 0.1).abs() < 0.002,
        "it fell onto the floor"
    );
    assert!(
        app.world_mut()
            .resource_mut::<Physics>()
            .overlaps(0.001)
            .is_empty()
    );
    // The world was never compiled again: it still has the floor's world body and the four spares.
    let physics = app.world().resource::<Physics>();
    assert_eq!(physics.model().unwrap().ffi().nbody, 5);
}

/// A box that takes a spare moves as one that the world was compiled with.
#[test]
fn a_spare_moves_like_a_compiled_body() {
    let tumbling = Quat::from_euler(EulerRot::XYZ, 0.4, 0.2, 0.7);
    let path = |spares: usize| {
        let mut app = world(spares);
        if spares > 0 {
            run(&mut app, 1);
        }
        let crate_ = app
            .world_mut()
            .spawn(crate_at(Vec3::new(0.0, 0.6, 0.0), tumbling))
            .id();
        let mut path = Vec::new();
        for _ in 0..90 {
            app.update();
            path.push(pose(&app, crate_));
        }
        (path, spares - self::spares(&app))
    };
    let (compiled, _) = path(0);
    let (adopted, used) = path(2);
    assert_eq!(used, 1);
    for (a, b) in compiled.iter().zip(&adopted) {
        assert!(a.translation.distance(b.translation) < 1e-4, "{a:?} {b:?}");
        assert!(a.rotation.dot(b.rotation).abs() > 1.0 - 1e-6, "{a:?} {b:?}");
    }
    assert!(compiled.last().unwrap().translation.y < 0.25, "it landed");
}

#[test]
fn more_than_the_spares_compiles_again_and_keeps_everything_where_it_is() {
    let mut app = world(2);
    run(&mut app, 1);
    let crates = [0, 1].map(|i| {
        app.world_mut()
            .spawn(crate_at(Vec3::new(i as f32, 0.1, 0.0), Quat::IDENTITY))
            .id()
    });
    run(&mut app, 60);
    assert_eq!(spares(&app), 0);
    // Both are on their way when the world is compiled again: one in the air, one sliding.
    let mut physics = app.world_mut().resource_mut::<Physics>();
    physics.shove(crates[0], Vec3::new(0.0, 3.0, 0.0));
    physics.shove(crates[1], Vec3::new(2.0, 0.0, 0.0));
    run(&mut app, 15);
    let physics = app.world().resource::<Physics>();
    let speeds = crates.map(|c| physics.body_velocity(c).unwrap().0);
    let before = crates.map(|c| pose(&app, c).translation);
    assert!(before[0].y > 0.4 && before[1].x > 1.2, "{before:?}");
    let flying = app
        .world_mut()
        .spawn(crate_at(Vec3::new(0.0, 2.0, 2.0), Quat::IDENTITY))
        .id();
    run(&mut app, 1);
    assert_eq!(spares(&app), 2, "compiled again, with new spares");
    // One update on, each has moved by its speed.
    for i in 0..2 {
        let moved = pose(&app, crates[i]).translation - before[i];
        assert!(
            moved.distance(speeds[i] / 60.0) < 0.004,
            "{moved} {}",
            speeds[i]
        );
    }
    run(&mut app, 29);
    let fallen = 2.0 - pose(&app, flying).translation.y;
    assert!(
        (fallen - 0.5 * 9.81 * 0.25).abs() < 0.05,
        "it fell for half a second: {fallen}"
    );
    run(&mut app, 60);
    let bodies = app
        .world()
        .resource::<Physics>()
        .model()
        .unwrap()
        .ffi()
        .nbody;

    // One of those compiled as an ordinary body leaves without compiling again, and another takes its place.
    app.world_mut().entity_mut(crates[0]).despawn();
    let late = app
        .world_mut()
        .spawn(crate_at(Vec3::new(3.0, 0.1, 0.0), Quat::IDENTITY))
        .id();
    run(&mut app, 60);
    assert_eq!(spares(&app), 2);
    assert!((pose(&app, late).translation.y - 0.1).abs() < 0.002);
    let physics = app.world().resource::<Physics>();
    assert_eq!(physics.model().unwrap().ffi().nbody, bodies, "not compiled");
}

/// MuJoCo keeps a full inertia for a shape that is not in the middle of its body. A spare has room for it.
#[test]
fn a_shape_off_the_middle_of_its_body_takes_a_spare_and_moves_right() {
    let tumbling = Quat::from_euler(EulerRot::XYZ, 0.4, 0.2, 0.7);
    let path = |spares: usize| {
        let mut app = world(spares);
        run(&mut app, 1);
        let mut lopsided = crate_at(Vec3::new(0.0, 0.6, 0.0), tumbling);
        lopsided.0.geoms[0].pose.translation.x = 0.1;
        let lopsided = app.world_mut().spawn(lopsided).id();
        let mut path = Vec::new();
        for _ in 0..90 {
            app.update();
            path.push(pose(&app, lopsided));
        }
        (path, self::spares(&app))
    };
    let (compiled, _) = path(0);
    let (adopted, left) = path(2);
    assert_eq!(left, 1);
    for (a, b) in compiled.iter().zip(&adopted) {
        assert!(a.translation.distance(b.translation) < 1e-4, "{a:?} {b:?}");
        assert!(a.rotation.dot(b.rotation).abs() > 1.0 - 1e-6, "{a:?} {b:?}");
    }
}

/// A box compiled with the world has a diagonal inertia: what takes its body after it has to have one too.
#[test]
fn a_body_compiled_for_a_diagonal_inertia_is_not_given_to_a_lopsided_one() {
    let mut app = world(0);
    let plain = app
        .world_mut()
        .spawn(crate_at(Vec3::new(0.0, 0.1, 0.0), Quat::IDENTITY))
        .id();
    app.insert_resource(SpareBodies(1));
    run(&mut app, 1);
    let compiled = |app: &App| {
        app.world()
            .resource::<Physics>()
            .model()
            .unwrap()
            .ffi()
            .nbody
    };
    let bodies = compiled(&app);
    let mut lopsided = crate_at(Vec3::new(2.0, 0.6, 0.0), Quat::IDENTITY);
    lopsided.0.geoms[0].pose.translation.x = 0.1;
    let first = app.world_mut().spawn(lopsided.clone()).id();
    run(&mut app, 1);
    assert_eq!((spares(&app), compiled(&app)), (0, bodies));
    // The spare is taken: only the plain box's body is free, which doesn't hold a lopsided one.
    app.world_mut().entity_mut(plain).despawn();
    app.world_mut().entity_mut(first).despawn();
    run(&mut app, 1);
    assert_eq!((spares(&app), compiled(&app)), (2, bodies));
    app.world_mut().spawn(lopsided.clone());
    app.world_mut().spawn(lopsided);
    run(&mut app, 1);
    assert_eq!(spares(&app), 1, "compiled again, with a new spare");
}

#[test]
fn balls_and_cylinders_take_spares_and_rest_on_the_floor() {
    let mut app = world(2);
    run(&mut app, 1);
    let shapes = [
        Shape::Sphere(0.1),
        Shape::Cylinder {
            radius: 0.1,
            length: 0.2,
        },
    ];
    let bodies: Vec<Entity> = (0..2)
        .map(|i| {
            let mut body = crate_at(Vec3::new(i as f32, 0.3, 0.0), Quat::IDENTITY);
            body.0.geoms[0].shape = shapes[i].clone();
            app.world_mut().spawn(body).id()
        })
        .collect();
    run(&mut app, 120);
    assert_eq!(spares(&app), 0);
    for body in bodies {
        let at = pose(&app, body).translation;
        assert!((at.y - 0.1).abs() < 0.003, "{at}");
    }
}

#[test]
fn the_same_spawns_and_despawns_give_the_same_world() {
    let run_it = || {
        let mut app = world(3);
        run(&mut app, 1);
        let spawn = |app: &mut App, x: f32| {
            let at = Vec3::new(x, 0.5, 0.0);
            app.world_mut()
                .spawn(crate_at(at, Quat::from_rotation_z(0.3)))
                .id()
        };
        let (a, b) = (spawn(&mut app, 0.0), spawn(&mut app, 0.1));
        run(&mut app, 40);
        app.world_mut().entity_mut(a).despawn();
        let c = spawn(&mut app, 0.2);
        run(&mut app, 80);
        (pose(&app, b), pose(&app, c))
    };
    assert_eq!(run_it(), run_it());
}

#[test]
fn a_tree_that_does_not_fit_compiles_again() {
    let mut app = world(2);
    run(&mut app, 1);
    let mut cart = crate_at(Vec3::new(0.0, 0.5, 0.0), Quat::IDENTITY).0;
    let mut wheel =
        BodyDef::new("wheel", JointDef::hinge(Vec3::Z)).at(Transform::from_xyz(0.0, -0.2, 0.0));
    wheel
        .geoms
        .push(GeomDef::new("wheel", Shape::Sphere(0.05), 0.2, material()));
    cart.children.push(wheel);
    let cart = app.world_mut().spawn(BodyTree(cart)).id();
    run(&mut app, 120);
    assert_eq!(spares(&app), 2);
    assert!(pose(&app, cart).translation.y < 0.3, "it is simulated");
}

#[test]
fn a_lamp_that_becomes_a_static_geom_compiles_again() {
    let mut app = world(2);
    let lamp = Lamp {
        lumens: 800.0,
        color_temperature_k: 3000.0,
        radius_m: 0.05,
        beam_deg: 120.0,
        flicker: None,
    };
    let lamp = app
        .world_mut()
        .spawn((lamp, Transform::from_xyz(5.0, 0.5, 0.0)))
        .id();
    run(&mut app, 1);
    let slab = GeomDef::new("slab", Shape::Box(Vec3::ONE), 0.0, material());
    app.world_mut().entity_mut(lamp).insert(StaticGeom(slab));
    let on_it = app
        .world_mut()
        .spawn(crate_at(Vec3::new(5.0, 1.3, 0.0), Quat::IDENTITY))
        .id();
    run(&mut app, 120);
    let at = pose(&app, on_it).translation;
    assert!((at.y - 1.1).abs() < 0.005, "{at}");
}

#[test]
fn a_body_is_placed_with_its_speed_in_the_step_that_it_is_spawned() {
    for spares in [0, 64] {
        let mut app = world(spares);
        app.update();
        let tree = crate_at(Vec3::Y, Quat::IDENTITY);
        let body = app.world_mut().spawn(tree).id();
        let turned = Quat::from_rotation_x(1.0);
        let to = Transform::from_xyz(1.0, 5.0, 2.0).with_rotation(turned);
        let mut physics = app.world_mut().resource_mut::<Physics>();
        physics.place(body, to, Vec3::X * 3.0, Vec3::Y * 2.0);
        app.update();
        let at = *app.world().get::<Transform>(body).unwrap();
        let physics = app.world().resource::<Physics>();
        let (speed, turn) = physics.body_velocity(body).unwrap();
        // What is shown is one step of the 16 behind.
        assert!(
            (at.translation - Vec3::new(1.047, 5.0, 2.0)).length() < 0.003,
            "{at:?}"
        );
        assert!((speed.x - 3.0).abs() < 0.01, "{speed}");
        assert!((turn - Vec3::Y * 2.0).length() < 0.05, "{turn}");
    }
}

#[test]
fn a_world_with_spares_compiles_fast() {
    let start = std::time::Instant::now();
    world(64).update();
    // It was over a second while they all waited in one place.
    assert!(start.elapsed().as_secs_f32() < 0.5, "{:?}", start.elapsed());
}
