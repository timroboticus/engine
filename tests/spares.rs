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
    let crates: Vec<Entity> = (0..2)
        .map(|i| {
            app.world_mut()
                .spawn(crate_at(Vec3::new(i as f32, 0.1, 0.0), Quat::IDENTITY))
                .id()
        })
        .collect();
    run(&mut app, 60);
    assert_eq!(spares(&app), 0);
    let flying = app
        .world_mut()
        .spawn(crate_at(Vec3::new(0.0, 2.0, 2.0), Quat::IDENTITY))
        .id();
    run(&mut app, 30);
    assert_eq!(spares(&app), 2, "compiled again, with new spares");
    for (i, crate_) in crates.iter().enumerate() {
        let at = pose(&app, *crate_).translation;
        assert!(at.distance(Vec3::new(i as f32, 0.1, 0.0)) < 0.002, "{at}");
    }
    let fallen = 2.0 - pose(&app, flying).translation.y;
    assert!(
        (fallen - 0.5 * 9.81 * 0.25).abs() < 0.05,
        "it fell for half a second: {fallen}"
    );

    // One of those compiled as an ordinary body leaves without compiling again, and another takes its place.
    app.world_mut().entity_mut(crates[0]).despawn();
    let late = app
        .world_mut()
        .spawn(crate_at(Vec3::new(3.0, 0.1, 0.0), Quat::IDENTITY))
        .id();
    run(&mut app, 60);
    assert_eq!(spares(&app), 2);
    assert!((pose(&app, late).translation.y - 0.1).abs() < 0.002);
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
