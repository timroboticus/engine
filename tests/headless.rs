use std::sync::Arc;

use engine::bevy::prelude::*;
use engine::prelude::*;

fn concrete() -> MaterialSpec {
    MaterialSpec {
        id: "concrete".into(),
        density_kg_m3: 2400.0,
        friction: 0.7,
        restitution: 0.2,
        roughness: None,
        source: String::new(),
        ..default()
    }
}

/// A cube of triangles, made of two convex pieces.
fn cube(side: f32) -> Shape {
    let corner = |i: u32| {
        let sign = |bit: u32| if i & bit == 0 { -0.5 } else { 0.5 };
        Vec3::new(sign(1), sign(2), sign(4)) * side
    };
    let vertices = (0..8)
        .map(|i| Vertex {
            position: corner(i),
            normal: corner(i).normalize(),
            uv: Vec2::ZERO,
        })
        .collect();
    let faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let triangles = faces
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
        .map(|vertices| Triangle {
            vertices,
            surface: 0,
        })
        .collect();
    let half = |offset: f32| {
        let squeeze = |v: Vec3| Vec3::new(v.x / 2.0 + offset * side, v.y, v.z);
        (0..8).map(|i| squeeze(corner(i))).collect()
    };
    let surface = Surface {
        color: Color::WHITE,
        texture: None,
        roughness: None,
    };
    let pieces = vec![half(-0.25), half(0.25)];
    Shape::Mesh(Arc::new(
        MeshAsset::new(vertices, triangles, vec![surface], pieces).unwrap(),
    ))
}

/// Drops a tumbling box; returns its final pose.
fn drop_box(shape: Shape, seed: u64) -> Transform {
    let mut app = headless_app(seed);
    app.add_plugins(ArenaPlugin::default());
    let mut body = BodyDef::new("box", JointDef::Free).at(Transform::from_xyz(0.0, 1.0, 0.0)
        .with_rotation(Quat::from_euler(EulerRot::XYZ, 0.4, 0.2, 0.1)));
    body.geoms.push(GeomDef::new("box", shape, 2.0, concrete()));
    let entity = app.world_mut().spawn(BodyTree(body)).id();
    app.finish();
    app.cleanup();
    for _ in 0..(3.0 * TIMESTEP_HZ) as usize {
        app.update();
    }
    let names: Vec<_> = app
        .world()
        .resource::<Physics>()
        .touching(entity)
        .map(|e| app.world().get::<Name>(e).unwrap().as_str())
        .collect();
    assert_eq!(names, ["floor"]);
    *app.world().get::<Transform>(entity).unwrap()
}

#[test]
fn box_falls_and_rests_on_floor() {
    let mesh = cube(0.5);
    assert!((mesh.volume() - 0.125).abs() < 1e-6);
    for shape in [Shape::Box(Vec3::splat(0.5)), mesh] {
        let y = drop_box(shape, 0).translation.y;
        assert!(
            (y - 0.25).abs() < 0.005,
            "box should rest on the floor, y = {y}"
        );
    }
}

#[test]
fn a_body_that_mujoco_refuses_leaves_the_world_as_it_was() {
    let mut app = headless_app(0);
    app.add_plugins(ArenaPlugin::default());
    let spawn = |app: &mut App, name: &str, kg: f32| {
        let at = Transform::from_translation(Vec3::new(0.0, 1.0, 0.0));
        let mut body = BodyDef::new(name, JointDef::Free).at(at);
        let shape = Shape::Box(Vec3::splat(0.1));
        body.geoms.push(GeomDef::new(name, shape, kg, concrete()));
        app.world_mut().spawn(BodyTree(body)).id()
    };
    let good = spawn(&mut app, "good", 1.0);
    app.finish();
    app.cleanup();
    app.update();
    assert!(app.world().resource::<Physics>().refused().is_none());

    // Nothing can move a body without mass.
    let bad = spawn(&mut app, "bad", 0.0);
    let before = app.world().get::<Transform>(good).unwrap().translation.y;
    app.update();
    app.update();
    let physics = app.world().resource::<Physics>();
    assert!(physics.refused().is_some_and(|why| why.contains("mass")));
    assert!(physics.body_velocity(bad).is_none());
    let after = app.world().get::<Transform>(good).unwrap().translation.y;
    assert!(after < before, "the rest goes on falling: {before} {after}");

    app.world_mut().despawn(bad);
    app.update();
    assert!(app.world().resource::<Physics>().refused().is_none());
}

#[test]
fn a_sleeping_box_wakes_when_something_hits_it() {
    let mut app = headless_app(0);
    app.add_plugins(ArenaPlugin::default());
    let mut spawn = |name: &str, side: f32, kg: f32, at: Vec3| {
        let mut body = BodyDef::new(name, JointDef::Free).at(Transform::from_translation(at));
        let shape = Shape::Box(Vec3::splat(side));
        body.geoms.push(GeomDef::new(name, shape, kg, concrete()));
        app.world_mut().spawn(BodyTree(body)).id()
    };
    let resting = spawn("resting", 0.1, 0.2, Vec3::new(0.0, 0.05, 0.0));
    spawn("falling", 0.1, 2.0, Vec3::new(0.06, 8.0, 0.0));
    app.finish();
    app.cleanup();
    let mut poses = Vec::new();
    for _ in 0..(2.0 * TIMESTEP_HZ) as usize {
        app.update();
        poses.push(*app.world().get::<Transform>(resting).unwrap());
    }
    // The other one lands after 1.27 s.
    assert_eq!(poses[60], poses[70], "asleep, so without even a tremor");
    assert_ne!(poses[70], poses[80], "woken by the blow");
}

/// A world with a large concrete floor and nothing else.
fn outdoors(weather: Weather) -> App {
    let mut app = headless_app(0);
    app.insert_resource(weather);
    let size = Vec3::new(40.0, 0.1, 40.0);
    let floor = GeomDef::new("floor", Shape::Box(size), 0.0, concrete());
    let pose = Transform::from_xyz(0.0, -0.05, 0.0);
    app.world_mut().spawn((Floor, StaticGeom(floor), pose));
    app
}

fn spawn_box(app: &mut App, size: Vec3, kg: f32, friction: f32, at: Vec3) -> Entity {
    let mut body = BodyDef::new("box", JointDef::Free).at(Transform::from_translation(at));
    let material = MaterialSpec {
        friction,
        ..concrete()
    };
    let geom = GeomDef::new("box", Shape::Box(size), kg, material);
    body.geoms.push(geom);
    app.world_mut().spawn(BodyTree(body)).id()
}

fn wind(mps: f32) -> Weather {
    Weather {
        wind_mps: Vec3::X * mps,
        ..default()
    }
}

#[test]
fn wind_carries_a_falling_box_along() {
    let mut app = outdoors(wind(10.0));
    let size = Vec3::new(0.1, 0.2, 0.3);
    let falling = spawn_box(&mut app, size, 1.0, 0.7, Vec3::Y * 2.0);
    for _ in 0..6 {
        app.update();
    }
    let physics = app.world().resource::<Physics>();
    let (velocity, _) = physics.body_velocity(falling).unwrap();
    // ½·1.2·1.05·0.06 m² make it 10 − 1 / (0.1 + 0.0378·t) m/s fast.
    assert!((velocity.x - 0.364).abs() < 0.01, "{velocity}");
}

#[test]
fn a_shove_shows_in_the_velocity_at_once() {
    let mut app = outdoors(Weather::default());
    let part = |name: &str, joint: JointDef, x: f32| {
        let mut body = BodyDef::new(name, joint).at(Transform::from_xyz(x, 0.0, 0.0));
        let shape = Shape::Box(Vec3::splat(0.1));
        body.geoms.push(GeomDef::new(name, shape, 1.0, concrete()));
        body
    };
    let mut sled = part("sled", JointDef::Free, 0.0);
    sled.pose.translation.y = 5.0;
    sled.children.push(part("arm", JointDef::Fixed, 0.2));
    let sled = app.world_mut().spawn(BodyTree(sled)).id();
    let other = spawn_box(
        &mut app,
        Vec3::splat(0.1),
        1.0,
        0.7,
        Vec3::new(2.0, 5.0, 0.0),
    );
    app.update();
    let arm = app.world().get::<TreeBodies>(sled).unwrap().0["arm"];

    let mut physics = app.world_mut().resource_mut::<Physics>();
    let speed = |physics: &Physics, body| physics.body_velocity(body).unwrap().0;
    let falls = speed(&physics, sled);
    physics.shove(sled, Vec3::X * 2.0);
    physics.shove(sled, Vec3::new(1.0, 0.0, 0.5));
    let shoved = Vec3::new(3.0, 0.0, 0.5);
    assert!(speed(&physics, sled).abs_diff_eq(falls + shoved, 1e-6));
    assert!(speed(&physics, arm).abs_diff_eq(falls + shoved, 1e-6));
    assert!(speed(&physics, other).abs_diff_eq(falls, 1e-6));

    app.update();
    let after = speed(app.world().resource::<Physics>(), sled);
    assert!(
        (after - shoved).with_y(0.0).length() < 1e-3,
        "counted once: {after}"
    );
}

#[test]
fn wind_wakes_what_it_can_move() {
    let mut app = outdoors(Weather::default());
    let cube = Vec3::splat(0.2);
    let light = spawn_box(&mut app, cube, 0.1, 0.7, Vec3::new(0.0, 0.1, 0.0));
    let heavy = spawn_box(&mut app, cube, 2.0, 0.7, Vec3::new(0.0, 0.1, 1.0));
    let run = |app: &mut App| {
        for _ in 0..120 {
            app.update();
        }
        [light, heavy].map(|e| *app.world().get::<Transform>(e).unwrap())
    };
    let before = run(&mut app);
    for resting in [light, heavy] {
        assert!(app.world().resource::<Physics>().asleep(resting));
    }
    // 2.5 N: enough to slide 0.1 kg, but not 2 kg.
    app.insert_resource(wind(10.0));
    let after = run(&mut app);
    assert!(after[0].translation.x > before[0].translation.x + 0.5);
    assert_eq!(after[1], before[1]);
    assert!(app.world().resource::<Physics>().asleep(heavy));

    app.insert_resource(Weather::default());
    run(&mut app);
    assert!(app.world().resource::<Physics>().asleep(light));
}

#[test]
fn a_dusty_floor_is_slippery() {
    let mut app = outdoors(Weather {
        floor_friction: Some(0.3),
        ..default()
    });
    let size = Vec3::new(0.3, 0.04, 0.3);
    let sliding = spawn_box(&mut app, size, 1.0, 0.9, Vec3::Y * 0.02);
    app.update();
    let mut physics = app.world_mut().resource_mut::<Physics>();
    physics.shove(sliding, Vec3::X * 2.0);
    for _ in 0..120 {
        app.update();
    }
    // v² / (2·μ·g)
    let slid = app.world().get::<Transform>(sliding).unwrap().translation.x;
    assert!((slid / 0.68 - 1.0).abs() < 0.1, "{slid} m");
}

#[test]
fn systems_can_go_before_and_after_the_physics_step() {
    #[derive(Resource, Default)]
    struct Seen(Vec<f32>);

    fn look(boxes: Query<&Transform, With<BodyTree>>, mut seen: ResMut<Seen>) {
        seen.0.extend(boxes.iter().map(|at| at.translation.y));
    }
    fn drop_a_box(mut commands: Commands, mut done: Local<bool>) {
        if !std::mem::replace(&mut *done, true) {
            let mut body =
                BodyDef::new("box", JointDef::Free).at(Transform::from_xyz(0.0, 2.0, 0.0));
            let shape = Shape::Box(Vec3::splat(0.1));
            body.geoms.push(GeomDef::new("box", shape, 1.0, concrete()));
            commands.spawn(BodyTree(body));
        }
    }

    let mut app = outdoors(Weather::default());
    app.init_resource::<Seen>()
        .add_systems(FixedUpdate, look.after(PhysicsStep))
        .add_systems(FixedUpdate, drop_a_box.before(PhysicsStep));
    app.update();
    // Spawned, simulated and seen in one update: g·t²/2 = 1.4 mm down, give or take a step of the physics.
    let seen = &app.world().resource::<Seen>().0;
    assert_eq!(seen.len(), 1);
    assert!((2.0 - seen[0] - 0.0014).abs() < 0.0002, "{seen:?}");
}

#[test]
fn every_update_is_one_step() {
    let mut app = headless_app(0);
    app.add_plugins(ArenaPlugin::default());
    app.finish();
    app.cleanup();
    for updates in 1..4 {
        app.update();
        let time_s = app.world().resource::<Physics>().time_s();
        assert!((time_s * TIMESTEP_HZ - updates as f64).abs() < 1e-6);
    }
}

#[test]
#[should_panic(expected = "must be a multiple of 60")]
fn odd_physics_rates_are_refused() {
    let mut app = headless_app(0);
    app.world_mut().resource_mut::<Physics>().physics_hz = 500.0;
    app.add_plugins(ArenaPlugin::default());
    app.update();
}

#[test]
fn a_limb_falls_to_its_limit_and_reports_its_joint() {
    let mut app = headless_app(0);
    let post = GeomDef::new(
        "post",
        Shape::Box(Vec3::new(0.1, 0.9, 0.1)),
        1.0,
        concrete(),
    );
    let mut base = BodyDef::new("base", JointDef::Fixed).at(Transform::from_xyz(0.0, 2.0, 0.0));
    base.geoms
        .push(post.at(Transform::from_xyz(0.0, -0.5, 0.0)));
    let rod = |length: f32| {
        let shape = Shape::Box(Vec3::new(0.02, 0.02, length));
        GeomDef::new("rod", shape, 0.1, concrete()).at(Transform::from_xyz(
            0.0,
            0.0,
            -0.1 - length / 2.0,
        ))
    };
    // Both stick out along −Z, so falling turns them to negative angles about X.
    let mut upper = JointDef::hinge(Vec3::X);
    if let JointDef::Hinge { limits_rad, .. } = &mut upper {
        *limits_rad = Some((-0.5, 1.0));
    }
    let mut upper = BodyDef::new("upper", upper);
    upper.geoms.push(rod(0.2));
    let mut lower = BodyDef::new("lower", JointDef::hinge(Vec3::X));
    lower.pose = Transform::from_xyz(0.0, 0.0, -0.35);
    lower.geoms.push(rod(0.5));
    upper.children.push(lower);
    base.children.push(upper);
    let robot = app.world_mut().spawn(BodyTree(base)).id();

    let (mut fastest, mut hit_itself) = (0.0_f32, false);
    for _ in 0..600 {
        app.update();
        let physics = app.world().resource::<Physics>();
        fastest = fastest.min(physics.hinge(robot, "upper").unwrap().1);
        hit_itself |= physics.touching_itself(robot).next().is_some();
        assert_eq!(physics.touching(robot).count(), 0);
    }
    let physics = app.world().resource::<Physics>();
    let (angle, _) = physics.hinge(robot, "upper").unwrap();
    assert!((angle + 0.5).abs() < 0.03, "rests at {angle} rad");
    assert!(fastest < -1.0, "fell at {fastest} rad/s");
    assert!(hit_itself, "the lower rod swings into the post");
    assert!(physics.hinge(robot, "base").is_none());
}

#[test]
fn dry_friction_holds_a_load() {
    let mut app = headless_app(0);
    let mut base = BodyDef::new("base", JointDef::Fixed).at(Transform::from_xyz(0.0, 1.0, 0.0));
    let mut joint = JointDef::hinge(Vec3::X);
    if let JointDef::Hinge { frictionloss, .. } = &mut joint {
        // Twice the torque of 0.1 kg on an arm of 0.1 m.
        *frictionloss = 2.0 * 0.1 * 9.81 * 0.1;
    }
    let mut arm = BodyDef::new("arm", joint);
    let load = GeomDef::new("load", Shape::Sphere(0.01), 0.1, concrete());
    arm.geoms.push(load.at(Transform::from_xyz(0.0, 0.0, -0.1)));
    base.children.push(arm);
    let robot = app.world_mut().spawn(BodyTree(base)).id();
    for _ in 0..600 {
        app.update();
    }
    let (angle, _) = app
        .world()
        .resource::<Physics>()
        .hinge(robot, "arm")
        .unwrap();
    assert!(
        angle.to_degrees().abs() < 0.05,
        "crept by {} degrees",
        angle.to_degrees()
    );
}

#[test]
fn runs_are_deterministic() {
    let shape = cube(0.5);
    assert_eq!(drop_box(shape.clone(), 3), drop_box(shape, 3));
}

const CASTER: &str = r#"(
    id: "caster", name: "ball caster", manufacturer: "test", datasheet: "-", mass_kg: 0.03,
    size_m: (0.025, 0.02, 0.025), material: "abs",
    model: BallCaster(ball_diameter_m: 0.019, height_m: 0.021, ball_material: "steel"),
)"#;

#[test]
fn plate_rests_on_ball_casters_at_their_height() {
    let mut catalog = PartCatalog::default();
    catalog.add_part_ron("caster", CASTER).unwrap();
    for (id, density) in [("abs", 1050.0), ("steel", 7850.0)] {
        catalog.materials.insert(
            id.into(),
            MaterialSpec {
                id: id.into(),
                density_kg_m3: density,
                ..concrete()
            },
        );
    }
    let spec = &catalog.parts["caster"];
    let mut app = headless_app(0);
    app.add_plugins(ArenaPlugin::default());
    let mut plate = BodyDef::new("plate", JointDef::Free).at(Transform::from_xyz(0.0, 0.05, 0.0));
    plate.geoms.push(GeomDef::new(
        "plate",
        Shape::Box(Vec3::new(0.2, 0.004, 0.2)),
        0.2,
        catalog.materials["abs"].clone(),
    ));
    for (i, (x, z)) in [(0.08, 0.08), (-0.08, 0.08), (0.0, -0.08)]
        .into_iter()
        .enumerate()
    {
        let caster = ball_caster(&format!("caster {i}"), spec, &catalog.materials, 0.003).unwrap();
        plate
            .children
            .push(caster.at(Transform::from_xyz(x, -0.002, z)));
    }
    let entity = app.world_mut().spawn(BodyTree(plate)).id();
    app.finish();
    app.cleanup();
    for _ in 0..120 {
        app.update();
    }
    let pose = app.world().get::<Transform>(entity).unwrap();
    // Plate bottom = caster height + spacer.
    let bottom = pose.translation.y - 0.002;
    assert!((bottom - 0.024).abs() < 0.001, "plate bottom at {bottom} m");
    assert!(pose.up().y > 0.9999, "plate should be level");
}

const OMNI: &str = r#"(
    id: "omni", name: "omni wheel", manufacturer: "test", datasheet: "-", mass_kg: 0.2,
    size_m: (0.1, 0.04, 0.1), material: "abs",
    model: OmniWheel(diameter_m: 0.1, plates: 2, plate_spacing_m: 0.019, rollers_per_plate: 6,
        roller_length_m: 0.029, roller_diameter_m: 0.02, roller_mass_kg: 0.008, roller_material: "rubber"),
)"#;

#[test]
fn an_omni_wheel_that_stands_still_rolls_along_its_axle() {
    let mut catalog = PartCatalog::default();
    catalog.add_part_ron("omni", OMNI).unwrap();
    for id in ["abs", "rubber"] {
        catalog.materials.insert(id.into(), concrete());
    }
    let slides = |by_mps: Vec3| {
        let mut app = headless_app(0);
        app.add_plugins(ArenaPlugin::default());
        let mut cart =
            BodyDef::new("cart", JointDef::Free).at(Transform::from_xyz(0.0, 0.051, 0.0));
        for (i, (x, z)) in [(0.1, 0.1), (-0.1, 0.1), (0.0, -0.1)].iter().enumerate() {
            let across =
                Transform::from_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2));
            let name = format!("wheel {i}");
            let (geoms, rollers) =
                omni_wheel(&name, &catalog.parts["omni"], &catalog.materials).unwrap();
            let mut wheel =
                BodyDef::new(name, JointDef::Fixed).at(Transform::from_xyz(*x, 0.0, *z) * across);
            wheel.geoms = geoms;
            wheel.children = rollers;
            cart.children.push(wheel);
        }
        assert!((cart.total_mass() - 0.6).abs() < 1e-4);
        let cart = app.world_mut().spawn(BodyTree(cart)).id();
        app.finish();
        app.cleanup();
        for _ in 0..30 {
            app.update();
        }
        let place = |app: &App| app.world().get::<Transform>(cart).unwrap().translation;
        let start = place(&app);
        app.world_mut()
            .resource_mut::<Physics>()
            .shove(cart, by_mps);
        for _ in 0..60 {
            app.update();
        }
        place(&app).distance(start)
    };
    let (along, across) = (slides(Vec3::X * 0.5), slides(Vec3::Z * 0.5));
    assert!(along > 0.4 && across < 0.05, "{along} m, {across} m");
}

#[test]
fn a_shove_wakes_what_sleeps() {
    let slides = |wait: usize, sleeps: bool| {
        let mut app = outdoors(Weather::default());
        let size = Vec3::splat(0.2);
        let resting = spawn_box(&mut app, size, 1.0, 0.7, Vec3::Y * 0.1);
        for _ in 0..wait {
            app.update();
        }
        let mut physics = app.world_mut().resource_mut::<Physics>();
        assert_eq!(physics.asleep(resting), sleeps);
        physics.shove(resting, Vec3::X);
        for _ in 0..30 {
            app.update();
        }
        app.world().get::<Transform>(resting).unwrap().translation.x
    };
    let (awake, asleep) = (slides(1, false), slides(120, true));
    assert!(asleep > 0.03 && (awake - asleep).abs() < 1e-3);
}

#[test]
fn a_push_moves_and_turns_a_body_for_one_update() {
    let mut app = outdoors(Weather::default());
    let falling = spawn_box(&mut app, Vec3::splat(0.2), 2.0, 0.7, Vec3::Y * 5.0);
    app.update();
    let center = app.world().get::<Transform>(falling).unwrap().translation;
    let act = |app: &mut App, act: &dyn Fn(&mut Physics)| {
        act(&mut app.world_mut().resource_mut::<Physics>());
        app.update();
        app.update();
        let physics = app.world().resource::<Physics>();
        physics.body_velocity(falling).unwrap()
    };
    // For 1/60 s: v = F·t / m, and about the center of mass ω = r·F·t / (m·a²/6).
    let (velocity, spin) = act(&mut app, &|physics| {
        physics.push(falling, Vec3::X * 10.0, center + Vec3::Z * 0.1);
    });
    assert!((velocity.x - 0.0833).abs() < 0.001, "{velocity}");
    assert!(spin.distance(Vec3::Y * 1.25) < 0.01, "{spin}");
    let (_, spin) = act(&mut app, &|physics| {
        physics.twist(falling, Vec3::NEG_Y * 0.4);
        physics.twist(falling, Vec3::NEG_Y * 0.6);
    });
    assert!(spin.length() < 0.01, "{spin}");
}

#[test]
fn a_push_at_the_center_of_mass_of_a_body_just_spawned_doesnt_turn_it() {
    let mut app = outdoors(Weather::default());
    let mut bar = BodyDef::new("bar", JointDef::Free).at(Transform::from_xyz(0.0, 5.0, 0.0));
    let mut weight = GeomDef::new("weight", Shape::Box(Vec3::splat(0.2)), 2.0, concrete());
    weight.pose.translation.x = 0.3;
    bar.geoms.push(weight);
    let bar = app.world_mut().spawn(BodyTree(bar)).id();
    let mut physics = app.world_mut().resource_mut::<Physics>();
    physics.push(bar, Vec3::Z * 10.0, Vec3::new(0.3, 5.0, 0.0));
    app.update();
    app.update();
    let (velocity, spin) = app
        .world()
        .resource::<Physics>()
        .body_velocity(bar)
        .unwrap();
    assert!((velocity.z - 0.0833).abs() < 0.001, "{velocity}");
    assert!(spin.length() < 0.01, "{spin}");
}

#[test]
fn a_push_adds_to_the_wind() {
    let blown = |pushed: bool| {
        let mut app = outdoors(wind(10.0));
        let falling = spawn_box(&mut app, Vec3::splat(0.2), 2.0, 0.7, Vec3::Y * 5.0);
        app.update();
        if pushed {
            let center = app.world().get::<Transform>(falling).unwrap().translation;
            let mut physics = app.world_mut().resource_mut::<Physics>();
            physics.push(falling, Vec3::Z * 10.0, center);
        }
        app.update();
        app.update();
        let physics = app.world().resource::<Physics>();
        physics.body_velocity(falling).unwrap().0
    };
    let (alone, pushed) = (blown(false), blown(true));
    assert!(alone.x > 0.01, "{alone}");
    assert!((pushed.x - alone.x).abs() < 1e-4, "{pushed} {alone}");
    assert!((pushed.z - 0.0833).abs() < 0.001, "{pushed}");
}

#[test]
fn a_push_wakes_what_sleeps_and_opens_doors() {
    let mut app = outdoors(Weather::default());
    let resting = spawn_box(&mut app, Vec3::splat(0.2), 1.0, 0.7, Vec3::Y * 0.1);
    let mut post = BodyDef::new("post", JointDef::Fixed).at(Transform::from_xyz(3.0, 1.0, 0.0));
    let mut door = BodyDef::new("door", JointDef::hinge(Vec3::Y));
    let mut leaf = GeomDef::new(
        "leaf",
        Shape::Box(Vec3::new(0.8, 1.0, 0.04)),
        10.0,
        concrete(),
    );
    leaf.pose.translation.x = 0.4;
    door.geoms.push(leaf);
    post.children.push(door);
    let post = app.world_mut().spawn(BodyTree(post)).id();
    for _ in 0..120 {
        app.update();
    }
    let door = app.world().get::<TreeBodies>(post).unwrap().0["door"];
    let physics = app.world().resource::<Physics>();
    assert!(physics.asleep(resting) && physics.asleep(door));
    for _ in 0..30 {
        let mut physics = app.world_mut().resource_mut::<Physics>();
        physics.push(resting, Vec3::X * 10.0, Vec3::Y * 0.1);
        physics.push(door, Vec3::NEG_Z * 5.0, Vec3::new(3.8, 1.0, 0.0));
        app.update();
    }
    let moved = app.world().get::<Transform>(resting).unwrap().translation.x;
    assert!(moved > 0.1, "{moved} m");
    let (open, _) = app
        .world()
        .resource::<Physics>()
        .hinge(post, "door")
        .unwrap();
    assert!(open > 0.1, "{open} rad");
}

#[test]
fn a_dropped_ball_does_not_sink_into_the_floor() {
    let mut app = outdoors(Weather::default());
    let mut ball = BodyDef::new("ball", JointDef::Free).at(Transform::from_xyz(0.0, 1.0, 0.0));
    let shape = Shape::Sphere(0.037);
    ball.geoms
        .push(GeomDef::new("ball", shape, 0.145, concrete()));
    app.world_mut().spawn(BodyTree(ball));
    app.finish();
    app.cleanup();
    let mut deepest = Vec::new();
    for _ in 0..90 {
        app.update();
        let overlaps = app.world_mut().resource_mut::<Physics>().overlaps(0.0);
        deepest.push(overlaps.iter().map(|o| o.2).fold(0.0, f64::max));
    }
    // It lands at 4.4 m/s after 0.45 s. With MuJoCo's default contact it went 30 mm in.
    let landing = deepest.iter().copied().fold(0.0, f64::max);
    assert!(landing < 0.005, "{:.1} mm in as it lands", landing * 1e3);
    let resting = deepest[60..].iter().copied().fold(0.0, f64::max);
    assert!(resting < 0.0005, "{:.2} mm in at rest", resting * 1e3);
}

fn material(id: &str, restitution: f32) -> MaterialSpec {
    MaterialSpec {
        id: id.into(),
        restitution,
        ..concrete()
    }
}

/// Drops a ball from `drop_m` onto a floor, with [`Imperfections::bounce`] as asked. Returns how high it came back up
/// after the first bounce, the deepest it went into the floor, and the deepest in its last half second.
fn bounce(floor: MaterialSpec, ball: MaterialSpec, drop_m: f32, on: bool) -> (f32, f64, f64) {
    let mut app = outdoors(Weather::default());
    app.insert_resource(Imperfections {
        bounce: on,
        ..default()
    });
    let floor = GeomDef::new("floor", Shape::Box(Vec3::new(4.0, 0.1, 4.0)), 0.0, floor);
    let pose = Transform::from_xyz(0.0, 0.05, 0.0);
    app.world_mut().spawn((StaticGeom(floor), pose));
    let radius = 0.037;
    let start = Transform::from_xyz(0.0, 0.1 + radius + drop_m, 0.0);
    let mut body = BodyDef::new("ball", JointDef::Free).at(start);
    body.geoms
        .push(GeomDef::new("ball", Shape::Sphere(radius), 0.145, ball));
    let entity = app.world_mut().spawn(BodyTree(body)).id();
    app.finish();
    app.cleanup();
    let (mut fell, mut highest) = (false, 0.0f32);
    let mut deepest = Vec::new();
    for _ in 0..(2.5 * TIMESTEP_HZ) as usize {
        app.update();
        let height = app.world().get::<Transform>(entity).unwrap().translation.y - 0.1 - radius;
        let rising = app
            .world()
            .resource::<Physics>()
            .body_velocity(entity)
            .unwrap()
            .0
            .y
            > 0.0;
        fell |= rising;
        if fell {
            highest = highest.max(height);
        }
        let overlaps = app.world_mut().resource_mut::<Physics>().overlaps(0.0);
        deepest.push(overlaps.iter().map(|o| o.2).fold(0.0, f64::max));
    }
    let most = |d: &[f64]| d.iter().copied().fold(0.0, f64::max);
    let last = deepest.len() - (0.5 * TIMESTEP_HZ) as usize;
    (highest, most(&deepest), most(&deepest[last..]))
}

#[test]
fn things_bounce_as_their_materials_say() {
    // A ball and a floor of the same material, and a steel ball on concrete, which mixes the two.
    let cases = [
        (material("concrete", 0.2), material("concrete", 0.2)),
        (material("steel", 0.4), material("steel", 0.4)),
        (material("rubber", 0.5), material("rubber", 0.5)),
        (material("concrete", 0.2), material("steel", 0.4)),
    ];
    for (floor, ball) in cases {
        let e = engine::imperfect::mixed_restitution(floor.restitution, ball.restitution) as f32;
        let (up, ..) = bounce(floor.clone(), ball.clone(), 0.5, true);
        let got = up / 0.5;
        assert!(
            (got / (e * e) - 1.0).abs() < 0.25,
            "{} on {}: back up by {got:.3} of the drop, e² is {:.3}",
            ball.id,
            floor.id,
            e * e
        );
        // Without bounce, every contact is as a damped spring with ζ = 1.
        let (still, ..) = bounce(floor.clone(), ball, 0.5, false);
        let least = engine::imperfect::restitution(1.0).powi(2) as f32;
        assert!(still / 0.5 < 1.25 * least, "without bounce {still} m");
    }
}

#[test]
fn bounce_doesnt_push_things_further_into_each_other() {
    let rubber = material("rubber", 0.5);
    let (_, _, resting_off) = bounce(concrete(), rubber.clone(), 1.0, false);
    let (_, landing, resting) = bounce(concrete(), rubber, 1.0, true);
    // As `a_dropped_ball_does_not_sink_into_the_floor`, while it bounces; at rest no deeper than without.
    assert!(landing < 0.005, "{:.1} mm in as it lands", landing * 1e3);
    assert!(
        resting <= resting_off * 1.01,
        "{:.3} mm with bounce, {:.3} mm without",
        resting * 1e3,
        resting_off * 1e3
    );
}

#[test]
fn nothing_in_an_arena_passes_through_anything() {
    for seed in 0..20 {
        let mut app = headless_app(seed);
        app.add_plugins(ArenaPlugin::default());
        app.finish();
        app.cleanup();
        app.update();
        let found = app.world_mut().resource_mut::<Physics>().penetrations(1e-4);
        assert!(found.is_empty(), "seed {seed}: {found:?}");
    }
}

#[test]
fn nothing_on_uneven_ground_passes_through_anything() {
    for seed in 0..10 {
        let mut app = headless_app(seed);
        let config = ArenaConfig {
            terrain: Some(TerrainConfig::rough(1.0)),
            ..default()
        };
        app.add_plugins(ArenaPlugin { config });
        app.finish();
        app.cleanup();
        app.update();
        let found = app.world_mut().resource_mut::<Physics>().penetrations(1e-4);
        assert!(found.is_empty(), "seed {seed}: {found:?}");
    }
}

#[test]
fn a_generator_finds_what_it_put_inside_something_else() {
    let mut world = World::new();
    let floor = GeomDef::new(
        "floor",
        Shape::Box(Vec3::new(2.0, 0.2, 2.0)),
        0.0,
        concrete(),
    );
    world.spawn((StaticGeom(floor), Transform::from_xyz(0.0, -0.1, 0.0)));
    let crate_at = |x: f32, y: f32| {
        let mut body = BodyDef::new("crate", JointDef::Free).at(Transform::from_xyz(x, y, 0.0));
        let shape = Shape::Box(Vec3::splat(0.2));
        body.geoms.push(GeomDef::new("box", shape, 1.0, concrete()));
        BodyTree(body)
    };
    world.spawn(crate_at(0.0, 0.1));
    assert!(start_penetrations(&mut world, 1e-4).is_empty());
    world.spawn(crate_at(0.5, 0.097));
    let found = start_penetrations(&mut world, 1e-4);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!((found[0].2 - 0.003).abs() < 1e-4, "{found:?}");
}

/// Ground that rolls by 8 cm, 4 m across.
fn rolling_ground() -> Heightfield {
    let (points, cell) = (41, 0.1);
    let heights = (0..points * points)
        .map(|i| {
            let (x, z) = ((i % points) as f32 * cell, (i / points) as f32 * cell);
            0.04 * (2.0 * x).sin() * (1.5 * z).cos()
        })
        .collect();
    Heightfield::new(points, points, cell, heights, Color::WHITE).unwrap()
}

#[test]
fn a_box_rests_on_uneven_ground_at_its_height() {
    let mut app = headless_app(0);
    let field = Arc::new(rolling_ground());
    app.world_mut().spawn((
        Floor,
        StaticGeom(GeomDef::new(
            "ground",
            Shape::Heightfield(field.clone()),
            0.0,
            concrete(),
        )),
        Transform::from_xyz(0.0, 0.3, 0.0),
    ));
    let side = 0.02;
    let mut boxes = Vec::new();
    for i in 0..5 {
        for j in 0..5 {
            let at = Vec2::new(i as f32 * 0.7 - 1.4, j as f32 * 0.7 - 1.4);
            let y = 0.3 + field.height_at(at) + side / 2.0 + 0.002;
            let pose = Transform::from_xyz(at.x, y, at.y);
            let mut body = BodyDef::new("box", JointDef::Free).at(pose);
            let shape = Shape::Box(Vec3::splat(side));
            body.geoms
                .push(GeomDef::new("box", shape, 0.01, concrete()));
            boxes.push(app.world_mut().spawn(BodyTree(body)).id());
        }
    }
    app.finish();
    app.cleanup();
    for _ in 0..60 {
        app.update();
    }
    for entity in boxes {
        let pose = app.world().get::<Transform>(entity).unwrap();
        let bottom = pose.transform_point(Vec3::new(0.0, -side / 2.0, 0.0));
        let ground = 0.3 + field.height_at(bottom.xz());
        assert!(
            (bottom.y - ground).abs() < 0.001,
            "{bottom}: ground at {ground}"
        );
    }
    let found = app.world_mut().resource_mut::<Physics>().overlaps(0.001);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn what_is_inside_uneven_ground_is_found() {
    let mut app = headless_app(0);
    let field = Arc::new(rolling_ground());
    app.world_mut().spawn((
        StaticGeom(GeomDef::new(
            "ground",
            Shape::Heightfield(field.clone()),
            0.0,
            concrete(),
        )),
        Transform::IDENTITY,
    ));
    let sunk = Vec3::new(0.4, field.height_at(Vec2::new(0.4, 0.0)), 0.0);
    app.world_mut().spawn((
        StaticGeom(GeomDef::new(
            "post",
            Shape::Box(Vec3::splat(0.1)),
            0.0,
            concrete(),
        )),
        Transform::from_translation(sunk),
    ));
    app.finish();
    app.cleanup();
    app.update();
    let found = app
        .world_mut()
        .resource_mut::<Physics>()
        .penetrations(0.001);
    assert!(
        found
            .iter()
            .any(|f| f.0.contains("post") || f.1.contains("post")),
        "{found:?}"
    );
}
