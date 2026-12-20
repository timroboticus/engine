//! A camera as part of a robot. Needs a GPU; a software one will do.

mod parts;

use engine::bevy::prelude::*;
use engine::prelude::*;

fn lit_arena(world: &mut World, seed: u64) {
    let config = ArenaConfig {
        size: 4.0,
        obstacle_count: 5,
        obstacle_max_size: 0.5,
        spawn_clearance: 0.6,
        lighting: Some(LightingConfig::default()),
        ..default()
    };
    let layout = ArenaLayout::generate(seed, &config).unwrap();
    let lighting = Lighting::generate(seed, config.size, 5, config.lighting.as_ref().unwrap());
    layout.spawn_lit(&mut world.commands(), &config, Some(&lighting));
    let format = PictureFormat {
        width: 64,
        height: 36,
        rate_hz: 20.0,
        samples: 4,
    };
    let pose = Transform::from_xyz(0.0, 0.5, 0.0);
    world.spawn((
        parts::rig(pose, JointDef::Free),
        parts::circuit(format, true),
    ));
    world.flush();
}

fn film(app: &mut App, updates: usize) -> Picture {
    for _ in 0..updates {
        app.update();
    }
    let world = app.world_mut();
    let circuit = world.query::<&Circuit>().single(world).unwrap();
    let camera = &circuit.state.cameras[&parts::CAMERA_PART];
    (**camera.picture.as_ref().unwrap()).clone()
}

fn fresh_app(seed: u64) -> App {
    let mut app = headless_app(seed);
    app.add_plugins(CameraPlugin::default());
    lit_arena(app.world_mut(), seed);
    app.finish();
    app.cleanup();
    app
}

#[test]
fn pictures_repeat_in_fresh_and_reused_worlds() {
    let mut app = fresh_app(1);
    film(&mut app, 20);
    let world = app.world_mut();
    let old: Vec<Entity> = world
        .query_filtered::<Entity, Or<(With<StaticGeom>, With<Lamp>, With<BodyTree>)>>()
        .iter(world)
        .collect();
    for entity in old {
        world.despawn(entity);
    }
    reseed(world, 2);
    lit_arena(world, 2);
    // The camera's clock starts again with the robot.
    let reused = film(&mut app, 20);
    let fresh = film(&mut fresh_app(2), 20);
    assert_eq!(reused.settings, fresh.settings);
    assert!(reused.rgb == fresh.rgb, "pictures differ");
}

#[test]
fn a_depth_camera_measures_along_its_axis() {
    let mut app = headless_app(0);
    let world = app.world_mut();
    let abs = parts::abs();
    let wall = GeomDef::new("wall", Shape::Box(Vec3::new(9.0, 9.0, 0.2)), 0.0, abs);
    world.spawn((StaticGeom(wall), Transform::from_xyz(0.0, 0.0, -2.1)));
    let mut circuit = parts::circuit(PictureFormat::default(), true);
    circuit.set_filming(false);
    circuit.set_depth_format(DepthFormat {
        width: 5,
        height: 3,
        rate_hz: 10.0,
    });
    // Turned so far to the right that its right half sees the wall beyond its range.
    let pose = Transform::from_rotation(Quat::from_rotation_y(-0.6));
    world.spawn((parts::rig(pose, JointDef::Fixed), circuit));
    app.finish();
    app.cleanup();
    for _ in 0..20 {
        app.update();
    }
    let world = app.world_mut();
    let circuit = world.query::<&Circuit>().single(world).unwrap();
    let depth = circuit.state.cameras[&parts::CAMERA_PART]
        .depth
        .clone()
        .unwrap();
    let lens = pose * Transform::from_xyz(0.0, 0.0, -0.051);
    let wide = (87f32.to_radians() / 2.0).tan();
    for (column, measured) in depth.distances_m[5..10].iter().enumerate() {
        let ray = Vec3::new((column as f32 - 2.0) * 0.4 * wide, 0.0, -1.0);
        let along = (lens.translation.z + 2.0) / -(lens.rotation * ray).z;
        if along < 3.0 {
            assert!((measured - along).abs() < 1e-3, "{measured} m, not {along}");
        } else {
            assert!(measured.is_nan(), "{measured} m is beyond its range");
        }
    }
    let seen = depth.distances_m.iter().filter(|d| d.is_finite()).count();
    assert!((3..15).contains(&seen), "{seen}");
}

#[test]
fn a_camera_reads_tags_that_it_can_see() {
    let seen = |yaw: f32, hidden: bool| {
        let mut app = headless_app(0);
        let world = app.world_mut();
        let wall = GeomDef::new(
            "wall",
            Shape::Box(Vec3::new(1.0, 1.0, 0.1)),
            0.0,
            parts::abs(),
        );
        let z = if hidden { -1.0 } else { -3.0 };
        world.spawn((StaticGeom(wall), Transform::from_xyz(0.0, 0.0, z)));
        let mut circuit = parts::circuit(PictureFormat::default(), true);
        circuit.set_filming(false);
        let tag = Tag {
            id: 7,
            size_m: 0.16,
            pose: Transform::from_xyz(0.2, 0.0, -2.0),
        };
        circuit.look_for_tags(vec![tag], TagFormat::default());
        let pose = Transform::from_rotation(Quat::from_rotation_y(yaw));
        world.spawn((parts::rig(pose, JointDef::Fixed), circuit));
        app.finish();
        app.cleanup();
        for _ in 0..20 {
            app.update();
        }
        let world = app.world_mut();
        let circuit = world.query::<&Circuit>().single(world).unwrap();
        let state = &circuit.state.cameras[&parts::CAMERA_PART];
        state.tags.clone().unwrap().seen
    };
    let ahead = seen(0.0, false);
    assert_eq!(ahead[0].id, 7);
    let off = ahead[0].position_m - Vec3::new(0.2, 0.0, -1.949);
    assert!(off.length() < 0.05, "{off}");
    assert!(seen(0.0, true).is_empty(), "behind a wall");
    assert!(seen(1.0, false).is_empty(), "out of the picture");
}

#[test]
fn a_camera_needs_a_computer() {
    let mut catalog = PartCatalog::default();
    catalog
        .add_part_ron("camera", include_str!("parts/camera.ron"))
        .unwrap();
    let assembly = Assembly {
        parts: vec![PartInstance {
            name: "eye".into(),
            part: "camera".into(),
        }],
        ..Default::default()
    };
    let (netlist, report) = Netlist::build(&assembly, &catalog);
    assert!(netlist.is_none());
    let text = report.to_string();
    assert!(text.contains("eye.CSI is not connected to a computer"));
    assert!(text.contains("eye.3V3 is not powered"));
}
