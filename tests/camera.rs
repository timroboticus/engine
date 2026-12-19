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
    assert!(text.contains("eye.CSI is not connected to a computer's camera port"));
    assert!(text.contains("eye.3V3 is not powered"));
}
