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
    }
}

/// Drops a tumbling box; returns its final pose.
fn drop_box(seed: u64) -> Transform {
    let mut app = headless_app(seed);
    app.add_plugins(ArenaPlugin::default());
    let mut body = BodyDef::new("box", JointDef::Free).at(Transform::from_xyz(0.0, 1.0, 0.0)
        .with_rotation(Quat::from_euler(EulerRot::XYZ, 0.4, 0.2, 0.1)));
    body.geoms.push(GeomDef::new(
        "box",
        Shape::Box(Vec3::splat(0.5)),
        2.0,
        concrete(),
    ));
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
    let y = drop_box(0).translation.y;
    assert!(
        (y - 0.25).abs() < 0.005,
        "box should rest on the floor, y = {y}"
    );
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
fn runs_are_deterministic() {
    assert_eq!(drop_box(3), drop_box(3));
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
