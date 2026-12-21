use engine::bevy::prelude::*;
use engine::prelude::*;

/// The angle at which a flap on a free hinge comes to rest, after it falls onto a plate of its parent.
fn rests_at(touches_parent: bool) -> f32 {
    let mut app = headless_app(0);
    let material = MaterialSpec {
        id: "plastic".into(),
        density_kg_m3: 1000.0,
        friction: 0.5,
        ..default()
    };
    let mut plate = GeomDef::new(
        "plate",
        Shape::Box(Vec3::new(0.2, 0.01, 0.2)),
        0.1,
        material.clone(),
    );
    plate.pose = Transform::from_xyz(0.1, -0.02, 0.0);
    plate.touches_parent = touches_parent;
    let mut flap = GeomDef::new(
        "flap",
        Shape::Box(Vec3::new(0.2, 0.01, 0.05)),
        0.05,
        material,
    );
    flap.pose = Transform::from_xyz(0.1, 0.0, 0.0);
    flap.touches_parent = touches_parent;
    let mut base = BodyDef::new("base", JointDef::Fixed).at(Transform::from_xyz(0.0, 0.5, 0.0));
    base.geoms.push(plate);
    let mut child = BodyDef::new("flap", JointDef::hinge(Vec3::Z));
    child.geoms.push(flap);
    base.children.push(child);
    let tree = app.world_mut().spawn(BodyTree(base)).id();
    app.finish();
    app.cleanup();
    for _ in 0..120 {
        app.update();
    }
    app.world()
        .resource::<Physics>()
        .hinge(tree, "flap")
        .unwrap()
        .0
}

#[test]
fn a_flap_rests_on_its_parent_only_if_both_say_so() {
    assert!(rests_at(true).abs() < 0.2, "{}", rests_at(true));
    assert!(rests_at(false) < -1.0, "{}", rests_at(false));
}
