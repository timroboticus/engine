use engine::avian3d::prelude::*;
use engine::bevy::prelude::*;
use engine::prelude::*;

#[test]
fn box_falls_and_rests_on_floor() {
    let mut app = headless_app(0);
    app.add_plugins(ArenaPlugin::default());
    let body = app
        .world_mut()
        .spawn((
            RigidBody::Dynamic,
            Collider::cuboid(0.5, 0.5, 0.5),
            Transform::from_xyz(0.0, 3.0, 0.0),
        ))
        .id();
    app.finish();
    app.cleanup();
    for _ in 0..(3.0 * TIMESTEP_HZ) as usize {
        app.update();
    }
    let y = app.world().get::<Position>(body).unwrap().y;
    assert!(
        (y - 0.25).abs() < 0.02,
        "box should rest on the floor, y = {y}"
    );
}
