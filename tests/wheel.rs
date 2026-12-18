use avian3d::prelude::*;
use bevy::prelude::*;
use engine::prelude::*;

/// A 0.3 kg body on two 9 g wheels and a caster: a realistic small rover.
fn spawn(app: &mut App) -> Entity {
    let world = app.world_mut();
    let chassis = world
        .spawn((
            RigidBody::Dynamic,
            Collider::cuboid(0.10, 0.01, 0.15),
            Mass(0.3),
            Transform::from_xyz(0.0, 0.04, 0.0),
        ))
        .id();
    let mut wheels = Vec::new();
    for side in [-1.0, 1.0] {
        let center = Vec3::new(0.0625 * side, -0.012, 0.035);
        let collider = world
            .spawn((
                Collider::sphere(0.03),
                Friction::new(0.0).with_combine_rule(CoefficientCombine::Min),
                Transform::from_translation(center),
                ChildOf(chassis),
            ))
            .id();
        wheels.push(Wheel::new(
            collider,
            center,
            Vec3::X * side,
            0.03,
            0.9,
            1e-4,
        ));
    }
    world.spawn((
        Collider::sphere(0.005),
        Friction::new(0.0).with_combine_rule(CoefficientCombine::Min),
        Transform::from_xyz(0.0, -0.037, -0.06),
        ChildOf(chassis),
    ));
    world.entity_mut(chassis).insert(Wheels::new(wheels));
    chassis
}

/// Returns the final pose and the share of the body's weight the wheels carry.
fn run(torque: [f32; 2], seconds: f32) -> (Transform, f32) {
    let mut app = headless_app(0);
    app.add_plugins(ArenaPlugin {
        config: ArenaConfig {
            obstacle_count: 0,
            ..default()
        },
    });
    let robot = spawn(&mut app);
    app.finish();
    app.cleanup();
    for _ in 0..(seconds * TIMESTEP_HZ as f32) as usize {
        let mut wheels = app.world_mut().get_mut::<Wheels>(robot).unwrap();
        for (wheel, t) in wheels.wheels.iter_mut().zip(torque) {
            wheel.drive_torque_nm = t;
        }
        app.update();
    }
    let world = app.world();
    let wheel_load = world
        .get::<Wheels>(robot)
        .unwrap()
        .wheels
        .iter()
        .map(|w| w.load_n)
        .sum::<f32>();
    let weight = world.get::<ComputedMass>(robot).unwrap().value() * 9.81;
    let pose = Transform::from_translation(world.get::<Position>(robot).unwrap().0)
        .with_rotation(world.get::<Rotation>(robot).unwrap().0);
    (pose, wheel_load / weight)
}

#[test]
fn idle_body_stays_put() {
    let (pose, wheel_share) = run([0.0, 0.0], 3.0);
    // The wheels carry most of the weight, the caster the rest.
    assert!(
        wheel_share > 0.5 && wheel_share < 1.0,
        "wheels carry {wheel_share}"
    );
    assert!(
        pose.translation.xz().length() < 0.005,
        "drifted to {}",
        pose.translation
    );
}

#[test]
fn equal_torque_drives_straight() {
    // Spin is right-handed about each wheel's axis: left (-X) positive and right (+X) negative
    // both roll toward -Z.
    let (pose, _) = run([0.002, -0.002], 2.0);
    assert!(pose.translation.z < -0.3, "at {}", pose.translation);
    assert!(
        pose.translation.x.abs() < 0.05,
        "veered to {}",
        pose.translation
    );
    assert!(pose.up().y > 0.95);
}

#[test]
fn opposite_torque_turns_in_place() {
    let (pose, _) = run([0.002, 0.002], 1.0);
    let yaw = pose.rotation.to_euler(EulerRot::YXZ).0;
    assert!(yaw.abs() > 0.5, "yaw {yaw}");
    assert!(
        pose.translation.xz().length() < 0.05,
        "moved to {}",
        pose.translation
    );
}
