use bevy::prelude::*;

use crate::catalog::Model;
use crate::circuit::Circuit;
use crate::wheel::Wheels;

#[derive(Clone, Copy, Debug)]
pub enum VisualShape {
    Cuboid(Vec3),
    /// Along the local Y axis, like `Collider::cylinder`.
    Cylinder {
        radius: f32,
        height: f32,
    },
    Sphere(f32),
}

/// How an entity looks. Headless apps ignore it; [`ViewerPlugin`] turns it into a mesh.
#[derive(Component, Clone, Debug)]
pub struct ShapeVisual {
    pub shape: VisualShape,
    pub color: Color,
}

impl ShapeVisual {
    pub fn new(shape: VisualShape, color: Color) -> Self {
        Self { shape, color }
    }
}

/// The viewer camera follows the entity with this marker.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct CameraTarget;

/// Optional on the [`CameraTarget`]: where the chase camera sits, behind and above it.
#[derive(Component, Clone, Copy, Debug)]
pub struct ChaseCamera {
    pub distance_m: f32,
    pub height_m: f32,
}

impl Default for ChaseCamera {
    fn default() -> Self {
        Self {
            distance_m: 4.0,
            height_m: 2.5,
        }
    }
}

/// Renders [`ShapeVisual`]s with lighting and a chase camera. Needs `DefaultPlugins`.
pub struct ViewerPlugin;

impl Plugin for ViewerPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(ClearColor(Color::srgb(0.55, 0.7, 0.85)))
            .add_systems(Startup, setup_scene)
            .add_systems(
                Update,
                (
                    add_meshes,
                    follow_target,
                    draw_sensor_rays,
                    update_hud,
                    spin_wheel_visuals,
                ),
            );
    }
}

#[derive(Component)]
struct ViewerCamera;

fn setup_scene(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        ViewerCamera,
        Transform::from_xyz(0.0, 14.0, 14.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(8.0, 20.0, 6.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        Hud,
        Text::new(""),
        TextFont {
            font_size: FontSize::Px(15.0),
            ..default()
        },
        TextColor(Color::WHITE),
        BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.55)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(8.0),
            left: Val::Px(8.0),
            padding: UiRect::all(Val::Px(8.0)),
            ..default()
        },
    ));
    commands.insert_resource(GlobalAmbientLight {
        brightness: 400.0,
        ..default()
    });
}

fn add_meshes(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    visuals: Query<(Entity, &ShapeVisual), Added<ShapeVisual>>,
) {
    for (entity, visual) in &visuals {
        let mesh = match visual.shape {
            VisualShape::Cuboid(size) => meshes.add(Cuboid::from_size(size)),
            VisualShape::Cylinder { radius, height } => meshes.add(Cylinder::new(radius, height)),
            VisualShape::Sphere(radius) => meshes.add(Sphere::new(radius)),
        };
        commands
            .entity(entity)
            .insert((Mesh3d(mesh), MeshMaterial3d(materials.add(visual.color))));
    }
}

#[allow(clippy::type_complexity)]
fn follow_target(
    time: Res<Time>,
    target: Query<(&Transform, Option<&ChaseCamera>), (With<CameraTarget>, Without<ViewerCamera>)>,
    mut camera: Query<&mut Transform, With<ViewerCamera>>,
) {
    let (Ok((target, chase)), Ok(mut camera)) = (target.single(), camera.single_mut()) else {
        return;
    };
    let chase = chase.copied().unwrap_or_default();
    let back = -target.forward().with_y(0.0).normalize_or(Vec3::NEG_Z);
    let desired = target.translation + back * chase.distance_m + Vec3::Y * chase.height_m;
    let blend = 1.0 - (-4.0 * time.delta_secs()).exp();
    camera.translation = camera.translation.lerp(desired, blend);
    camera.look_at(target.translation, Vec3::Y);
}

#[derive(Component)]
struct Hud;

fn draw_sensor_rays(circuits: Query<&Circuit>, mut gizmos: Gizmos) {
    for circuit in &circuits {
        for rays in circuit.state.rays.values() {
            for &(from, to, hit) in rays {
                let color = if hit {
                    Color::srgba(1.0, 0.3, 0.2, 0.8)
                } else {
                    Color::srgba(0.3, 1.0, 0.4, 0.25)
                };
                gizmos.line(from, to, color);
            }
        }
    }
}

/// Telemetry of the robot the camera follows.
fn update_hud(circuits: Query<&Circuit, With<CameraTarget>>, mut hud: Query<&mut Text, With<Hud>>) {
    let (Ok(circuit), Ok(mut text)) = (circuits.single(), hud.single_mut()) else {
        return;
    };
    let state = &circuit.state;
    let mut lines = vec![format!("t = {:.1} s", state.time_s)];
    for (i, (name, spec)) in circuit.netlist.parts.iter().enumerate() {
        let power = if state.powered[i] { "on " } else { "OFF" };
        let detail = match &spec.model {
            Model::Battery { .. } => format!(
                "{:.2} V  {:.2} A  {:.1}%",
                state.battery_voltage_v.get(&i).unwrap_or(&0.0),
                state.battery_current_a.get(&i).unwrap_or(&0.0),
                100.0 * state.battery_soc.get(&i).unwrap_or(&0.0)
            ),
            Model::RangeSensor { .. } => match state.ranges_m.get(&i).copied().flatten() {
                Some(d) => format!("{d:.3} m"),
                None => "-".into(),
            },
            Model::Imu { .. } => state.imus.get(&i).map_or("-".into(), |r| {
                format!(
                    "acc {:5.2} {:5.2} {:5.2}  gyro z {:5.2}",
                    r.accel_mps2.x, r.accel_mps2.y, r.accel_mps2.z, r.gyro_rad_s.y
                )
            }),
            Model::Encoder { .. } => state
                .encoder_counts
                .get(&i)
                .map_or("-".into(), |c| format!("{c} counts")),
            Model::DcMotor { .. } => state.motors.get(&i).map_or("-".into(), |m| {
                format!(
                    "{:5.2} V  {:5.2} A  {:6.1} rpm",
                    m.voltage_v,
                    m.current_a,
                    m.speed_rad_s * 60.0 / std::f32::consts::TAU
                )
            }),
            _ => String::new(),
        };
        lines.push(format!("{power} {name:<12} {detail}"));
    }
    text.0 = lines.join("\n");
}

/// On a child of a body with [`Wheels`]: placed at wheel `index` and turned with it. The child's
/// own children (tire, spokes) are modelled with the spin axis along local Y.
#[derive(Component, Clone, Copy, Debug)]
pub struct WheelVisual {
    pub index: usize,
}

fn spin_wheel_visuals(
    bodies: Query<&Wheels>,
    mut visuals: Query<(&WheelVisual, &ChildOf, &mut Transform)>,
) {
    for (visual, child_of, mut transform) in &mut visuals {
        let Some(wheel) = bodies
            .get(child_of.parent())
            .ok()
            .and_then(|w| w.wheels.get(visual.index))
        else {
            continue;
        };
        let upright = Quat::from_rotation_arc(Vec3::Y, wheel.axis);
        *transform = Transform::from_translation(wheel.center)
            .with_rotation(Quat::from_axis_angle(wheel.axis, wheel.angle_rad) * upright);
    }
}
