use bevy::prelude::*;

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

/// Renders [`ShapeVisual`]s with lighting and a chase camera. Needs `DefaultPlugins`.
pub struct ViewerPlugin;

impl Plugin for ViewerPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(ClearColor(Color::srgb(0.55, 0.7, 0.85)))
            .add_systems(Startup, setup_scene)
            .add_systems(Update, (add_meshes, follow_target));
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

fn follow_target(
    time: Res<Time>,
    target: Query<&Transform, (With<CameraTarget>, Without<ViewerCamera>)>,
    mut camera: Query<&mut Transform, With<ViewerCamera>>,
) {
    let (Ok(target), Ok(mut camera)) = (target.single(), camera.single_mut()) else {
        return;
    };
    let back = -target.forward().with_y(0.0).normalize_or(Vec3::NEG_Z);
    let desired = target.translation + back * 4.0 + Vec3::Y * 2.5;
    let blend = 1.0 - (-4.0 * time.delta_secs()).exp();
    camera.translation = camera.translation.lerp(desired, blend);
    camera.look_at(target.translation, Vec3::Y);
}
