use std::collections::HashMap;
use std::f32::consts::PI;

use bevy::asset::RenderAssetUsages;
use bevy::camera::{Exposure, visibility::RenderLayers};
use bevy::image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor};
use bevy::mesh::PrimitiveTopology;
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

use crate::assembly::DriveLink;
use crate::camera::{Picture, Preview};
use crate::catalog::Model;
use crate::circuit::Circuit;
use crate::light::{Lamp, Lighting, Room, Sky, blackbody_rgb};
use crate::mesh::{MeshAsset, Texture};
use crate::panels::{PanelColumn, PanelsPlugin};
use crate::scene::{GeomDef, Shape, Tiles};
use crate::weather::{Air, Weather};

/// How an entity looks. Headless apps ignore it; [`ViewerPlugin`] turns it into a mesh.
#[derive(Component, Clone, Debug)]
pub struct ShapeVisual {
    pub shape: Shape,
    pub color: Color,
    pub texture: Option<Tiles>,
}

impl ShapeVisual {
    pub fn new(shape: Shape, color: Color) -> Self {
        Self {
            shape,
            color,
            texture: None,
        }
    }

    pub(crate) fn of(geom: &GeomDef) -> Self {
        Self {
            shape: geom.shape.clone(),
            color: geom.color,
            texture: geom.texture.clone(),
        }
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
        app.add_plugins(PanelsPlugin)
            .insert_resource(ClearColor(Color::srgb(0.55, 0.7, 0.85)))
            .insert_resource(WhitePoint(5500.0))
            .init_resource::<HealthView>()
            .add_systems(Startup, setup_scene)
            .add_systems(
                Update,
                (
                    add_meshes,
                    crate::cloth::view::show_cloth,
                    follow_target,
                    draw_sensor_rays,
                    draw_wind,
                    show_dust,
                    update_hud,
                    light_up,
                    aim_headlights,
                    show_picture,
                    (choose_health, color_health).chain(),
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
        Sun,
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        lit(),
        Transform::default(),
    ));
    let column = Node {
        position_type: PositionType::Absolute,
        top: Val::Px(8.0),
        right: Val::Px(8.0),
        width: Val::Vw(22.0),
        flex_direction: FlexDirection::Column,
        row_gap: Val::Px(4.0),
        ..default()
    };
    commands.spawn((PanelColumn, column)).with_child((
        RobotPicture::default(),
        ImageNode::default(),
        Node {
            width: Val::Percent(100.0),
            display: Display::None,
            ..default()
        },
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
}

/// The room around an arena is on its own layer: lights see it, so it casts shadows, but the
/// camera doesn't, as it would hide the robot.
const ROOM_LAYER: RenderLayers = RenderLayers::layer(1);

fn lit() -> RenderLayers {
    RenderLayers::from_layers(&[0, 1])
}

#[derive(Component)]
struct Sun;

/// Colour temperature that the viewer shows as white, as eyes do after a while.
#[derive(Resource)]
struct WhitePoint(f32);

fn rgb(kelvin: f32, white: f32) -> Color {
    let c = blackbody_rgb(kelvin) / blackbody_rgb(white);
    let c = c / c.max_element();
    Color::linear_rgb(c.x, c.y, c.z)
}

/// Bevy's spot lights take the lumens of a lamp that shines equally in all directions.
fn spot_light(lamp: &Lamp, white: f32) -> SpotLight {
    SpotLight {
        color: rgb(lamp.color_temperature_k, white),
        intensity: lamp.peak_intensity_cd() * 4.0 * PI,
        range: 30.0,
        radius: lamp.radius_m,
        outer_angle: (0.75 * lamp.beam_deg.to_radians()).min(0.48 * PI),
        inner_angle: 0.2 * lamp.beam_deg.to_radians(),
        shadow_maps_enabled: true,
        ..default()
    }
}

/// Gives the viewer the light that the robots' cameras get. Light that bounces is even here, and
/// the darkest arenas are shown brighter than they are, to see anything at all.
#[allow(clippy::type_complexity)]
fn light_up(
    mut commands: Commands,
    sky: Res<Sky>,
    lighting: Option<Res<Lighting>>,
    lamps: Query<(Entity, Ref<Lamp>)>,
    mut white: ResMut<WhitePoint>,
    mut sun: Query<(&mut DirectionalLight, &mut Transform), With<Sun>>,
    camera: Query<Entity, With<ViewerCamera>>,
) {
    let new = || lamps.iter().filter(|(_, lamp)| lamp.is_added());
    if sky.sun_lux > 0.0 {
        white.0 = sky.sun_temperature_k;
    } else if new().next().is_some() {
        let sum: f32 = lamps.iter().map(|(_, l)| l.color_temperature_k).sum();
        white.0 = sum / lamps.iter().len() as f32;
    }
    let white = white.0;
    for (entity, lamp) in new() {
        commands
            .entity(entity)
            .insert((spot_light(&lamp, white), lit()));
    }
    if !sky.is_changed() && !lighting.as_ref().is_some_and(|l| l.is_changed()) {
        return;
    }
    for (mut light, mut pose) in &mut sun {
        light.illuminance = sky.sun_lux;
        light.color = rgb(sky.sun_temperature_k, white);
        *pose = Transform::default().looking_to(-sky.sun_direction, Vec3::Y);
    }
    let lux = lighting.as_ref().map_or(
        sky.sun_lux * sky.sun_direction.y.max(0.0) + sky.sky_lux,
        |lighting| lighting.lux,
    );
    let shown = lux.max(1.0);
    let outdoors = sky.windows.is_empty() && sky.sky_lux > 0.0;
    let ambient = if outdoors { sky.sky_lux } else { 0.3 * lux } + 0.05 * (shown - lux);
    commands.insert_resource(GlobalAmbientLight {
        brightness: ambient / PI,
        ..default()
    });
    for camera in &camera {
        // Middle grey for a surface that reflects 18%.
        commands.entity(camera).insert(Exposure {
            ev100: (shown / 2.5).log2(),
        });
    }
}

/// The light of a robot's own lamp: part of the circuit of `robot`.
#[derive(Component)]
struct Headlight {
    robot: Entity,
    index: usize,
}

fn aim_headlights(
    mut commands: Commands,
    circuits: Query<(Entity, &Circuit)>,
    poses: Query<&Transform, Without<Headlight>>,
    trees: Query<&crate::scene::TreeBodies>,
    white: Res<WhitePoint>,
    mut lights: Query<(Entity, &Headlight, &mut SpotLight, &mut Transform)>,
) {
    for (robot, circuit) in &circuits {
        for (index, (lamp, body, local)) in circuit.lamps_by_body().enumerate() {
            let pose = trees
                .get(robot)
                .ok()
                .and_then(|bodies| poses.get(*bodies.0.get(body)?).ok());
            let Some(pose) = pose.map(|p| *p * local) else {
                continue;
            };
            let found = lights
                .iter_mut()
                .find(|(_, h, ..)| h.robot == robot && h.index == index);
            if let Some((_, _, mut light, mut at)) = found {
                light.intensity = lamp.peak_intensity_cd() * 4.0 * PI;
                *at = pose;
            } else {
                commands.spawn((
                    Headlight { robot, index },
                    spot_light(&lamp, white.0),
                    lit(),
                    pose,
                ));
            }
        }
    }
    for (entity, headlight, ..) in &lights {
        if !circuits.contains(headlight.robot) {
            commands.entity(entity).despawn();
        }
    }
}

pub(crate) fn picture_image(width: u32, height: u32, rgb: &[u8]) -> Image {
    let pixels = rgb.as_chunks::<3>().0.iter();
    Image::new(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        pixels.flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    )
}

/// The newest picture of the followed robot's camera.
#[derive(Component, Default)]
struct RobotPicture(Option<std::sync::Arc<Picture>>);

fn show_picture(
    circuits: Query<&Circuit, With<CameraTarget>>,
    preview: Option<Res<Preview>>,
    mut images: ResMut<Assets<Image>>,
    mut shown: Query<(&mut RobotPicture, &mut ImageNode, &mut Node)>,
) {
    let seen = circuits.iter().next().and_then(|circuit| {
        let camera = circuit.state.cameras.values().next()?;
        camera.picture.clone()
    });
    let large = preview.and_then(|p| p.0.clone());
    let newest = seen.map(|seen| large.unwrap_or(seen));
    for (mut current, mut image, mut node) in &mut shown {
        let Some(picture) = &newest else {
            node.display = Display::None;
            continue;
        };
        node.display = Display::Flex;
        if current
            .0
            .as_ref()
            .is_some_and(|c| std::sync::Arc::ptr_eq(c, picture))
        {
            continue;
        }
        image.image = images.add(picture_image(picture.width, picture.height, &picture.rgb));
        current.0 = newest.clone();
    }
}

type Look = (Handle<Mesh>, Handle<StandardMaterial>);

/// Meshes and textures that the viewer has seen, so that objects of one kind share them.
#[derive(Default)]
struct Shared {
    textures: HashMap<u64, Handle<Image>>,
    meshes: HashMap<u64, Vec<Look>>,
}

impl Shared {
    fn texture(&mut self, texture: &Texture, images: &mut Assets<Image>) -> Handle<Image> {
        let add = || {
            let side = Texture::SIDE;
            let mut image = Image::new(
                Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                texture.rgba.clone(),
                TextureFormat::Rgba8UnormSrgb,
                RenderAssetUsages::RENDER_WORLD,
            );
            image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                address_mode_u: ImageAddressMode::Repeat,
                address_mode_v: ImageAddressMode::Repeat,
                ..ImageSamplerDescriptor::linear()
            });
            images.add(image)
        };
        self.textures.entry(texture.id).or_insert_with(add).clone()
    }
}

fn material(
    color: Color,
    roughness: Option<f32>,
    texture: Option<Handle<Image>>,
) -> StandardMaterial {
    StandardMaterial {
        base_color: color,
        base_color_texture: texture,
        perceptual_roughness: roughness.unwrap_or(0.9),
        alpha_mode: AlphaMode::Mask(0.5),
        ..default()
    }
}

/// The triangles that share a surface.
pub(crate) fn surface_mesh(mesh: &MeshAsset, surface: u32) -> Mesh {
    let corners: Vec<_> = mesh
        .triangles
        .iter()
        .filter(|t| t.surface == surface)
        .flat_map(|t| t.vertices.map(|v| mesh.vertices[v as usize]))
        .collect();
    let positions: Vec<[f32; 3]> = corners.iter().map(|v| v.position.into()).collect();
    let normals: Vec<[f32; 3]> = corners.iter().map(|v| v.normal.into()).collect();
    let uvs: Vec<[f32; 2]> = corners.iter().map(|v| v.uv.into()).collect();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
}

/// A box with texture positions in repetitions of `side_m`, as the robots' cameras see it.
fn tiled_box(size: Vec3, side_m: f32) -> Mesh {
    let mut mesh = Cuboid::from_size(size).mesh().build();
    let read = |name| {
        mesh.attribute(name)
            .and_then(|a| a.as_float3())
            .map(<[_]>::to_vec)
    };
    let (Some(positions), Some(normals)) =
        (read(Mesh::ATTRIBUTE_POSITION), read(Mesh::ATTRIBUTE_NORMAL))
    else {
        return mesh;
    };
    let uvs: Vec<[f32; 2]> = positions
        .iter()
        .zip(&normals)
        .map(|(&[x, y, z], n)| {
            let (u, v) = if n[0] != 0.0 {
                (z, y)
            } else if n[1] != 0.0 {
                (x, z)
            } else {
                (x, y)
            };
            [u / side_m, -v / side_m]
        })
        .collect();
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh
}

fn add_meshes(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut shared: Local<Shared>,
    visuals: Query<(Entity, &ShapeVisual, Has<Room>), Added<ShapeVisual>>,
) {
    for (entity, visual, is_room) in &visuals {
        let shape = visual.shape.looks();
        if let Shape::Mesh(mesh) = &shape {
            if !shared.meshes.contains_key(&mesh.id) {
                let parts = (0..).zip(&mesh.surfaces).map(|(i, surface)| {
                    let texture = surface.texture.as_ref();
                    let texture = texture.map(|t| shared.texture(t, &mut images));
                    (
                        meshes.add(surface_mesh(mesh, i)),
                        materials.add(material(surface.color, surface.roughness, texture)),
                    )
                });
                let parts = parts.collect();
                shared.meshes.insert(mesh.id, parts);
            }
            commands.entity(entity).insert(Visibility::default());
            for (part, look) in &shared.meshes[&mesh.id] {
                commands.spawn((
                    ChildOf(entity),
                    Mesh3d(part.clone()),
                    MeshMaterial3d(look.clone()),
                ));
            }
            continue;
        }
        let mesh = match (&shape, &visual.texture) {
            (Shape::Box(size), Some(tiles)) => tiled_box(*size, tiles.side_m),
            (Shape::Box(size), None) => Cuboid::from_size(*size).into(),
            (Shape::Cylinder { radius, length }, _) => Cylinder::new(*radius, *length).into(),
            (Shape::Sphere(radius), _) => Sphere::new(*radius).into(),
            (Shape::Mesh(_) | Shape::Heightfield(_), _) => unreachable!("handled above"),
        };
        let look = match &visual.texture {
            Some(tiles) => {
                let texture = shared.texture(&tiles.texture, &mut images);
                materials.add(material(visual.color, None, Some(texture)))
            }
            None => materials.add(visual.color),
        };
        commands
            .entity(entity)
            .insert((Mesh3d(meshes.add(mesh)), MeshMaterial3d(look)));
        if is_room {
            commands.entity(entity).insert(ROOM_LAYER);
        }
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

/// What colours the robots, instead of their own looks. `H` goes from one to the next.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HealthView {
    #[default]
    Off,
    /// From blue at 20 °C to red at 100 °C.
    Temperature,
    /// From blue to red for what is broken. A little already shows.
    Damage,
}

fn choose_health(keys: Res<ButtonInput<KeyCode>>, mut view: ResMut<HealthView>) {
    if keys.just_pressed(KeyCode::KeyH) {
        *view = match *view {
            HealthView::Off => HealthView::Temperature,
            HealthView::Temperature => HealthView::Damage,
            HealthView::Damage => HealthView::Off,
        };
    }
}

/// What an entity looks like without a [`HealthView`].
#[derive(Component)]
struct OwnLook(Handle<StandardMaterial>);

type Looks<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut MeshMaterial3d<StandardMaterial>,
        Option<&'static OwnLook>,
    ),
>;

#[allow(clippy::too_many_arguments)]
fn color_health(
    mut commands: Commands,
    view: Res<HealthView>,
    circuits: Query<(&Circuit, &crate::scene::TreeBodies)>,
    names: Query<&Name>,
    children: Query<&Children>,
    mut looks: Looks,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut shades: Local<HashMap<u8, Handle<StandardMaterial>>>,
) {
    if *view == HealthView::Off && !view.is_changed() {
        return;
    }
    for (circuit, bodies) in &circuits {
        for (body, &entity) in &bodies.0 {
            let link = circuit.health.item(&format!("link:{body}"));
            for geom in children.get(entity).into_iter().flatten() {
                let part = names.get(*geom).ok().and_then(|n| circuit.health.item(n));
                let Some(item) = part.or(link) else { continue };
                let share = match *view {
                    HealthView::Damage => item.total().powf(0.2),
                    _ => (item.hottest_c() - 20.0) / 80.0,
                };
                let step = (share.clamp(0.0, 1.0) * 32.0) as u8;
                let shade = shades.entry(step).or_insert_with(|| {
                    let hue = 240.0 * (1.0 - f32::from(step) / 32.0);
                    materials.add(Color::hsl(hue, 0.9, 0.5))
                });
                let pieces = children.get(*geom).into_iter().flatten();
                for piece in pieces.chain([geom]) {
                    let Ok((mut look, own)) = looks.get_mut(*piece) else {
                        continue;
                    };
                    match (*view, own) {
                        (HealthView::Off, Some(own)) => look.0 = own.0.clone(),
                        (HealthView::Off, None) => {}
                        (_, own) => {
                            if own.is_none() {
                                commands.entity(*piece).insert(OwnLook(look.0.clone()));
                            }
                            look.0 = shade.clone();
                        }
                    }
                }
            }
        }
    }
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

/// Short lines that drift with the air around the camera's target.
fn draw_wind(
    time: Res<Time>,
    air: Res<Air>,
    target: Query<&Transform, With<CameraTarget>>,
    mut drift: Local<Vec3>,
    mut gizmos: Gizmos,
) {
    let side = Vec3::splat(4.0);
    let Ok(target) = target.single() else { return };
    if air.wind_mps == Vec3::ZERO {
        return;
    }
    *drift = (*drift + air.wind_mps * time.delta_secs()).rem_euclid(side);
    let corner = target.translation - Vec3::new(2.0, 0.5, 2.0);
    for i in 1..=60 {
        // Spreads evenly (Roberts' sequence).
        let start = (i as f32 * Vec3::new(0.81917, 0.67104, 0.5497)).fract() * side;
        let at = corner + (start + *drift - corner).rem_euclid(side);
        let color = Color::srgba(0.95, 0.93, 0.85, 0.35);
        gizmos.line(at, at + 0.02 * air.wind_mps, color);
    }
}

fn show_dust(
    mut commands: Commands,
    weather: Res<Weather>,
    camera: Query<Entity, With<ViewerCamera>>,
) {
    if !weather.is_changed() {
        return;
    }
    for camera in &camera {
        let mut camera = commands.entity(camera);
        if weather.visibility_m.is_none() {
            camera.remove::<DistanceFog>();
            continue;
        }
        camera.insert(DistanceFog {
            color: Color::srgb(0.62, 0.57, 0.48),
            falloff: FogFalloff::Exponential {
                density: weather.haze_per_m(),
            },
            ..default()
        });
    }
}

/// Telemetry of the robot the camera follows.
fn update_hud(
    circuits: Query<&Circuit, With<CameraTarget>>,
    weather: Res<Weather>,
    air: Res<Air>,
    mut hud: Query<&mut Text, With<Hud>>,
) {
    let (Ok(circuit), Ok(mut text)) = (circuits.single(), hud.single_mut()) else {
        return;
    };
    let state = &circuit.state;
    let mut lines = vec![format!("t = {:.1} s", state.time_s)];
    if *weather != Weather::default() {
        let dust = weather
            .visibility_m
            .map_or(String::new(), |m| format!(", visibility {m:.0} m"));
        let wind = air.wind_mps.length();
        lines.push(format!("wind {wind:.1} m/s{dust}"));
    }
    if !state.joints.is_empty() {
        let drives = circuit.netlist.drives.values();
        let motors = drives.filter_map(|d| state.motors.get(&d.motor));
        let highest = motors.map(|m| m.torque_nm.abs()).fold(0.0, f32::max);
        lines.push(format!(
            "{} joints on, highest torque {highest:.1} Nm",
            state.joints.len()
        ));
    }
    let items = || circuit.health.items.iter();
    if let Some(hot) = items().max_by(|a, b| a.hottest_c().total_cmp(&b.hottest_c())) {
        lines.push(format!("hottest {} {:.0} C", hot.name, hot.hottest_c()));
    }
    if let Some(worst) = items().max_by(|a, b| a.total().total_cmp(&b.total())) {
        lines.push(format!(
            "worst {} {:.2}%",
            worst.name,
            100.0 * worst.total()
        ));
    }
    for (i, (name, spec)) in circuit.netlist.parts.iter().enumerate() {
        // Dozens of them wouldn't fit: the line above is for all of them.
        let of_joint = |(drive, d): (&usize, &DriveLink)| [*drive, d.motor, d.encoder].contains(&i);
        if circuit.netlist.drives.iter().any(of_joint) {
            continue;
        }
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
                    "acc {:5.2} {:5.2} {:5.2}  yaw rate {:5.2}",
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
            Model::Computer { .. } => state.computers.get(&i).map_or("-".into(), |c| {
                format!(
                    "{:4.1} C  {:4.1}% busy  {:.1} ms/decision{}",
                    c.temperature_c,
                    100.0 * c.utilisation,
                    1000.0 * c.latency_s,
                    if c.speed < 1.0 { "  THROTTLED" } else { "" }
                )
            }),
            Model::Camera(_) => match state.cameras.get(&i).and_then(|c| c.picture.as_ref()) {
                Some(picture) => format!(
                    "{:.1} ms  gain {:.1}  {:.0} K",
                    1000.0 * picture.settings.exposure_s,
                    picture.settings.gain,
                    picture.settings.color_temperature_k
                ),
                None => "-".into(),
            },
            Model::Lamp { .. } => {
                format!("{:.0}%", 100.0 * state.lamps.get(&i).unwrap_or(&0.0))
            }
            _ => String::new(),
        };
        lines.push(format!("{power} {name:<12} {detail}"));
    }
    text.0 = lines.join("\n");
}
