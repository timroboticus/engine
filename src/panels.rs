//! Pictures beside the simulation: what a program makes of its camera, and what other sensors
//! measure.

use std::collections::VecDeque;

use bevy::prelude::*;

use crate::circuit::Circuit;
use crate::visual::{CameraTarget, picture_image};

/// A marked area in a [`Panel`], such as something a detector found.
#[derive(Clone, Debug)]
pub struct Mark {
    /// Left, top, right, bottom as shares of the picture.
    pub area: [f32; 4],
    pub label: String,
    pub color: Color,
}

#[derive(Clone, Debug, Default)]
pub struct Panel {
    pub title: String,
    pub width: u32,
    pub height: u32,
    /// 8-bit sRGB, row by row from the top left.
    pub rgb: Vec<u8>,
    pub marks: Vec<Mark>,
}

impl Panel {
    fn plain(title: &str, width: u32, height: u32) -> Self {
        Self {
            title: title.into(),
            width,
            height,
            rgb: [18, 20, 26].repeat((width * height) as usize),
            marks: Vec::new(),
        }
    }

    /// From and to in pixels.
    fn line(&mut self, from: Vec2, to: Vec2, color: [u8; 3]) {
        let steps = (to - from).abs().max_element().ceil().clamp(1.0, 4000.0);
        for i in 0..=steps as u32 {
            let p = from.lerp(to, i as f32 / steps).round();
            if p.x >= 0.0 && p.y >= 0.0 && p.x < self.width as f32 && p.y < self.height as f32 {
                let at = 3 * (p.y as usize * self.width as usize + p.x as usize);
                self.rgb[at..at + 3].copy_from_slice(&color);
            }
        }
    }
}

/// Panels that a program shows in the viewer, under the robot's camera picture. `V` hides and
/// shows them.
#[derive(Resource, Default)]
pub struct Panels(pub Vec<Panel>);

pub(crate) struct PanelsPlugin;

impl Plugin for PanelsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Panels>()
            .init_resource::<Measured>()
            .add_systems(Update, (hide_panels, measure, show_panels).chain());
    }
}

/// Holds the camera picture and the panels.
#[derive(Component)]
pub(crate) struct PanelColumn;

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum Group {
    Program,
    Sensors,
}

#[derive(Resource, Default)]
struct Measured {
    panels: Vec<Panel>,
    motion: VecDeque<(f32, Vec3, Vec3)>,
    updated_s: f32,
}

fn hide_panels(keys: Res<ButtonInput<KeyCode>>, mut columns: Query<&mut Node, With<PanelColumn>>) {
    if keys.just_pressed(KeyCode::KeyV) {
        for mut node in &mut columns {
            node.display = match node.display {
                Display::None => Display::Flex,
                _ => Display::None,
            };
        }
    }
}

const SIZE: u32 = 200;
const MAP_M: f32 = 3.0;
const MOTION_S: f32 = 8.0;
const RED: [u8; 3] = [255, 96, 72];
const GREEN: [u8; 3] = [90, 210, 120];
const BLUE: [u8; 3] = [100, 160, 255];
const GRAY: [u8; 3] = [70, 74, 84];

/// Draws what the sensors of the followed robot measure, ten times per second.
fn measure(
    robots: Query<(&Transform, &Circuit), With<CameraTarget>>,
    mut measured: ResMut<Measured>,
) {
    let Ok((pose, circuit)) = robots.single() else {
        return;
    };
    let state = &circuit.state;
    if state.time_s < measured.updated_s {
        measured.motion.clear();
    } else if state.time_s - measured.updated_s < 0.1 {
        return;
    }
    measured.updated_s = state.time_s;
    let mut panels = Vec::new();
    if !state.rays.is_empty() {
        let nearest = state.ranges_m.values().flatten().copied();
        let title = match nearest.fold(f32::INFINITY, f32::min) {
            d if d.is_finite() => format!("Distance sensors, nearest {d:.2} m"),
            _ => "Distance sensors".into(),
        };
        let mut map = Panel::plain(&title, SIZE, SIZE);
        let scale = SIZE as f32 / (2.0 * MAP_M);
        let middle = Vec2::splat(SIZE as f32 / 2.0);
        let inverse = pose.compute_affine().inverse();
        let at = |world: Vec3| middle + inverse.transform_point3(world).xz() * scale;
        for meters in 1..=MAP_M as u32 {
            let point = |i: u32| {
                let angle = i as f32 * std::f32::consts::TAU / 48.0;
                middle + Vec2::from_angle(angle) * meters as f32 * scale
            };
            for i in 0..48 {
                map.line(point(i), point(i + 1), GRAY);
            }
        }
        for &(from, to, hit) in state.rays.values().flatten() {
            map.line(at(from), at(to), if hit { RED } else { GREEN });
        }
        panels.push(map);
    }
    if let Some(imu) = state.imus.values().next() {
        let now = state.time_s;
        let motion = &mut measured.motion;
        motion.push_back((now, imu.gyro_rad_s, imu.accel_mps2));
        while motion.front().is_some_and(|(t, ..)| now - t > MOTION_S) {
            motion.pop_front();
        }
        let title = "Turning (blue, rad/s) and forward push (red, m/s2), +-4";
        let mut plot = Panel::plain(title, SIZE, SIZE);
        let side = SIZE as f32;
        let at = |time: f32, value: f32| {
            let height = side / 2.0 * (1.0 - value.clamp(-4.0, 4.0) / 4.0);
            Vec2::new(side * (1.0 - (now - time) / MOTION_S), height)
        };
        plot.line(at(now - MOTION_S, 0.0), at(now, 0.0), GRAY);
        for (a, b) in motion.iter().zip(motion.iter().skip(1)) {
            plot.line(at(a.0, a.1.y), at(b.0, b.1.y), BLUE);
            plot.line(at(a.0, -a.2.z), at(b.0, -b.2.z), RED);
        }
        panels.push(plot);
    }
    measured.panels = panels;
}

fn show_panels(
    mut commands: Commands,
    program: Res<Panels>,
    measured: Res<Measured>,
    mut images: ResMut<Assets<Image>>,
    columns: Query<Entity, With<PanelColumn>>,
    groups: Query<(Entity, &Group)>,
) {
    let Ok(column) = columns.single() else {
        return;
    };
    for group in [Group::Program, Group::Sensors] {
        let (panels, changed) = match group {
            Group::Program => (&program.0, program.is_changed()),
            Group::Sensors => (&measured.panels, measured.is_changed()),
        };
        let shown = groups.iter().find(|(_, g)| **g == group);
        let entity = shown.map(|(entity, _)| entity).unwrap_or_else(|| {
            let direction = match group {
                Group::Program => FlexDirection::Column,
                Group::Sensors => FlexDirection::Row,
            };
            let node = Node {
                flex_direction: direction,
                width: Val::Percent(100.0),
                ..default()
            };
            commands.spawn((group, node, ChildOf(column))).id()
        });
        if !changed && shown.is_some() {
            continue;
        }
        let width = match group {
            Group::Program => 100.0,
            Group::Sensors => 50.0,
        };
        commands.entity(entity).despawn_related::<Children>();
        commands.entity(entity).with_children(|parent| {
            for panel in panels {
                let image = images.add(picture_image(panel.width, panel.height, &panel.rgb));
                spawn_panel(parent, panel, image, width);
            }
        });
    }
}

fn label(text: &str, color: Color) -> impl Bundle {
    (
        Text::new(text),
        TextFont {
            font_size: FontSize::Px(12.0),
            ..default()
        },
        TextColor(color),
        BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.6)),
    )
}

fn spawn_panel(
    parent: &mut ChildSpawnerCommands,
    panel: &Panel,
    image: Handle<Image>,
    width_percent: f32,
) {
    let node = Node {
        width: Val::Percent(width_percent),
        flex_direction: FlexDirection::Column,
        ..default()
    };
    parent.spawn(node).with_children(|parent| {
        parent.spawn(label(&panel.title, Color::WHITE));
        let node = Node {
            width: Val::Percent(100.0),
            // Pictures with marks inside don't keep their shape by themselves.
            aspect_ratio: Some(panel.width as f32 / panel.height as f32),
            ..default()
        };
        parent
            .spawn((ImageNode::new(image), node))
            .with_children(|parent| {
                for mark in &panel.marks {
                    let [left, top, right, bottom] = mark.area.map(|v| 100.0 * v);
                    let node = Node {
                        position_type: PositionType::Absolute,
                        left: Val::Percent(left),
                        top: Val::Percent(top),
                        width: Val::Percent(right - left),
                        height: Val::Percent(bottom - top),
                        border: UiRect::all(Val::Px(2.0)),
                        ..default()
                    };
                    parent
                        .spawn((node, BorderColor::all(mark.color)))
                        .with_children(|parent| {
                            parent.spawn(label(&mark.label, mark.color));
                        });
                }
            });
    });
}
