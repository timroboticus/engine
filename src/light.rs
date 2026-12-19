//! Light sources in real units, and the lighting of generated arenas.

use std::f32::consts::{PI, TAU};

use bevy::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::scene::{GeomDef, Shape, SpawnOrder, StaticGeom, matte};

/// A round lamp fixed in the world, shining along its entity's local −Z.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
#[require(SpawnOrder, Transform, Visibility)]
pub struct Lamp {
    pub lumens: f32,
    pub color_temperature_k: f32,
    pub radius_m: f32,
    /// Full angle at which the intensity is half of that straight ahead. 120 is a bare diffuse
    /// surface.
    pub beam_deg: f32,
    pub flicker: Option<Flicker>,
}

/// Brightness swings by ±`depth` (0..1) around the mean, `hz` times per second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flicker {
    pub hz: f32,
    pub depth: f32,
    pub phase: f32,
}

impl Lamp {
    /// Intensity falls off with the angle from the axis as cosⁿ.
    pub(crate) fn beam_exponent(&self) -> f32 {
        let half = (self.beam_deg.clamp(1.0, 170.0) / 2.0).to_radians();
        0.5f32.ln() / half.cos().ln()
    }

    /// Straight ahead, candela.
    pub fn peak_intensity_cd(&self) -> f32 {
        self.lumens * (self.beam_exponent() + 1.0) / TAU
    }
}

/// What lies outside: the sun, the sky, and the ground below the horizon.
#[derive(Resource, Clone, Debug, PartialEq)]
pub struct Sky {
    /// On a surface facing the sun.
    pub sun_lux: f32,
    /// Points at the sun.
    pub sun_direction: Vec3,
    pub sun_temperature_k: f32,
    /// On the ground, from the sky alone.
    pub sky_lux: f32,
    pub sky_temperature_k: f32,
    /// Openings in an otherwise closed room. Only tells the renderer where daylight comes in, so
    /// it finds it without searching; leave a hole in the wall as well.
    pub windows: Vec<Window>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub center: Vec3,
    /// From the center to the middle of two neighbouring edges.
    pub half_width: Vec3,
    pub half_height: Vec3,
}

impl Sky {
    /// No light from outside.
    pub fn dark() -> Self {
        Self {
            sun_lux: 0.0,
            sky_lux: 0.0,
            ..default()
        }
    }
}

impl Default for Sky {
    /// Daylight through thin clouds.
    fn default() -> Self {
        Self {
            sun_lux: 10_000.0,
            sun_direction: Vec3::new(8.0, 20.0, 6.0).normalize(),
            sun_temperature_k: 5500.0,
            sky_lux: 5_000.0,
            sky_temperature_k: 6500.0,
            windows: Vec::new(),
        }
    }
}

/// Linear sRGB of a glowing body at this temperature, with luminance 1.
/// Kim et al. (2002), cubic approximation of the Planckian locus, 1667–25000 K.
pub fn blackbody_rgb(kelvin: f32) -> Vec3 {
    let t = kelvin.clamp(1700.0, 25_000.0);
    let i = 1000.0 / t;
    let x = if t < 4000.0 {
        ((-0.266_123_9 * i - 0.234_358_9) * i + 0.877_695_6) * i + 0.179_91
    } else {
        ((-3.025_847 * i + 2.107_037_9) * i + 0.222_634_7) * i + 0.240_39
    };
    let y = if t < 2222.0 {
        ((-1.106_381_4 * x - 1.348_110_2) * x + 2.185_558_3) * x - 0.202_196_83
    } else if t < 4000.0 {
        ((-0.954_947_6 * x - 1.374_185_9) * x + 2.091_37) * x - 0.167_488_67
    } else {
        ((3.081_758 * x - 5.873_387) * x + 3.751_13) * x - 0.370_014_83
    };
    let (cx, cz) = (x / y, (1.0 - x - y) / y);
    Vec3::new(
        3.2406 * cx - 1.5372 - 0.4986 * cz,
        -0.9689 * cx + 1.8758 + 0.0415 * cz,
        0.0557 * cx - 0.2040 + 1.0570 * cz,
    )
    .max(Vec3::ZERO)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LightingKind {
    /// Ceiling panels, about 500 lux.
    Office,
    /// A few warm bulbs, about 150 lux.
    Home,
    /// Old lamps that flicker at twice the mains frequency, about 300 lux.
    Flickering,
    /// One weak bulb, a few lux.
    Dim,
    /// Below 1 lux.
    Dark,
    /// Lamps off, sunlight through one window.
    SunThroughWindow,
    Outdoors,
}

impl LightingKind {
    pub const ALL: [Self; 7] = [
        Self::Office,
        Self::Home,
        Self::Flickering,
        Self::Dim,
        Self::Dark,
        Self::SunThroughWindow,
        Self::Outdoors,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Office => "office",
            Self::Home => "home",
            Self::Flickering => "flickering",
            Self::Dim => "dim",
            Self::Dark => "dark",
            Self::SunThroughWindow => "sun_through_window",
            Self::Outdoors => "outdoors",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }
}

#[derive(Clone, Debug)]
pub struct LightingConfig {
    /// One is picked per arena.
    pub kinds: Vec<LightingKind>,
    /// Space between the arena's walls and those of the room.
    pub margin_m: f32,
    pub room_height_m: f32,
    /// Of the power grid, which decides how fast lamps flicker.
    pub mains_hz: f32,
}

impl Default for LightingConfig {
    fn default() -> Self {
        Self {
            kinds: LightingKind::ALL.to_vec(),
            margin_m: 1.0,
            room_height_m: 2.5,
            mains_hz: 50.0,
        }
    }
}

/// Lamps, daylight, colours and the surrounding room of one arena. [`Lighting::spawn`] also
/// inserts it as a resource.
#[derive(Resource, Clone, Debug)]
pub struct Lighting {
    pub kind: LightingKind,
    /// Roughly, on the floor.
    pub lux: f32,
    pub lamps: Vec<(Lamp, Transform)>,
    pub sky: Sky,
    /// Walls and ceiling around the arena: center, size and colour.
    pub room: Vec<(Vec3, Vec3, Color)>,
    pub floor_color: Color,
    pub wall_color: Color,
    /// One per obstacle.
    pub obstacle_colors: Vec<Color>,
}

/// Marks the walls and ceiling of the room around an arena. The viewer leaves them out of the
/// picture, or they would hide the robot, but not out of the shadows.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Room;

impl Lighting {
    /// `arena_size_m` is the side of the square arena, `obstacles` how many colours to draw.
    pub fn generate(
        seed: u64,
        arena_size_m: f32,
        obstacles: usize,
        config: &LightingConfig,
    ) -> Self {
        // Salted, so that light and layout of the same seed have nothing in common.
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x1197);
        let kind = match config.kinds.as_slice() {
            [] => LightingKind::Office,
            kinds => kinds[rng.random_range(0..kinds.len())],
        };
        let side = arena_size_m + 2.0 * config.margin_m;
        let height = config.room_height_m;

        let (lux, count, kelvin, radius_m) = match kind {
            LightingKind::Office => (rng.random_range(350.0..650.0), 4, 4000.0, 0.3),
            LightingKind::Home => (rng.random_range(80.0..250.0), 3, 2700.0, 0.1),
            LightingKind::Flickering => (rng.random_range(200.0..400.0), 4, 4000.0, 0.15),
            LightingKind::Dim => (rng.random_range(2.0..10.0), 1, 2700.0, 0.05),
            LightingKind::Dark => (rng.random_range(0.05..0.8), 1, 4000.0, 0.02),
            _ => (0.0, 0, 4000.0, 0.1),
        };
        let kelvin = kelvin * rng.random_range(0.95..1.1);
        let flicker = (kind == LightingKind::Flickering).then(|| Flicker {
            hz: 2.0 * config.mains_hz,
            depth: rng.random_range(0.2..0.9),
            phase: rng.random_range(0.0..TAU),
        });
        // About half of a ceiling lamp's light reaches the floor.
        let lumens = lux * side * side / 0.5 / count.max(1) as f32;
        let down = Quat::from_rotation_x(-PI / 2.0);
        let lamps = (0..count)
            .map(|i| {
                let spread = if count == 4 {
                    Vec2::new(
                        if i % 2 == 0 { -0.25 } else { 0.25 },
                        if i < 2 { -0.25 } else { 0.25 },
                    )
                } else {
                    Vec2::new(rng.random_range(-0.3..0.3), rng.random_range(-0.3..0.3))
                };
                let at = spread * side;
                (
                    Lamp {
                        lumens,
                        color_temperature_k: kelvin,
                        radius_m,
                        beam_deg: 120.0,
                        flicker,
                    },
                    Transform::from_xyz(at.x, height - 0.005, at.y).with_rotation(down),
                )
            })
            .collect();

        let window_wall = rng.random_range(0..4usize);
        let mut sky = Sky::dark();
        let mut lux = lux;
        let azimuth;
        let elevation: f32;
        match kind {
            LightingKind::SunThroughWindow => {
                // Low enough to reach the floor of the arena through the window.
                azimuth = window_wall as f32 * PI / 2.0 + rng.random_range(-0.5..0.5);
                elevation = rng.random_range(0.35..0.75);
                sky.sun_lux = rng.random_range(20_000.0..80_000.0);
                sky.sky_lux = rng.random_range(5_000.0..15_000.0);
                lux = 400.0;
            }
            LightingKind::Outdoors => {
                azimuth = rng.random_range(0.0..TAU);
                elevation = rng.random_range(0.2..1.2);
                let clear = rng.random_bool(0.6);
                sky.sun_lux = if clear {
                    rng.random_range(40_000.0..100_000.0)
                } else {
                    0.0
                };
                sky.sky_lux = rng.random_range(5_000.0..20_000.0);
                lux = sky.sun_lux * elevation.sin() + sky.sky_lux;
            }
            _ => (azimuth, elevation) = (0.0, 1.0),
        }
        sky.sun_direction = Vec3::new(
            azimuth.cos() * elevation.cos(),
            elevation.sin(),
            azimuth.sin() * elevation.cos(),
        );

        let gray = |rng: &mut ChaCha8Rng, low: f32, high: f32| {
            let v = rng.random_range(low..high);
            let warm = rng.random_range(-0.04..0.04);
            Color::linear_rgb(v * (1.0 + warm), v, v * (1.0 - warm))
        };
        let floor_color = gray(&mut rng, 0.08, 0.45);
        let wall_color = gray(&mut rng, 0.2, 0.6);
        let room_color = gray(&mut rng, 0.45, 0.8);
        let obstacle_colors = (0..obstacles)
            .map(|_| {
                Color::hsl(
                    rng.random_range(0.0..360.0),
                    rng.random_range(0.0..0.5),
                    rng.random_range(0.2..0.75),
                )
            })
            .collect();

        let mut room = Vec::new();
        if kind != LightingKind::Outdoors {
            let t = 0.2;
            room.push((
                Vec3::new(0.0, height + t / 2.0, 0.0),
                Vec3::new(side + 2.0 * t, t, side + 2.0 * t),
                Color::linear_rgb(0.75, 0.75, 0.75),
            ));
            for i in 0..4 {
                let angle = i as f32 * PI / 2.0;
                let out = Vec3::new(angle.cos().round(), 0.0, angle.sin().round());
                let along = Vec3::new(-out.z, 0.0, out.x);
                let center = out * (side + t) / 2.0;
                let mut wall = |along_at: f32, width: f32, bottom: f32, top: f32| {
                    room.push((
                        center + along * along_at + Vec3::Y * (bottom + top) / 2.0,
                        out.abs() * t + along.abs() * width + Vec3::Y * (top - bottom),
                        room_color,
                    ));
                };
                if kind == LightingKind::SunThroughWindow && i == window_wall {
                    let width = rng.random_range(0.25..0.45) * side;
                    let at = rng.random_range(-0.2..0.2) * side;
                    let (bottom, top) = (0.3 * height, 0.88 * height);
                    wall(at, width, 0.0, bottom);
                    wall(at, width, top, height);
                    for end in [-1.0, 1.0] {
                        let edge = at + end * width / 2.0;
                        let corner = end * (side / 2.0);
                        wall((edge + corner) / 2.0, (corner - edge).abs(), 0.0, height);
                    }
                    sky.windows.push(Window {
                        center: center + along * at + Vec3::Y * (bottom + top) / 2.0,
                        half_width: along * width / 2.0,
                        half_height: Vec3::Y * (top - bottom) / 2.0,
                    });
                } else {
                    wall(0.0, side, 0.0, height);
                }
            }
        }
        Self {
            kind,
            lux,
            lamps,
            sky,
            room,
            floor_color,
            wall_color,
            obstacle_colors,
        }
    }

    /// Spawns lamps and room, and inserts the [`Sky`]. To replace an arena, first despawn every
    /// `Lamp` besides every `StaticGeom`.
    pub fn spawn(&self, commands: &mut Commands) {
        for (lamp, pose) in &self.lamps {
            commands.spawn((Name::new("lamp"), *lamp, *pose));
        }
        for &(center, size, color) in &self.room {
            let mut geom =
                GeomDef::new("room", Shape::Box(size), 0.0, matte("room", 0.5)).colored(color);
            // Out of reach behind the arena's walls.
            geom.collides = false;
            commands.spawn((
                Name::new("room"),
                Room,
                StaticGeom(geom),
                Transform::from_translation(center),
            ));
        }
        commands.insert_resource(self.sky.clone());
        commands.insert_resource(self.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_light_and_every_kind_appears() {
        let config = LightingConfig::default();
        let light = |seed| Lighting::generate(seed, 4.0, 5, &config);
        assert_eq!(format!("{:?}", light(3)), format!("{:?}", light(3)));
        let seen: std::collections::HashSet<_> = (0..100).map(|s| light(s).kind).collect();
        assert_eq!(seen.len(), LightingKind::ALL.len());
    }

    #[test]
    fn lamp_colours_go_from_orange_to_blue() {
        let (warm, cold) = (blackbody_rgb(2700.0), blackbody_rgb(9000.0));
        assert!(warm.x > warm.y && warm.y > warm.z);
        assert!(cold.z > cold.x);
        let luminance = warm.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        assert!((luminance - 1.0).abs() < 0.01);
    }
}
