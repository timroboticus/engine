//! Wind that pushes and cools, and dust that optical sensors don't see through.

use std::f32::consts::{PI, TAU};

use bevy::prelude::*;
use mujoco_rs::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

use crate::mj::{quat_from_mj, vec_from_mj, vec_to_mj};
use crate::scene::{BodyDef, GeomDef, Shape};
use crate::sim::Data;

pub(crate) const AIR_KG_M3: f32 = 1.2;
const CD_CUBE: f32 = 1.05;
const CD_SPHERE: f32 = 0.47;
/// Length of gusts about a metre above the ground, and their default strength, from Dryden's model
/// for low altitudes (MIL-F-8785C).
const GUST_LENGTH_M: f32 = 8.0;
/// Share of the force that would move a resting thing up to which it is left alone. An estimate.
const MARGIN: f32 = 0.7;

/// What the air and the floor are like. The default is calm and clean.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct Weather {
    /// Mean, the same everywhere.
    pub wind_mps: Vec3,
    /// Standard deviation of gusts, as a share of the mean. About 0.2 outdoors.
    pub gusts: f32,
    /// How far one sees through the dust. `None`: clean air.
    pub visibility_m: Option<f32>,
    /// Of everything on a dusty floor, whatever it is made of. Set it before the arena is spawned.
    pub floor_friction: Option<f32>,
}

impl Weather {
    /// Share of light lost per metre, for short distances (Koschmieder). 0 in clean air.
    pub fn haze_per_m(&self) -> f32 {
        self.visibility_m.map_or(0.0, |visible| 3.912 / visible)
    }
}

/// The wind right now, gusts included.
#[derive(Resource)]
pub struct Air {
    pub wind_mps: Vec3,
    gust: Option<Vec2>,
    rng: ChaCha8Rng,
}

impl Air {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            wind_mps: Vec3::ZERO,
            gust: None,
            rng: ChaCha8Rng::seed_from_u64(seed ^ 0xA1B),
        }
    }

    /// Gusts are an Ornstein-Uhlenbeck process, which has the spectrum of Dryden's longitudinal
    /// gusts.
    pub(crate) fn advance(&mut self, weather: &Weather, dt: f32) {
        let mean = weather.wind_mps;
        if mean == Vec3::ZERO {
            self.wind_mps = Vec3::ZERO;
            self.gust = None;
            return;
        }
        let strength = weather.gusts * mean.length();
        let fresh = Vec2::new(
            self.rng.sample(StandardNormal),
            self.rng.sample(StandardNormal),
        ) * strength;
        let gust = self.gust.map_or(fresh, |gust| {
            let keep = (-dt * mean.length() / GUST_LENGTH_M).exp();
            gust * keep + fresh * (1.0 - keep * keep).sqrt()
        });
        self.gust = Some(gust);
        self.wind_mps = mean + Vec3::new(gust.x, 0.0, gust.y);
    }
}

/// How far a sensor with its own light sees that reaches `max_m` in clean air. The echo weakens with
/// exp(−2σd)/d², so this solves d·exp(σd) = max.
pub(crate) fn optical_range_m(max_m: f32, haze_per_m: f32) -> f32 {
    if haze_per_m == 0.0 {
        return max_m;
    }
    let x = haze_per_m * max_m;
    let mut w = (1.0 + x).ln();
    for _ in 0..5 {
        w -= (w - x * (-w).exp()) / (1.0 + w);
    }
    w / haze_per_m
}

/// What the wind catches of one body.
pub(crate) struct Sail {
    body: usize,
    /// Drag coefficient times the area seen along each axis of the body.
    drag_area: Vec3,
    /// Middle of what is seen along each axis.
    centers: [Vec3; 3],
    /// Force that doesn't move it while it rests, for things that may sleep.
    holds_n: Option<f32>,
}

impl Sail {
    pub fn new(def: &BodyDef, body: usize, holds_n: Option<f32>) -> Option<Self> {
        let round = def
            .geoms
            .iter()
            .all(|g| matches!(g.shape, Shape::Sphere(_)));
        let cd = if round { CD_SPHERE } else { CD_CUBE };
        let seen = [0, 1, 2].map(|axis| silhouette(&def.geoms, axis));
        let area = Vec3::from_array(seen.map(|(area, _)| area));
        (area != Vec3::ZERO).then_some(Self {
            body,
            drag_area: cd * area,
            centers: seen.map(|(_, center)| center),
            holds_n,
        })
    }

    pub fn push(&self, data: &mut Data, wind: Vec3) {
        let v = data.object_velocity(MjtObjBase::mjOBJ_BODY, self.body, false);
        let rotation = quat_from_mj(&data.xquat()[self.body]);
        let air = rotation.inverse() * (wind - vec_from_mj(&[v[3], v[4], v[5]]));
        let force = 0.5 * AIR_KG_M3 * air.length() * self.drag_area * air;
        // Any force at all would keep a thing awake.
        let rests = v.iter().all(|v| v.abs() < 0.05);
        let holds = rests && self.holds_n.is_some_and(|holds| force.length() < holds);
        let mut push = [0.0; 6];
        if !holds {
            // MuJoCo takes forces at the center of mass.
            let to_center = rotation.inverse()
                * (vec_from_mj(&data.xipos()[self.body]) - vec_from_mj(&data.xpos()[self.body]));
            let torque: Vec3 = (0..3)
                .map(|i| (self.centers[i] - to_center).cross(Vec3::AXES[i] * force[i]))
                .sum();
            push[..3].copy_from_slice(&vec_to_mj(rotation * force));
            push[3..].copy_from_slice(&vec_to_mj(rotation * torque));
        }
        data.xfrc_applied_mut()[self.body] = push;
    }
}

/// The force that a thing withstands in its present pose before it slides or tips over, less a margin.
/// `center` is its center of mass.
pub(crate) fn steadiness_n(
    def: &BodyDef,
    pose: Transform,
    center: Vec3,
    floor_friction: Option<f32>,
) -> f32 {
    let solid = || def.geoms.iter().filter(|g| g.collides);
    let points: Vec<Vec3> = solid()
        .flat_map(corners)
        .flatten()
        .map(|corner| pose.rotation * corner + pose.translation)
        .collect();
    let heights = points.iter().map(|p| p.y);
    let (low, high) = heights.fold((f32::MAX, f32::MIN), |(l, h), y| (l.min(y), h.max(y)));
    let height = high - low;
    let standing: Vec<Vec3> = points
        .into_iter()
        .filter(|p| p.y < low + 0.01 * height)
        .collect();
    let base = outline(&standing, 1);
    if base.len() < 3 {
        return 0.0;
    }
    let center = Vec2::new(center.z, center.x);
    let to_edge = base
        .iter()
        .zip(base.iter().cycle().skip(1))
        .map(|(a, b)| (b - a).normalize_or_zero().perp_dot(center - a))
        .fold(f32::MAX, f32::min);
    let tips = to_edge.max(0.0) / (height / 2.0);
    let frictions = solid().map(|g| g.material.friction);
    let slides = floor_friction.unwrap_or_else(|| frictions.fold(f32::MAX, f32::min));
    MARGIN * tips.min(slides) * def.total_mass() * 9.81
}

/// Area and middle of what one sees of `geoms` looking along an axis: 0 for X, 1 for Y, 2 for Z.
fn silhouette(geoms: &[GeomDef], axis: usize) -> (f32, Vec3) {
    const ROWS: usize = 64;
    let outlines: Vec<Vec<Vec2>> = geoms
        .iter()
        .flat_map(corners)
        .map(|corners| outline(&corners, axis))
        .collect();
    let heights = || outlines.iter().flatten().map(|p| p.y);
    let (low, high) = heights().fold((f32::MAX, f32::MIN), |(l, h), y| (l.min(y), h.max(y)));
    if low >= high {
        return (0.0, Vec3::ZERO);
    }
    let row_height = (high - low) / ROWS as f32;
    let (mut area, mut moment) = (0.0, Vec2::ZERO);
    for row in 0..ROWS {
        let y = low + (row as f32 + 0.5) * row_height;
        let mut spans: Vec<Vec2> = outlines.iter().filter_map(|o| span(o, y)).collect();
        spans.sort_by(|a, b| a.x.total_cmp(&b.x));
        let mut covered = f32::MIN;
        for Vec2 { x: from, y: to } in spans {
            let from = from.max(covered);
            if to > from {
                let piece = (to - from) * row_height;
                area += piece;
                moment += piece * Vec2::new((from + to) / 2.0, y);
                covered = to;
            }
        }
    }
    if area == 0.0 {
        return (0.0, Vec3::ZERO);
    }
    let middle = moment / area;
    let mut center = Vec3::ZERO;
    center[(axis + 1) % 3] = middle.x;
    center[(axis + 2) % 3] = middle.y;
    (area, center)
}

/// Corners of the convex pieces of a geom, in the frame of its body.
pub(crate) fn corners(geom: &GeomDef) -> Vec<Vec<Vec3>> {
    let ring = |r: f32, y: f32| {
        (0..16).map(move |i| {
            let (sin, cos) = (TAU * i as f32 / 16.0).sin_cos();
            Vec3::new(r * cos, y, r * sin)
        })
    };
    let local: Vec<Vec<Vec3>> = match &geom.shape {
        Shape::Box(size) => vec![
            (0..8)
                .map(|i| {
                    let side = |bit: i32| if i & bit == 0 { -0.5 } else { 0.5 };
                    Vec3::new(side(1), side(2), side(4)) * *size
                })
                .collect(),
        ],
        Shape::Cylinder { radius, length } => vec![
            ring(*radius, -length / 2.0)
                .chain(ring(*radius, length / 2.0))
                .collect(),
        ],
        // Rings from pole to pole.
        Shape::Sphere(r) => vec![
            (0..=16)
                .flat_map(|i| {
                    let (sin, cos) = (PI * i as f32 / 16.0).sin_cos();
                    ring(r * sin, r * cos)
                })
                .collect(),
        ],
        Shape::Mesh(mesh) => mesh.hulls.clone(),
        Shape::Heightfield(_) => Vec::new(),
    };
    let place = |v: Vec3| geom.pose.rotation * v + geom.pose.translation;
    local
        .into_iter()
        .map(|piece| piece.into_iter().map(place).collect())
        .collect()
}

/// The convex outline of points seen along an axis, counterclockwise (Andrew's monotone chain).
fn outline(corners: &[Vec3], axis: usize) -> Vec<Vec2> {
    let mut points: Vec<Vec2> = corners
        .iter()
        .map(|v| Vec2::new(v[(axis + 1) % 3], v[(axis + 2) % 3]))
        .collect();
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let half = |points: &mut dyn Iterator<Item = Vec2>| {
        let mut chain: Vec<Vec2> = Vec::new();
        for p in points {
            while let [.., a, b] = chain[..]
                && (b - a).perp_dot(p - b) <= 0.0
            {
                chain.pop();
            }
            chain.push(p);
        }
        chain.pop();
        chain
    };
    let mut around = half(&mut points.iter().copied());
    around.extend(half(&mut points.iter().rev().copied()));
    around
}

/// Where a horizontal line at `y` enters and leaves a convex outline.
fn span(outline: &[Vec2], y: f32) -> Option<Vec2> {
    let next = outline.iter().cycle().skip(1);
    let sides = outline.iter().zip(next);
    let crossings = sides
        .filter(|(a, b)| (a.y <= y) != (b.y <= y))
        .map(|(a, b)| a.x + (y - a.y) / (b.y - a.y) * (b.x - a.x));
    let (low, high) = crossings.fold((f32::MAX, f32::MIN), |(l, h), x| (l.min(x), h.max(x)));
    (low < high).then_some(Vec2::new(low, high))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{JointDef, matte};

    fn area(geoms: &[GeomDef]) -> Vec3 {
        Vec3::from_array([0, 1, 2].map(|axis| silhouette(geoms, axis).0))
    }

    #[test]
    fn silhouettes_count_what_overlaps_once() {
        let size = Vec3::new(0.1, 0.2, 0.3);
        let geom = GeomDef::new("box", Shape::Box(size), 1.0, matte("wood", 0.5));
        let seen = Vec3::new(0.06, 0.03, 0.02);
        assert!(area(std::slice::from_ref(&geom)).abs_diff_eq(seen, 1e-5));
        assert!(area(&[geom.clone(), geom.clone()]).abs_diff_eq(seen, 1e-5));

        let beside = geom.clone().at(Transform::from_xyz(1.0, 0.0, 0.0));
        let (both, center) = silhouette(&[geom.clone(), beside], 2);
        assert!((both - 0.04).abs() < 1e-5);
        assert!(center.abs_diff_eq(Vec3::X * 0.5, 1e-4));

        let turned = geom.at(Transform::from_rotation(Quat::from_rotation_y(PI / 2.0)));
        assert!(area(&[turned]).abs_diff_eq(Vec3::new(0.02, 0.03, 0.06), 1e-4));

        let ball = GeomDef::new("ball", Shape::Sphere(0.1), 1.0, matte("wood", 0.5));
        assert!(
            (area(std::slice::from_ref(&ball)) / (PI * 0.01) - 1.0)
                .abs()
                .max_element()
                < 0.03
        );
        let mut body = BodyDef::new("ball", JointDef::Free);
        body.geoms.push(ball);
        let sail = Sail::new(&body, 1, None).unwrap();
        assert!((sail.drag_area.x / (0.47 * PI * 0.01) - 1.0).abs() < 0.03);
    }

    #[test]
    fn low_things_slide_and_tall_ones_tip() {
        let holds = |size: Vec3, turn: f32| {
            let mut body = BodyDef::new("box", JointDef::Free);
            let wood = matte("wood", 0.5);
            body.geoms
                .push(GeomDef::new("box", Shape::Box(size), 1.0, wood));
            let pose = Transform::from_rotation(Quat::from_rotation_x(turn));
            steadiness_n(&body, pose, Vec3::ZERO, None) / (MARGIN * 9.81)
        };
        let tall = Vec3::new(0.2, 1.0, 0.3);
        assert!((holds(tall, 0.0) - 0.2).abs() < 1e-3);
        assert!((holds(tall, PI / 2.0) - 0.5).abs() < 1e-3);
        assert!(holds(tall, 0.3) < 1e-3, "on an edge");
    }

    #[test]
    fn gusts_have_the_strength_and_length_of_drydens() {
        let weather = Weather {
            wind_mps: Vec3::X * 10.0,
            gusts: 0.2,
            ..default()
        };
        let mut air = Air::new(0);
        let gusts: Vec<f32> = (0..200_000)
            .map(|_| {
                air.advance(&weather, 1.0 / 60.0);
                air.wind_mps.x - 10.0
            })
            .collect();
        let mean = |x: &mut dyn Iterator<Item = f32>| x.sum::<f32>() / gusts.len() as f32;
        let square = mean(&mut gusts.iter().map(|g| g * g));
        assert!((square.sqrt() - 2.0).abs() < 0.2, "{}", square.sqrt());
        let later = mean(&mut gusts.iter().zip(&gusts[48..]).map(|(a, b)| a * b));
        assert!((later / square - 0.37).abs() < 0.1, "{}", later / square);

        air.advance(&Weather::default(), 1.0 / 60.0);
        assert_eq!(air.wind_mps, Vec3::ZERO);
    }

    #[test]
    fn dust_shortens_the_range_of_optical_sensors() {
        let haze = |visibility_m: f32| {
            let visibility_m = Some(visibility_m);
            Weather {
                visibility_m,
                ..default()
            }
            .haze_per_m()
        };
        assert!((optical_range_m(2.0, haze(5.0)) - 0.951).abs() < 0.001);
        assert!((optical_range_m(3.0, haze(10.0)) - 1.603).abs() < 0.001);
        assert_eq!(optical_range_m(2.0, Weather::default().haze_per_m()), 2.0);
    }
}
