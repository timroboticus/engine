//! Range sensors, IMUs and encoders.

use std::collections::HashSet;
use std::f32::consts::TAU;
use std::sync::Arc;

use bevy::prelude::*;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

use super::{Circuit, ImuReading};
use crate::camera::DepthPicture;
use crate::catalog::Model;
use crate::health::ROOM_C;
use crate::imperfect::ImperfectRng;
use crate::mj::{quat_from_mj, vec_from_mj, vec_to_mj};
use crate::sim::Data;
use crate::weather::optical_range_m;

/// How long the bias of an IMU keeps its way as it wanders, as a first-order Gauss-Markov process. An estimate: the Allan
/// deviations of MEMS gyros have their floors at 10 to 100 s, and this puts it at 38 s.
const BIAS_CORRELATION_S: f32 = 20.0;
/// Of a first-order Gauss-Markov process, the floor of its Allan deviation over its standard deviation (at 1.89 times
/// its correlation time).
const ALLAN_FLOOR: f32 = 0.6174;

/// What an IMU gets wrong beyond its white noise, in m/s² and rad/s.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ImuBias {
    accel: Vec3,
    gyro: Vec3,
    /// Signs of the temperature coefficients, per axis.
    accel_per_k: Vec3,
    gyro_per_k: Vec3,
    accel_walk: Vec3,
    gyro_walk: Vec3,
}

/// The parts of [`Model::Imu`] that make its bias, in m/s² and rad/s.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BiasSpec {
    pub accel: f32,
    pub gyro: f32,
    pub accel_per_k: f32,
    pub gyro_per_k: f32,
    pub accel_instability: f32,
    pub gyro_instability: f32,
}

impl BiasSpec {
    pub fn of(model: &Model) -> Option<Self> {
        let g = 9.81;
        match *model {
            Model::Imu {
                gyro_bias_dps,
                accel_bias_g,
                gyro_bias_dps_per_k,
                accel_bias_g_per_k,
                gyro_instability_dps,
                accel_instability_g,
                ..
            } => Some(Self {
                accel: accel_bias_g * g,
                gyro: gyro_bias_dps.to_radians(),
                accel_per_k: accel_bias_g_per_k * g,
                gyro_per_k: gyro_bias_dps_per_k.to_radians(),
                accel_instability: accel_instability_g * g,
                gyro_instability: gyro_instability_dps.to_radians(),
            }),
            _ => None,
        }
    }
}

fn normal3(rng: &mut ChaCha8Rng) -> Vec3 {
    Vec3::new(
        rng.sample(StandardNormal),
        rng.sample(StandardNormal),
        rng.sample(StandardNormal),
    )
}

fn signs(rng: &mut ChaCha8Rng) -> Vec3 {
    Vec3::from_array([(); 3].map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 }))
}

impl ImuBias {
    /// As it is switched on.
    pub fn new(spec: &BiasSpec, rng: &mut ChaCha8Rng) -> Self {
        let walk =
            |instability: f32, rng: &mut ChaCha8Rng| normal3(rng) * instability / ALLAN_FLOOR;
        Self {
            accel: normal3(rng) * spec.accel,
            gyro: normal3(rng) * spec.gyro,
            accel_per_k: signs(rng) * spec.accel_per_k,
            gyro_per_k: signs(rng) * spec.gyro_per_k,
            accel_walk: walk(spec.accel_instability, rng),
            gyro_walk: walk(spec.gyro_instability, rng),
        }
    }

    /// Lets the bias wander for `dt`, and gives it at `warmer_k` above 25 °C: (accelerometer, gyro).
    pub fn next(
        &mut self,
        spec: &BiasSpec,
        dt: f32,
        warmer_k: f32,
        rng: &mut ChaCha8Rng,
    ) -> (Vec3, Vec3) {
        let keep = (-dt / BIAS_CORRELATION_S).exp();
        let new = (1.0 - keep * keep).sqrt() / ALLAN_FLOOR;
        self.accel_walk = self.accel_walk * keep + normal3(rng) * spec.accel_instability * new;
        self.gyro_walk = self.gyro_walk * keep + normal3(rng) * spec.gyro_instability * new;
        (
            self.accel + self.accel_per_k * warmer_k + self.accel_walk,
            self.gyro + self.gyro_per_k * warmer_k + self.gyro_walk,
        )
    }
}

/// When a sensor measures next.
#[derive(Default)]
pub(crate) struct SampleClock(f32);

impl SampleClock {
    pub fn due(&mut self, now: f32, rate_hz: f32) -> bool {
        if now + 1e-6 < self.0 {
            return false;
        }
        self.0 = (self.0 + 1.0 / rate_hz).max(now);
        true
    }
}

pub(super) struct EncoderMount {
    pub part: usize,
    /// Index of the motor mount whose shaft it sits on.
    pub motor: usize,
    pub counts_per_rad: f32,
    pub last_angle: f32,
    /// With [`Imperfections::sensor_bias`](crate::imperfect::Imperfections), once drawn.
    pub zero: Option<i64>,
}

/// Counts per radian of a geared motor's output shaft, for an encoder on its rotor.
pub fn encoder_counts_per_rad(encoder: &Model, motor: &Model) -> Option<f32> {
    match (encoder, motor) {
        (
            Model::Encoder {
                counts_per_motor_rev,
                ..
            },
            Model::DcMotor { gear_ratio, .. },
        ) => Some(counts_per_motor_rev * gear_ratio / TAU),
        _ => None,
    }
}

impl Circuit {
    pub(super) fn body_pose(data: &Data, body: usize) -> Transform {
        Transform::from_translation(vec_from_mj(&data.xpos()[body]))
            .with_rotation(quat_from_mj(&data.xquat()[body]))
    }

    /// Zero offsets of range sensors and encoders, once.
    fn draw_offsets(&mut self, rng: &mut ChaCha8Rng) {
        for mount in &mut self.range_mounts {
            if let Model::RangeSensor { offset_m, .. } = self.netlist.parts[mount.part].1.model {
                mount
                    .offset_m
                    .get_or_insert_with(|| offset_m * rng.sample::<f32, _>(StandardNormal));
            }
        }
        for encoder in &mut self.encoders {
            if let Model::Encoder {
                zero_offset_counts, ..
            } = self.netlist.parts[encoder.part].1.model
            {
                encoder.zero.get_or_insert_with(|| {
                    (zero_offset_counts * rng.sample::<f32, _>(StandardNormal)).round() as i64
                });
            }
        }
    }

    pub(super) fn sense(
        &mut self,
        data: &mut Data,
        rng: &mut ChaCha8Rng,
        imperfect: &mut ImperfectRng,
    ) {
        let now = self.state.time_s;
        let biased = self.imperfect.sensor_bias;
        if biased {
            self.draw_offsets(&mut imperfect.bias);
        }
        for k in 0..self.range_mounts.len() {
            let (part, local) = (self.range_mounts[k].part, self.range_mounts[k].local);
            let Model::RangeSensor {
                min_range_m,
                max_range_m,
                rate_hz,
                noise_fraction,
                resolution_m,
                optical,
                ..
            } = self.netlist.parts[part].1.model
            else {
                continue;
            };
            if !self.range_mounts[k].clock.due(now, rate_hz) {
                continue;
            }
            let Some(Some(body)) = self.links.range_bodies.get(k).copied() else {
                continue;
            };
            if !self.state.powered[part] {
                self.state.ranges_m.insert(part, None);
                self.state.rays.remove(&part);
                continue;
            }
            let pose = Self::body_pose(data, body) * local;
            let haze = if optical { self.haze_per_m } else { 0.0 };
            let mut reach_m = optical_range_m(max_range_m, haze);
            let dusty = optical && self.imperfect.lens_dust;
            let cover = self.dust_cover(part);
            if dusty {
                reach_m *= 1.0 - cover;
            }
            let mut nearest: Option<f32> = None;
            let rays = self.state.rays.entry(part).or_default();
            rays.clear();
            for &ray in &self.range_mounts[k].cone {
                let dir = pose.rotation * ray * Vec3::NEG_Z;
                let distance = cast(
                    data,
                    pose.translation,
                    dir,
                    reach_m,
                    body,
                    &self.links.own_bodies,
                );
                rays.push((
                    pose.translation,
                    pose.translation + dir * distance.unwrap_or(reach_m),
                    distance.is_some(),
                ));
                if let Some(d) = distance {
                    nearest = Some(nearest.map_or(d, |n: f32| n.min(d)));
                }
            }
            let offset_m = self.range_mounts[k].offset_m.unwrap_or(0.0);
            let reading = nearest.map(|d| {
                let d = if biased { d + offset_m } else { d };
                let noise: f32 = rng.sample(StandardNormal);
                let noisy = d * (1.0 + noise_fraction * noise);
                ((noisy / resolution_m).round() * resolution_m).clamp(min_range_m, max_range_m)
            });
            // Light that the dusty window throws straight back reads as something right in front of it.
            let crosstalk = dusty && imperfect.dust.random::<f32>() < 0.5 * cover;
            let reading = if crosstalk {
                Some(min_range_m)
            } else {
                reading
            };
            self.state.ranges_m.insert(part, reading);
        }

        self.press_switches(data);
        self.measure_depth(data, rng);
        self.read_tags(data, rng);
        for k in 0..self.imu_mounts.len() {
            let part = self.imu_mounts[k].part;
            let Model::Imu {
                rate_hz,
                accel_range_g,
                gyro_range_dps,
                accel_noise_g_per_sqrt_hz,
                gyro_noise_dps_per_sqrt_hz,
                tilt_error_deg,
                ..
            } = self.netlist.parts[part].1.model
            else {
                continue;
            };
            let Some(Some((accel_adr, gyro_adr, body))) = self.links.imus.get(k).copied() else {
                continue;
            };
            if !self.imu_mounts[k].clock.due(now, rate_hz) || !self.state.powered[part] {
                continue;
            }
            let read = |adr: usize| {
                let s = &data.sensordata()[adr..adr + 3];
                vec_from_mj(&[s[0], s[1], s[2]])
            };
            // Noise density × sqrt(bandwidth), with the bandwidth at half the output rate.
            let bandwidth = (rate_hz / 2.0).sqrt();
            let mut noise = || {
                Vec3::new(
                    rng.sample(StandardNormal),
                    rng.sample(StandardNormal),
                    rng.sample(StandardNormal),
                )
            };
            let g = 9.81;
            let mut accel = read(accel_adr) + noise() * accel_noise_g_per_sqrt_hz * g * bandwidth;
            let mut gyro =
                read(gyro_adr) + noise() * gyro_noise_dps_per_sqrt_hz.to_radians() * bandwidth;
            if biased && let Some(spec) = BiasSpec::of(&self.netlist.parts[part].1.model) {
                let rng = &mut imperfect.bias;
                let bias = self.imu_mounts[k]
                    .bias
                    .get_or_insert_with(|| ImuBias::new(&spec, rng));
                let warmer_k = self.health.items[part].temperature_c - ROOM_C;
                let (a, w) = bias.next(&spec, 1.0 / rate_hz, warmer_k, rng);
                accel += a;
                gyro += w;
            }
            let accel = accel.clamp(
                Vec3::splat(-accel_range_g * g),
                Vec3::splat(accel_range_g * g),
            );
            let gyro_limit = gyro_range_dps.to_radians();
            let gyro = gyro.clamp(Vec3::splat(-gyro_limit), Vec3::splat(gyro_limit));
            let up = tilt_error_deg.map(|error| {
                let mount = &mut self.imu_mounts[k];
                // Around the two axes that tilt it, which together make the error.
                let angle = error.to_radians() / 2f32.sqrt();
                let error = *mount
                    .tilt
                    .get_or_insert_with(|| Quat::from_scaled_axis(noise() * angle));
                let pose = Self::body_pose(data, body).rotation * mount.local.rotation;
                error * (pose.inverse() * Vec3::Y)
            });
            self.state.imus.insert(
                part,
                ImuReading {
                    accel_mps2: accel,
                    gyro_rad_s: gyro,
                    up,
                },
            );
        }
    }

    fn press_switches(&mut self, data: &Data) {
        if self.switches.is_empty() {
            return;
        }
        let owner = data.model().geom_bodyid();
        for ((part, _), body) in self.switches.iter().zip(&self.links.switch_bodies) {
            let (
                Some(body),
                Model::Switch {
                    operating_force_n,
                    releasing_force_n,
                    ..
                },
            ) = (*body, &self.netlist.parts[*part].1.model)
            else {
                continue;
            };
            let contacts = data.contact().iter().enumerate();
            let pressed_n: f64 = contacts
                .filter(|(_, c)| c.geom.iter().any(|&g| owner[g as usize] as usize == body))
                .map(|(i, _)| data.contact_force(i)[0])
                .sum();
            let closed = self.state.switches.entry(*part).or_insert(false);
            if self.health.out_of_order(*part) {
                *closed = false;
                continue;
            }
            let needed_n = if *closed {
                releasing_force_n
            } else {
                operating_force_n
            };
            *closed = pressed_n as f32 >= *needed_n;
        }
    }

    fn measure_depth(&mut self, data: &mut Data, rng: &mut ChaCha8Rng) {
        let now = self.state.time_s;
        for (camera, body) in self.cameras.iter_mut().zip(&self.links.camera_bodies) {
            let (Some(depth), Some(body)) = (camera.spec.depth, *body) else {
                continue;
            };
            let state = self.state.cameras.entry(camera.part).or_default();
            if !self.state.powered[camera.part] || !self.state.powered[camera.host] {
                camera.depth_on_the_way.clear();
                state.depth = None;
                continue;
            }
            let format = camera.depth_format;
            if camera
                .depth_clock
                .due(now, format.rate_hz.min(depth.max_rate_hz))
            {
                let pose = Self::body_pose(data, body) * camera.local;
                let half = |fov: f32| (fov.to_radians() / 2.0).tan();
                let mut reach_m = optical_range_m(depth.max_range_m, self.haze_per_m);
                if self.imperfect.lens_dust {
                    reach_m *= 1.0 - self.dust.get(&camera.part).map_or(0.0, |d| d[3]);
                }
                let (wide, high) = (half(depth.fov_deg.0), half(depth.fov_deg.1));
                let across = |i: u32, n: u32| (2 * i + 1) as f32 / n as f32 - 1.0;
                let pixels = (0..format.height)
                    .flat_map(|row| (0..format.width).map(move |column| (column, row)));
                let rays: Vec<Vec3> = pixels
                    .map(|(column, row)| {
                        let (x, y) = (across(column, format.width), across(row, format.height));
                        Vec3::new(x * wide, -y * high, -1.0)
                    })
                    .collect();
                // It also sees the robot itself, all but what it is mounted on.
                let hits = cast_together(data, pose, &rays, reach_m, body);
                let distances_m = rays
                    .iter()
                    .zip(hits)
                    .map(|(ray, hit)| {
                        let stretch = ray.length();
                        let noise: f32 = rng.sample(StandardNormal);
                        hit.map(|along| along / stretch)
                            .filter(|d| *d >= depth.min_range_m)
                            .map_or(f32::NAN, |d| {
                                d * (1.0 + depth.noise_fraction_at_1_m * d * noise)
                            })
                    })
                    .collect();
                camera.depth_on_the_way.push_back(DepthPicture {
                    width: format.width,
                    height: format.height,
                    distances_m,
                    taken_s: now,
                });
            }
            let there = |p: &DepthPicture| p.taken_s + depth.delay_s <= now;
            while camera.depth_on_the_way.front().is_some_and(there) {
                state.depth = camera.depth_on_the_way.pop_front().map(Arc::new);
            }
        }
    }

    pub(super) fn count_encoders(&mut self, data: &Data) {
        for encoder in &mut self.encoders {
            let Some(Some((_, qpos, _))) = self.links.motors.get(encoder.motor).copied() else {
                continue;
            };
            let angle = data.qpos()[qpos] as f32;
            if self.state.powered[encoder.part] {
                let total = self
                    .state
                    .encoder_counts
                    .entry(encoder.part)
                    .or_insert(encoder.zero.unwrap_or(0));
                let before = (encoder.last_angle * encoder.counts_per_rad).floor() as i64;
                let after = (angle * encoder.counts_per_rad).floor() as i64;
                *total += after - before;
            }
            encoder.last_angle = angle;
        }
    }
}

/// Along each ray from `pose`, as far as it goes `reach_m` along the axis: the distance to the first geom that isn't of
/// `mount`. Together they are much faster than one by one: MuJoCo leaves out what none of them can meet.
fn cast_together(
    data: &mut Data,
    pose: Transform,
    rays: &[Vec3],
    reach_m: f32,
    mount: usize,
) -> Vec<Option<f32>> {
    let from = vec_to_mj(pose.translation);
    let directions = rays
        .iter()
        .map(|ray| vec_to_mj(pose.rotation * ray.normalize()));
    let directions: Vec<_> = directions.collect();
    let furthest = rays.iter().map(|ray| ray.length()).fold(0.0, f32::max) * reach_m;
    let furthest = f64::from(furthest);
    // Before 4.0, MuJoCo leaves out a body by a sphere whose centre it doesn't turn with the body (its issue 3731). So
    // the body is where that sum gives the right centre, for as long as this takes.
    let model = data.model();
    let turned: Vec<[f64; 3]> = (0..data.xipos().len())
        .map(|body| {
            let at = data.xipos()[body];
            let Ok(bvh) = usize::try_from(model.body_bvhadr()[body]) else {
                return at;
            };
            let (center, turn) = (model.bvh_aabb()[bvh], data.ximat()[body]);
            std::array::from_fn(|i| {
                let across: f64 = (0..3).map(|j| turn[3 * i + j] * center[j]).sum();
                at[i] + across - center[i]
            })
        })
        .collect();
    let real = data.xipos().to_vec();
    data.xipos_mut().copy_from_slice(&turned);
    let (geoms, distances) =
        data.multi_ray(&from, &directions, None, true, Some(mount), furthest, None);
    data.xipos_mut().copy_from_slice(&real);
    let hits = geoms.iter().zip(distances).zip(rays);
    hits.map(|((geom, along), ray)| {
        let along = along as f32;
        (geom.is_some() && along <= reach_m * ray.length()).then_some(along)
    })
    .collect()
}

/// Distance along a ray to the first geom not in `own` bodies, within `max`. `mount` is the body
/// the ray starts on.
pub(super) fn cast(
    data: &mut Data,
    origin: Vec3,
    dir: Vec3,
    max: f32,
    mount: usize,
    own: &HashSet<usize>,
) -> Option<f32> {
    let mut travelled = 0.0;
    for _ in 0..8 {
        let from = origin + dir * travelled;
        let (from, dir) = (vec_to_mj(from), vec_to_mj(dir));
        let (geom, distance) = data.ray(&from, &dir, None, true, Some(mount), None);
        let geom = geom?;
        let reach = travelled + distance as f32;
        if reach > max {
            return None;
        }
        let body = data.model().geom_bodyid()[geom] as usize;
        if !own.contains(&body) {
            return Some(reach);
        }
        travelled = reach + 1e-4;
    }
    None
}

/// Rays covering a cone, relative to its axis: the axis plus two rings.
pub(super) fn cone(fov_deg: f32) -> Vec<Quat> {
    let half_angle = (fov_deg / 2.0).to_radians();
    let ray = |yaw, pitch| Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    let mut rays = vec![ray(0.0, 0.0)];
    for (ring, count) in [(0.5, 6), (1.0, 10)] {
        for k in 0..count {
            let a = TAU * k as f32 / count as f32;
            rays.push(ray(
                half_angle * ring * a.cos(),
                half_angle * ring * a.sin(),
            ));
        }
    }
    rays
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    #[test]
    fn rays_together_find_what_each_finds_alone() {
        use rand::Rng;

        use crate::prelude::*;

        let mut app = headless_app(0);
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        for i in 0..90 {
            let mut some = |least: f32, most: f32| rng.random_range(least..most);
            let shape = match i % 3 {
                0 => Shape::Box(Vec3::new(some(0.05, 0.9), some(0.05, 0.9), some(0.05, 0.9))),
                1 => Shape::Sphere(some(0.05, 0.5)),
                _ => Shape::Cylinder {
                    radius: some(0.05, 0.4),
                    length: some(0.1, 1.0),
                },
            };
            let at = Transform::from_xyz(some(-5.0, 5.0), some(0.0, 2.0), some(-5.0, 5.0))
                .with_rotation(Quat::from_euler(
                    EulerRot::XYZ,
                    some(-3.0, 3.0),
                    some(-3.0, 3.0),
                    0.0,
                ));
            let geom = GeomDef::new(format!("{i}"), shape, 1.0, MaterialSpec::default());
            if i % 5 == 0 {
                let mut body = BodyDef::new(format!("body {i}"), JointDef::Free);
                body.geoms.push(geom);
                // A small heavy end: the middle of the body isn't its centre of mass.
                let end = GeomDef::new("end", Shape::Sphere(0.02), 1e6, MaterialSpec::default());
                body.geoms.push(end.at(Transform::from_xyz(0.6, 0.0, 0.0)));
                app.world_mut().spawn(BodyTree(body.at(at)));
            } else {
                app.world_mut().spawn((StaticGeom(geom), at));
            }
        }
        app.finish();
        app.cleanup();
        app.update();
        let mut physics = app.world_mut().resource_mut::<Physics>();
        let data = physics.data.as_mut().unwrap();
        let rays: Vec<Vec3> = (0..200)
            .map(|i| {
                Vec3::new(
                    (i % 20) as f32 / 10.0 - 1.0,
                    (i / 20) as f32 / 8.0 - 0.6,
                    -1.0,
                )
            })
            .collect();
        let mut found = 0;
        for turn in 0..12 {
            let pose = Transform::from_xyz(0.3 * turn as f32 - 2.0, 1.0, 0.4)
                .with_rotation(Quat::from_rotation_y(turn as f32));
            // From a body of its own, which isn't seen.
            for (ray, together) in rays.iter().zip(cast_together(data, pose, &rays, 3.0, 1)) {
                let (long, none) = (ray.length(), HashSet::new());
                let way = pose.rotation * *ray / long;
                let alone = cast(data, pose.translation, way, 3.0 * long, 1, &none);
                assert_eq!(together.is_some(), alone.is_some(), "{ray}");
                let (a, b) = (together.unwrap_or(0.0), alone.unwrap_or(0.0));
                assert!((a - b).abs() < 1e-5, "{a} m, not {b}");
                found += usize::from(together.is_some());
            }
        }
        assert!((300..2100).contains(&found), "{found}");
    }

    /// Overlapping Allan deviation of samples taken `dt` apart, over `m` samples.
    fn allan(x: &[f32], m: usize) -> f32 {
        let sums: Vec<f64> = std::iter::once(0.0)
            .chain(x.iter().scan(0.0, |s, &v| {
                *s += f64::from(v);
                Some(*s)
            }))
            .collect();
        let mean = |i: usize| (sums[i + m] - sums[i]) / m as f64;
        let n = x.len() + 1 - 2 * m;
        let sum: f64 = (0..n).map(|i| (mean(i + m) - mean(i)).powi(2)).sum();
        (sum / (2.0 * n as f64)).sqrt() as f32
    }

    #[test]
    fn a_still_gyro_shows_its_noise_and_its_instability() {
        let (rate_hz, noise_dps, instability_dps) = (100.0, 0.01, 0.01);
        let spec = BiasSpec {
            accel: 0.0,
            gyro: 0.0,
            accel_per_k: 0.0,
            gyro_per_k: 0.0,
            accel_instability: 0.0,
            gyro_instability: instability_dps,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut bias = ImuBias::new(&spec, &mut rng);
        // White noise as `sense` adds it, then the bias; 2000 s of a gyro lying still.
        let samples: Vec<f32> = (0..(2000.0 * rate_hz) as usize)
            .map(|_| {
                let white: f32 = rng.sample(StandardNormal);
                let (_, gyro) = bias.next(&spec, 1.0 / rate_hz, 0.0, &mut rng);
                white * noise_dps * (rate_hz / 2.0).sqrt() + gyro.x
            })
            .collect();
        // White noise of density N, one-sided, gives N/√(2τ).
        let at_1_s = allan(&samples, rate_hz as usize);
        let white = noise_dps / 2f32.sqrt();
        assert!(
            (at_1_s / white - 1.0).abs() < 0.2,
            "{at_1_s} at 1 s, {white} expected"
        );
        let floor = allan(&samples, (1.89 * BIAS_CORRELATION_S * rate_hz) as usize);
        assert!((floor / instability_dps - 1.0).abs() < 0.3, "floor {floor}");
    }

    #[test]
    fn bias_moves_with_temperature() {
        let spec = BiasSpec {
            accel: 0.0,
            gyro: 0.0,
            accel_per_k: 0.002,
            gyro_per_k: 0.001,
            accel_instability: 0.0,
            gyro_instability: 0.0,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let mut bias = ImuBias::new(&spec, &mut rng);
        let (a0, g0) = bias.next(&spec, 0.01, 0.0, &mut rng);
        let (a1, g1) = bias.next(&spec, 0.01, 20.0, &mut rng);
        assert!(((a1 - a0).abs() - Vec3::splat(0.04)).abs().max_element() < 1e-6);
        assert!(((g1 - g0).abs() - Vec3::splat(0.02)).abs().max_element() < 1e-6);
    }
}
