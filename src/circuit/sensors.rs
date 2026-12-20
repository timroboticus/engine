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
use crate::mj::{quat_from_mj, vec_from_mj, vec_to_mj};
use crate::sim::Data;
use crate::weather::optical_range_m;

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

    pub(super) fn sense(&mut self, data: &mut Data, rng: &mut ChaCha8Rng) {
        let now = self.state.time_s;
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
            let reach_m = optical_range_m(max_range_m, haze);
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
            let reading = nearest.map(|d| {
                let noise: f32 = rng.sample(StandardNormal);
                let noisy = d * (1.0 + noise_fraction * noise);
                ((noisy / resolution_m).round() * resolution_m).clamp(min_range_m, max_range_m)
            });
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
            let accel = (read(accel_adr) + noise() * accel_noise_g_per_sqrt_hz * g * bandwidth)
                .clamp(
                    Vec3::splat(-accel_range_g * g),
                    Vec3::splat(accel_range_g * g),
                );
            let gyro_limit = gyro_range_dps.to_radians();
            let gyro = (read(gyro_adr)
                + noise() * gyro_noise_dps_per_sqrt_hz.to_radians() * bandwidth)
                .clamp(Vec3::splat(-gyro_limit), Vec3::splat(gyro_limit));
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
                let reach_m = optical_range_m(depth.max_range_m, self.haze_per_m);
                let (wide, high) = (half(depth.fov_deg.0), half(depth.fov_deg.1));
                let across = |i: u32, n: u32| (2 * i + 1) as f32 / n as f32 - 1.0;
                let pixels = (0..format.height)
                    .flat_map(|row| (0..format.width).map(move |column| (column, row)));
                let distances_m = pixels
                    .map(|(column, row)| {
                        let (x, y) = (across(column, format.width), across(row, format.height));
                        let ray = Vec3::new(x * wide, -y * high, -1.0);
                        let stretch = ray.length();
                        let hit = cast(
                            data,
                            pose.translation,
                            pose.rotation * ray / stretch,
                            reach_m * stretch,
                            body,
                            // It also sees the robot itself, all but what it is mounted on.
                            &HashSet::new(),
                        );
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
                let total = self.state.encoder_counts.entry(encoder.part).or_insert(0);
                let before = (encoder.last_angle * encoder.counts_per_rad).floor() as i64;
                let after = (angle * encoder.counts_per_rad).floor() as i64;
                *total += after - before;
            }
            encoder.last_angle = angle;
        }
    }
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
