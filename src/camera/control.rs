//! Automatic exposure and white balance, after libcamera's algorithms for the Raspberry Pi
//! (`agc_channel.cpp`, `awb_bayes.cpp`).

use std::collections::VecDeque;

use bevy::math::Vec3;

use super::spec::{CameraSpec, LUMA};

/// The picture is measured in this many zones.
pub(crate) const ZONES: (usize, usize) = (32, 18);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraSettings {
    pub exposure_s: f32,
    pub gain: f32,
    /// Of the light the picture is corrected for.
    pub color_temperature_k: f32,
}

const EXPOSURE_SPEED: f32 = 0.2;
/// The brightest parts should reach this level.
const BRIGHT_TARGET: f32 = 0.5;
/// Cut at once, on top of the gradual change, when the picture is blown out.
const FAST_REDUCE: f32 = 0.4;
const STABLE: f32 = 0.02;
const WHITE_SPEED: f32 = 0.05;
const WHITE_PERIOD: u32 = 10;
/// Zones further from white than this (squared) all count the same.
const WHITE_LIMIT: f32 = 0.2;
const WHITE_RANGE_K: (f32, f32) = (2500.0, 7700.0);

#[derive(Clone, Debug, Default)]
pub(crate) struct AutoControl {
    current: Option<CameraSettings>,
    queue: VecDeque<CameraSettings>,
    /// Filtered exposure time × gain.
    total: f32,
    white_k: f32,
    white_target_k: f32,
    frames: u32,
}

impl AutoControl {
    /// For the next picture. A measurement takes effect two pictures later, as on the sensor.
    pub fn next(&mut self) -> Option<CameraSettings> {
        if self.queue.len() >= 2 {
            self.current = self.queue.pop_front();
        }
        self.current
    }

    /// Takes settings a camera that has been on for a while would have.
    pub fn start(&mut self, settings: CameraSettings) {
        self.total = settings.exposure_s * settings.gain;
        self.white_k = settings.color_temperature_k;
        self.white_target_k = settings.color_temperature_k;
        self.current = Some(settings);
        self.queue.clear();
        self.frames = 0;
    }

    /// `zones` are the levels of a picture taken with `used`.
    pub fn update(
        &mut self,
        spec: &CameraSpec,
        max_exposure_s: f32,
        used: CameraSettings,
        zones: &[Vec3],
    ) {
        self.frames += 1;
        if self.frames.is_multiple_of(WHITE_PERIOD)
            && let Some(kelvin) = white_balance(spec, zones)
        {
            self.white_target_k = kelvin;
        }
        self.white_k += WHITE_SPEED * (self.white_target_k - self.white_k);

        let (target, blown_out) = self.target_exposure(spec, max_exposure_s, used, zones);
        if (target / self.total - 1.0).abs() > STABLE {
            let near = (0.8..1.2).contains(&(self.total / target));
            let speed = if near {
                EXPOSURE_SPEED.sqrt()
            } else {
                EXPOSURE_SPEED
            };
            self.total += speed * (target - self.total);
        }
        let total = if blown_out {
            FAST_REDUCE * self.total
        } else {
            self.total
        };
        self.queue
            .push_back(divide(spec, max_exposure_s, total, self.white_k));
    }

    /// Exposure time × gain that would suit the scene, and whether so much of the picture is full
    /// that this can only be a guess.
    fn target_exposure(
        &self,
        spec: &CameraSpec,
        max_exposure_s: f32,
        used: CameraSettings,
        zones: &[Vec3],
    ) -> (f32, bool) {
        let (r, b) = spec.white(used.color_temperature_k);
        let balance = Vec3::new(1.0 / r, 1.0, 1.0 / b);
        let weights = zone_weights(spec);
        let mean_at = |gain: f32| {
            let lit = |z: &Vec3| (*z * gain).min(Vec3::splat(spec.clip_level)) * balance;
            let sum: f32 = zones
                .iter()
                .zip(&weights)
                .map(|(z, w)| w * lit(z).dot(LUMA))
                .sum();
            sum / weights.iter().sum::<f32>()
        };
        let mut gain = 1.0;
        for _ in 0..8 {
            let extra = (spec.exposure_target / (mean_at(gain) + 0.001)).min(10.0);
            gain *= extra;
            if extra < 1.01 {
                break;
            }
        }
        // The brightest 2% should at least reach half of the range.
        let mut luma: Vec<f32> = zones.iter().map(|z| z.dot(LUMA)).collect();
        luma.sort_by(f32::total_cmp);
        let top = &luma[luma.len() * 98 / 100..];
        let bright = top.iter().sum::<f32>() / top.len() as f32;
        let needed = BRIGHT_TARGET / bright.max(1e-4);
        let blown_out = needed > gain && needed < BRIGHT_TARGET.sqrt();
        gain = gain.max(needed);

        let (_, max_gain) = *spec.exposure_stages.last().expect("checked");
        let target = (used.exposure_s * used.gain * gain).min(max_exposure_s * max_gain);
        (target, blown_out)
    }
}

/// Settles on a still scene whose brightness is known without any clipping: `zones` are levels
/// per second of exposure at gain 1.
pub(crate) fn settle(spec: &CameraSpec, max_exposure_s: f32, zones: &[Vec3]) -> CameraSettings {
    let mut settings = CameraSettings {
        exposure_s: 0.001,
        gain: 1.0,
        color_temperature_k: white_balance(spec, zones).unwrap_or(5000.0),
    };
    let control = AutoControl::default();
    for _ in 0..20 {
        let seen: Vec<Vec3> = zones
            .iter()
            .map(|z| (*z * settings.exposure_s * settings.gain).min(Vec3::splat(spec.clip_level)))
            .collect();
        let (total, _) = control.target_exposure(spec, max_exposure_s, settings, &seen);
        settings = divide(spec, max_exposure_s, total, settings.color_temperature_k);
    }
    settings
}

/// Splits exposure time × gain along the camera's stages.
fn divide(spec: &CameraSpec, max_exposure_s: f32, total: f32, kelvin: f32) -> CameraSettings {
    let limit = |s: f32| s.clamp(spec.min_exposure_s, max_exposure_s);
    let (first_s, first_gain) = spec.exposure_stages[0];
    let (mut exposure_s, mut gain) = (limit(first_s), first_gain);
    for &(stage_s, stage_gain) in &spec.exposure_stages[1..] {
        if exposure_s * gain >= total {
            break;
        }
        exposure_s = limit(total / gain).min(limit(stage_s));
        if exposure_s * gain < total {
            gain = (total / exposure_s).min(stage_gain);
        }
    }
    CameraSettings {
        exposure_s,
        gain,
        color_temperature_k: kelvin,
    }
}

fn zone_weights(spec: &CameraSpec) -> Vec<f32> {
    let side = spec.metering_weights.len().isqrt();
    (0..ZONES.0 * ZONES.1)
        .map(|i| {
            if side == 0 {
                return 1.0;
            }
            let (x, y) = (i % ZONES.0, i / ZONES.0);
            spec.metering_weights[y * side / ZONES.1 * side + x * side / ZONES.0]
        })
        .collect()
}

/// The light in which the most zones would look grey. `None` when it is too dark to tell.
fn white_balance(spec: &CameraSpec, zones: &[Vec3]) -> Option<f32> {
    let colors: Vec<(f32, f32)> = zones
        .iter()
        .filter(|z| z.y > 1e-3 && z.max_element() < 0.9 * spec.clip_level)
        .map(|z| (z.x / z.y, z.z / z.y))
        .collect();
    if colors.len() < 16 {
        return None;
    }
    let misfit = |kelvin: f32| -> f32 {
        let (r, b) = spec.white(kelvin);
        let off = |&(zr, zb): &(f32, f32)| {
            ((zr / r - 1.0).powi(2) + (zb / b - 1.0).powi(2)).min(WHITE_LIMIT)
        };
        colors.iter().map(off).sum()
    };
    let (low, high) = WHITE_RANGE_K;
    (0..=52)
        .map(|i| low + (high - low) * i as f32 / 52.0)
        .min_by(|a, b| misfit(*a).total_cmp(&misfit(*b)))
}
