//! What a camera part is made of, as found in datasheets and the maker's calibration.

use bevy::math::{Mat3, Vec3};
use serde::Deserialize;

use crate::catalog::interpolate;

/// Signal levels are fractions of the sensor's full digital range, above black.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CameraSpec {
    /// Pin of its ribbon or USB cable, which must reach a computer.
    pub interface: String,
    pub focal_length_mm: f32,
    pub f_number: f32,
    /// Distance in perfect focus. The lens doesn't move.
    pub focus_m: f32,
    pub sensor_size_mm: (f32, f32),
    pub sensor_px: (u32, u32),
    /// Horizontal, vertical and diagonal angle of view.
    pub fov_deg: (f32, f32, f32),
    /// From reading the first row to reading the last.
    pub readout_s: f32,
    pub min_exposure_s: f32,
    /// Auto exposure raises the exposure time (s) and the gain in turn along these stages.
    pub exposure_stages: Vec<(f32, f32)>,
    /// Mean brightness auto exposure aims for.
    pub exposure_target: f32,
    /// Weights of a square grid over the picture, row by row. Uniform when empty.
    #[serde(default)]
    pub metering_weights: Vec<f32>,
    pub calibration: Calibration,
    /// Noise of one sensor pixel at gain 1: standard deviation = slope · √level.
    pub noise_slope: f32,
    /// Noise of one sensor pixel in the dark, at gain 1.
    pub read_noise: f32,
    /// Where a pixel is full.
    pub clip_level: f32,
    /// Gain that makes up for the lens' darker corners, against the distance from the center
    /// (1 in the corners).
    pub shading: Vec<(f32, f32)>,
    /// Part of the shading that the processing corrects.
    pub shading_correction: f32,
    /// What a white surface reads: (color temperature, red/green, blue/green).
    pub white_points: Vec<(f32, f32, f32)>,
    /// From white-balanced sensor colours to linear sRGB, row by row, per color temperature.
    pub color_matrices: Vec<(f32, [f32; 9])>,
    pub tone_curve: Vec<(f32, f32)>,
    /// Part of all light entering the lens that scatters over the picture.
    pub glare: f32,
    /// From the end of the exposure until a program has the picture.
    pub delay_s: f32,
    /// For cameras that also measure distances.
    #[serde(default)]
    pub depth: Option<DepthSpec>,
}

/// Depth from two imagers, which sees as far as light lets them find the same spot twice.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct DepthSpec {
    /// Horizontal and vertical angle of view.
    pub fov_deg: (f32, f32),
    pub min_range_m: f32,
    pub max_range_m: f32,
    pub max_rate_hz: f32,
    /// Standard deviation at 1 m, as a fraction of the distance. It grows with the distance.
    pub noise_fraction_at_1_m: f32,
    /// From measuring until a program has the picture.
    pub delay_s: f32,
}

/// A photographed grey card that reflects 18% of the light.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Calibration {
    pub lux: f32,
    pub exposure_s: f32,
    pub gain: f32,
    pub level: f32,
}

/// Daylight, for which white is (1, 1, 1) in sRGB.
const D65_K: f32 = 6500.0;

/// Rec. 601 luma, as the camera's exposure control uses.
pub(crate) const LUMA: Vec3 = Vec3::new(0.299, 0.587, 0.114);

impl CameraSpec {
    pub(crate) fn check(&self) -> Result<(), &'static str> {
        if self.exposure_stages.is_empty() {
            return Err("has no exposure stages");
        }
        if self.white_points.is_empty() || self.color_matrices.is_empty() {
            return Err("has no colour calibration");
        }
        if self.shading.is_empty() || self.tone_curve.is_empty() {
            return Err("has no shading or tone curve");
        }
        let side = self.metering_weights.len().isqrt();
        if side * side != self.metering_weights.len() {
            return Err("has metering weights that don't form a square");
        }
        Ok(())
    }

    /// Red/green and blue/green of white.
    pub(crate) fn white(&self, kelvin: f32) -> (f32, f32) {
        let curve = |pick: fn(&(f32, f32, f32)) -> f32| {
            let table: Vec<_> = self.white_points.iter().map(|p| (p.0, pick(p))).collect();
            interpolate(&table, kelvin)
        };
        (curve(|p| p.1), curve(|p| p.2))
    }

    pub(crate) fn color_matrix(&self, kelvin: f32) -> Mat3 {
        let cell = |i: usize| {
            let table: Vec<_> = self.color_matrices.iter().map(|m| (m.0, m.1[i])).collect();
            interpolate(&table, kelvin)
        };
        Mat3::from_cols_array(&std::array::from_fn(cell)).transpose()
    }

    /// From linear sRGB luminance (cd/m²) to the level of red, green and blue sensor pixels, per
    /// second of exposure at gain 1. The processing must undo it in daylight, which determines
    /// the colours; the photographed grey card determines the scale.
    pub(crate) fn sensitivity(&self) -> Mat3 {
        let (r, b) = self.white(D65_K);
        let response =
            Mat3::from_diagonal(Vec3::new(r, 1.0, b)) * self.color_matrix(D65_K).inverse();
        let card = self.calibration;
        let luminance = 0.18 * card.lux / std::f32::consts::PI;
        let level = (response * Vec3::ONE).dot(LUMA) * luminance * card.exposure_s * card.gain;
        response * (card.level / level)
    }

    /// Angle from the axis against the distance r (mm) on the sensor, as a·r + b·r³ + c·r⁵ + d·r⁷.
    /// `a` is the focal length's; the others meet the published angles of view.
    pub(crate) fn lens_polynomial(&self) -> [f32; 4] {
        let (w, h) = self.sensor_size_mm;
        let a = 1.0 / self.focal_length_mm;
        let points = [
            (h / 2.0, self.fov_deg.1),
            (w / 2.0, self.fov_deg.0),
            (w.hypot(h) / 2.0, self.fov_deg.2),
        ];
        let rows = points.map(|(r, _)| Vec3::new(r.powi(3), r.powi(5), r.powi(7)));
        let rest = points.map(|(r, fov)| (fov / 2.0).to_radians() - a * r);
        let solved = Mat3::from_cols(rows[0], rows[1], rows[2])
            .transpose()
            .inverse()
            * Vec3::from(rest);
        [a, solved.x, solved.y, solved.z]
    }
}
