//! How warm parts get, and what that does to them.

use bevy::prelude::*;

/// Watts per m² and kelvin from a small warm surface to calm air, half of it by radiation. An estimate, as
/// textbooks give 5 to 10 for the air alone.
const CALM: f32 = 10.0;
pub(crate) const COPPER_PER_K: f32 = 0.0039;
/// Neodymium magnets lose this share of their field per kelvin.
pub(crate) const MAGNET_PER_K: f32 = 0.0012;
/// Temperature that datasheets are for.
pub(crate) const ROOM_C: f32 = 25.0;
/// How long things last at their highest rated temperature (IEC 60085, IEC 60216).
const RATED_LIFE_S: f64 = 20_000.0 * 3600.0;

/// From `area_m2` of a plate of this length to the air, in W/K. The wind's part is that of laminar flow along a
/// plate (Incropera), combined with calm air as for mixed convection.
pub(crate) fn to_air(area_m2: f32, length_m: f32, airflow_mps: f32) -> f32 {
    const CONDUCTIVITY: f32 = 0.0263;
    const VISCOSITY: f32 = 1.589e-5;
    const PRANDTL: f32 = 0.707;
    let reynolds = airflow_mps * length_m / VISCOSITY;
    let wind = 0.664 * reynolds.sqrt() * PRANDTL.cbrt() * CONDUCTIVITY / length_m.max(1e-3);
    (CALM.powi(3) + wind.powi(3)).cbrt() * area_m2
}

pub(crate) fn surface(size: Vec3) -> f32 {
    2.0 * (size.x * size.y + size.y * size.z + size.z * size.x)
}

/// A lump of heat capacity.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Lump {
    pub capacity_j_per_k: f32,
    pub temperature_c: f32,
}

impl Lump {
    /// Takes `heat_w` and exchanges heat with neighbours, given as (W/K, °C), for `dt`. Exact as long as the
    /// neighbours stay as they are, so it is stable for any `dt`.
    pub fn settle(&mut self, heat_w: f32, neighbours: &[(f32, f32)], dt: f32) {
        let conductance: f32 = neighbours.iter().map(|n| n.0).sum();
        if conductance <= 0.0 {
            self.temperature_c += heat_w * dt / self.capacity_j_per_k;
            return;
        }
        let inflow: f32 = neighbours.iter().map(|n| n.0 * n.1).sum();
        let settled = (inflow + heat_w) / conductance;
        let gone = -(-dt * conductance / self.capacity_j_per_k).exp_m1();
        self.temperature_c += (settled - self.temperature_c) * gone;
    }
}

/// Share of its life that something loses in `dt`: life halves for every 10 K (Montsinger's rule).
pub(crate) fn ageing(temperature_c: f32, max_c: f32, dt: f32) -> f64 {
    let halvings = f64::from(temperature_c - max_c) / 10.0;
    halvings.min(60.0).exp2() * f64::from(dt) / RATED_LIFE_S
}

/// Share of its strength at 23 °C that a material has.
pub(crate) fn softened(temperature_c: f32, softens_c: f32) -> f32 {
    (1.0 - 0.9 * (temperature_c - 23.0) / (softens_c - 23.0)).clamp(0.05, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lumps_settle_and_keep_energy() {
        let mut lump = Lump {
            capacity_j_per_k: 20.0,
            temperature_c: 25.0,
        };
        lump.settle(10.0, &[(1e-3, 25.0)], 1.0);
        assert!((lump.temperature_c - 25.5).abs() < 1e-2);
        lump.settle(10.0, &[(0.5, 25.0)], 1e6);
        assert!((lump.temperature_c - 45.0).abs() < 1e-3);
    }

    #[test]
    fn ten_kelvin_halve_a_life() {
        let hour = |c| ageing(c, 130.0, 3600.0);
        assert!((hour(130.0) - 1.0 / 20_000.0).abs() < 1e-9);
        assert!((hour(140.0) / hour(130.0) - 2.0).abs() < 1e-6);
    }
}
