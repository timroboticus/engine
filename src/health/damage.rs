//! How loads add up to damage.

use std::f32::consts::PI;

use bevy::prelude::*;

use crate::catalog::{MaterialSpec, Strength};
use crate::scene::{BodyDef, GeomDef};
use crate::weather::corners;

/// Walls and infill of a print. Some models give a link no mass, as it is counted elsewhere.
const LEAST_FILLED: f32 = 0.2;
const ENDURANCE_CYCLES: f64 = 2e6;
/// A test for shocks repeats them so often (MIL-STD-883, method 2002).
const SURVIVED_SHOCKS: f64 = 30.0;

/// Share of its life that a material loses when it is once loaded with this share of its strength
/// (Basquin's and Miner's rules). Loads below its endurance cost far less, but not nothing (Haibach's rule).
pub(crate) fn fatigue(load: f32, strength: &Strength) -> f64 {
    if load >= 1.0 {
        return 1.0;
    }
    let mut exponent = f64::from(strength.fatigue_exponent);
    if load <= strength.endurance {
        exponent = 2.0 * exponent - 1.0;
    }
    f64::from(load / strength.endurance).powf(exponent) / ENDURANCE_CYCLES
}

/// The change of speed (m/s) in a half sine of this peak (g) and length (ms).
pub(crate) fn shock_mps((peak_g, length_ms): (f32, f32)) -> f32 {
    2.0 / PI * peak_g * 9.81 * length_ms / 1000.0
}

/// Share of its life that a part loses in a shock of this share of what it survives. The exponent is that of
/// solder joints, an estimate.
pub(crate) fn shocked(share: f32) -> f64 {
    if share < 0.1 {
        return 0.0;
    }
    f64::from(share).powi(6) / SURVIVED_SHOCKS
}

/// Finds the peaks of a load: a load counts once it has fallen to half.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Peaks(f32);

impl Peaks {
    pub fn next(&mut self, load: f32) -> Option<f32> {
        if load >= 0.5 * self.0 {
            self.0 = self.0.max(load);
            return None;
        }
        Some(std::mem::replace(&mut self.0, load))
    }
}

/// Where a link would break.
#[derive(Clone, Debug)]
pub(crate) struct Section {
    pub area_m2: f32,
    /// Against bending the weak way.
    modulus_m3: f32,
    pub material: MaterialSpec,
}

/// Middle and full size of the box around a geom, in the frame of its body.
pub(crate) fn bounds(geom: &GeomDef) -> Option<(Vec3, Vec3)> {
    let points: Vec<Vec3> = corners(geom).into_iter().flatten().collect();
    let low = points.iter().copied().reduce(Vec3::min)?;
    let high = points.iter().copied().reduce(Vec3::max)?;
    Some(((low + high) / 2.0, high - low))
}

pub(crate) fn solid(geom: &&GeomDef) -> bool {
    geom.collides || geom.mass_kg > 0.0
}

/// The shapes that hold a body together: the solid ones, without the parts that it carries unless it has
/// nothing else. A bearing on a hinge carries the load into the link; it is not a beam of steel.
pub(crate) fn structure(body: &BodyDef) -> impl Iterator<Item = &GeomDef> {
    let only_parts = body.geoms.iter().filter(solid).all(|g| g.carried);
    body.geoms
        .iter()
        .filter(solid)
        .filter(move |g| only_parts || !g.carried)
}

impl Section {
    /// Of the piece of `body` that is nearest to `point`: across its longest side, through as much material as
    /// its weight tells. `own_kg` is what the body weighs without the parts in it.
    pub fn near(body: &BodyDef, point: Vec3, own_kg: f32) -> Option<Self> {
        let boxes: Vec<_> = structure(body)
            .filter_map(|g| Some((g, bounds(g)?)))
            .collect();
        let away = |&(middle, size): &(Vec3, Vec3)| {
            ((point - middle).abs() - size / 2.0)
                .max(Vec3::ZERO)
                .length()
        };
        let (geom, (_, size)) = boxes.iter().min_by(|a, b| {
            let larger = b.1.1.element_product().total_cmp(&a.1.1.element_product());
            away(&a.1).total_cmp(&away(&b.1)).then(larger)
        })?;
        let density = geom.material.density_kg_m3.max(100.0);
        let filled = if geom.mass_kg > 0.0 {
            geom.mass_kg / (density * size.element_product())
        } else {
            let volume: f32 = boxes.iter().map(|b| b.1.1.element_product()).sum();
            own_kg / (density * volume)
        };
        let filled = filled.clamp(LEAST_FILLED, 1.0);
        let mut sides = size.to_array();
        sides.sort_by(f32::total_cmp);
        let [thin, wide, _] = sides;
        Some(Self {
            area_m2: thin * wide * filled,
            modulus_m3: wide * thin * thin / 6.0 * filled,
            material: geom.material.clone(),
        })
    }

    /// Highest stress as a share of the strength at 23 °C.
    pub fn load(&self, force_n: f32, moment_nm: f32) -> f32 {
        let strength = self.material.strength.unwrap_or_default();
        let stress_pa = force_n / self.area_m2 + moment_nm / self.modulus_m3;
        stress_pa / (strength.tensile_mpa * 1e6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fatigue_follows_the_curve_of_printed_pla() {
        let pla = Strength {
            endurance: 0.1,
            fatigue_exponent: 5.5,
            ..default()
        };
        assert!((fatigue(0.05, &pla) * 2e6 - 0.5f64.powi(10)).abs() < 1e-6);
        assert!((fatigue(0.2, &pla) * 2e6 - 2f64.powf(5.5)).abs() < 1e-3);
        assert_eq!(fatigue(1.0, &pla), 1.0);
    }

    #[test]
    fn peaks_count_once() {
        let mut peaks = Peaks::default();
        let found: Vec<f32> = [0.1, 0.5, 0.4, 0.1, 0.1, 0.3, 0.0]
            .into_iter()
            .filter_map(|load| peaks.next(load))
            .collect();
        assert_eq!(found, [0.5, 0.3]);
    }

    #[test]
    fn electronics_survive_a_fall_from_their_test() {
        assert!((shock_mps((1500.0, 0.5)) - 4.68).abs() < 0.01);
    }

    #[test]
    fn a_bearing_at_the_hinge_is_not_the_links_section() {
        use crate::scene::{JointDef, Shape};
        let made_of = |id: &str| MaterialSpec {
            id: id.into(),
            density_kg_m3: 1000.0,
            ..default()
        };
        let mut arm = BodyDef::new("arm", JointDef::hinge(Vec3::X));
        let bar = Shape::Box(Vec3::new(0.01, 0.01, 0.1));
        let bar = GeomDef::new("bar", bar, 0.01, made_of("pla"));
        arm.geoms.push(bar.at(Transform::from_xyz(0.0, 0.0, -0.05)));
        let mut bearing = GeomDef::new(
            "bearing",
            Shape::Box(Vec3::splat(0.019)),
            0.009,
            made_of("steel"),
        );
        bearing.carried = true;
        arm.geoms.push(bearing);
        let section = Section::near(&arm, Vec3::ZERO, 0.019).unwrap();
        assert_eq!(section.material.id, "pla");
    }
}
