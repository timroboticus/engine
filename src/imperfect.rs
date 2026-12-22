//! Ways in which real hardware falls short of its ideal (ADR 0038). Each is off by default; with all off, a world gives
//! the same signals, bit for bit, as without this module.

use bevy::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::sim::PHYSICS_HZ;

/// Which imperfections of real hardware the simulation has. Set it before the arena and the robots are spawned.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct Imperfections {
    /// Things bounce as their materials' `restitution` says.
    pub bounce: bool,
    /// IMUs, range sensors and encoders have their datasheets' offsets, drift with temperature and random walk.
    pub sensor_bias: bool,
    /// Commands and readings take the time that their bytes need on a servo or CAN bus. `Some(share)` of the
    /// messages is lost; a lost one leaves the last value in place.
    pub bus: Option<f32>,
    /// Gears have play between motor and joint, which grows as they wear.
    pub gear_play: bool,
    /// Dust settles on lenses and on the windows of range sensors.
    pub lens_dust: bool,
}

/// Random numbers of the imperfections, each from a stream of its own so that turning one on changes nothing else.
#[derive(Resource)]
pub struct ImperfectRng {
    pub(crate) bias: ChaCha8Rng,
    pub(crate) bus: ChaCha8Rng,
    pub(crate) dust: ChaCha8Rng,
}

impl ImperfectRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            bias: ChaCha8Rng::seed_from_u64(seed ^ 0xB1A5),
            bus: ChaCha8Rng::seed_from_u64(seed ^ 0xB05),
            dust: ChaCha8Rng::seed_from_u64(seed ^ 0xD057),
        }
    }
}

/// How fast something comes back off a damped spring that only pushes, as a share of how fast it came: it leaves
/// when the spring and the damper together no longer push, before the spring is back to its length, so faster than
/// the damped oscillation alone gives (e^(−ζπ/√(1−ζ²))).
pub fn restitution(damping_ratio: f64) -> f64 {
    let z = damping_ratio.min(1.0 - 1e-9);
    let q = (1.0 - z * z).sqrt();
    let s = std::f64::consts::PI - (2.0 * z * q).atan2(1.0 - 2.0 * z * z);
    (-z * s / q).exp() * ((z / q) * s.sin() - s.cos())
}

/// Damping ratio of a contact that sends things back with `restitution` of their speed. 1, as without bounce, for
/// materials that bounce less than that gives (about 0.135).
pub fn damping_ratio(restitution_wanted: f32) -> f64 {
    let e = f64::from(restitution_wanted).clamp(0.0, 0.99);
    if e <= restitution(1.0) {
        return 1.0;
    }
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..60 {
        let mid = (low + high) / 2.0;
        if restitution(mid) > e {
            low = mid;
        } else {
            high = mid;
        }
    }
    (low + high) / 2.0
}

/// Stiffness (1/s²) and damping (1/s) of a contact of a material that bounces with `restitution`, in MuJoCo's direct
/// form: those of a time constant τ and damping ratio ζ, with τ = max(4 steps, 3 steps / ζ). Its stiffness 1/(τζ)² is
/// never below that of the contact without bounce (τ = 4 steps, ζ = 1), and τζ is never below 3 steps: at 2 the steps
/// themselves added up to 40 % to how high things bounced.
///
/// MuJoCo gives two shapes in the direct form the larger stiffness and the larger damping of the two, where it would
/// average time constants and damping ratios. Averages let a bouncy material soften a hard one: a humanoid's rubber
/// feet went further into the floor.
pub fn contact(restitution: f32) -> (f64, f64) {
    let step = 1.0 / PHYSICS_HZ;
    let z = damping_ratio(restitution);
    let tau = (4.0 * step).max(3.0 * step / z);
    (1.0 / (tau * z).powi(2), 2.0 / tau)
}

/// How fast things leave a contact of two materials, as a share of how fast they came.
pub fn mixed_restitution(a: f32, b: f32) -> f64 {
    let ((ka, ba), (kb, bb)) = (contact(a), contact(b));
    let (k, b) = (ka.max(kb), ba.max(bb));
    restitution(b / (2.0 * k.sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damping_ratio_gives_back_the_restitution() {
        for e in [0.2f32, 0.5, 0.8] {
            assert!((restitution(damping_ratio(e)) - f64::from(e)).abs() < 1e-6);
        }
        assert_eq!(damping_ratio(0.0), 1.0);
        // Without the push that stops, the oscillation alone.
        let z: f64 = 0.215;
        let alone = (-z * std::f64::consts::PI / (1.0 - z * z).sqrt()).exp();
        assert!(restitution(z) > alone && restitution(z) < 1.2 * alone);
    }
}
