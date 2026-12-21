//! The only place that knows MuJoCo is Z-up. Bevy (and our API) is Y-up with forward −Z; the two
//! frames differ by +90° about X: Bevy (x, y, z) is MuJoCo (x, −z, y).

use std::f32::consts::FRAC_PI_2;

use bevy::prelude::*;

fn to_mj_frame() -> Quat {
    Quat::from_rotation_x(FRAC_PI_2)
}

pub(crate) fn vec_to_mj(v: Vec3) -> [f64; 3] {
    [v.x as f64, -v.z as f64, v.y as f64]
}

pub(crate) fn vec_from_mj(v: &[f64; 3]) -> Vec3 {
    Vec3::new(v[0] as f32, v[2] as f32, -v[1] as f32)
}

/// For cloth, which MuJoCo doesn't simulate: single precision both ways.
pub(crate) fn point_to_mj(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

pub(crate) fn point_from_mj(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

/// A symmetric matrix as MuJoCo lists it: the diagonal, then xy, xz and yz.
pub(crate) fn inertia_to_mj(m: Mat3) -> [f64; 6] {
    let c = Mat3::from_quat(to_mj_frame());
    let m = c * m * c.transpose();
    [
        m.x_axis.x, m.y_axis.y, m.z_axis.z, m.y_axis.x, m.z_axis.x, m.z_axis.y,
    ]
    .map(f64::from)
}

/// MuJoCo quaternions are (w, x, y, z).
pub(crate) fn quat_to_mj(q: Quat) -> [f64; 4] {
    let c = to_mj_frame();
    let q = c * q * c.inverse();
    [q.w as f64, q.x as f64, q.y as f64, q.z as f64]
}

pub(crate) fn quat_from_mj(q: &[f64; 4]) -> Quat {
    let c = to_mj_frame();
    let q = Quat::from_xyzw(q[1] as f32, q[2] as f32, q[3] as f32, q[0] as f32).normalize();
    c.inverse() * q * c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_up_is_up() {
        let v = Vec3::new(1.0, 2.0, 3.0);
        assert!(vec_from_mj(&vec_to_mj(v)).abs_diff_eq(v, 1e-6));
        assert_eq!(vec_to_mj(Vec3::Y), [0.0, 0.0, 1.0]);
        let q = Quat::from_euler(EulerRot::YXZ, 0.3, -0.7, 1.1);
        assert!(quat_from_mj(&quat_to_mj(q)).abs_diff_eq(q, 1e-5));
        // Rotating a vector commutes with the frame change.
        let rotated = vec_to_mj(q * v);
        let c = to_mj_frame();
        let mj_q = c * q * c.inverse();
        let mj_v = mj_q * Vec3::new(1.0, -3.0, 2.0);
        assert!(
            Vec3::new(rotated[0] as f32, rotated[1] as f32, rotated[2] as f32)
                .abs_diff_eq(mj_v, 1e-5)
        );
    }
}
