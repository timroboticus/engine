//! MuJoCo's geoms as cloth sees them: shapes with a signed distance, where they are and how they move.
//! In MuJoCo's frame (Z-up), as the cloth is simulated.

use bevy::math::{Mat3, Vec3, Vec4};
use mujoco_rs::prelude::*;

use crate::sim::Data;

#[derive(Clone, Debug)]
pub(crate) enum Form {
    Plane,
    Sphere(f32),
    Capsule {
        radius: f32,
        half: f32,
    },
    Cylinder {
        radius: f32,
        half: f32,
    },
    Box(Vec3),
    /// Planes of a convex hull: outward normal and offset.
    Hull(Vec<Vec4>),
}

#[derive(Clone, Debug)]
pub(crate) struct Collider {
    pub geom: usize,
    pub body: usize,
    pub form: Form,
    pub rbound: f32,
    pub friction: f32,
    /// Its friction counts alone, as on a dusty floor.
    pub first: bool,
    /// Fingers: they touch the cloth between its points too.
    pub grips: bool,
    /// Fixed to the world.
    pub fixed: bool,
}

/// A collider where it is in this step.
#[derive(Clone, Debug)]
pub(crate) struct Placed {
    pub collider: usize,
    pub pos: Vec3,
    pub rot: Mat3,
    pub velocity: Vec3,
    pub spin: Vec3,
    pub awake: bool,
    pub moving: bool,
}

impl Placed {
    pub fn surface_velocity(&self, at: Vec3) -> Vec3 {
        self.velocity + self.spin.cross(at - self.pos)
    }
}

pub(crate) fn colliders(model: &MjModel) -> Vec<Collider> {
    let ngeom = model.ffi().ngeom as usize;
    let mut out = Vec::new();
    for g in 0..ngeom {
        if model.geom_contype()[g] == 0 && model.geom_conaffinity()[g] == 0 {
            continue;
        }
        let size = model.geom_size()[g].map(|s| s as f32);
        let form = match model.geom_type()[g] {
            MjtGeomBase::mjGEOM_PLANE => Form::Plane,
            MjtGeomBase::mjGEOM_SPHERE => Form::Sphere(size[0]),
            MjtGeomBase::mjGEOM_CAPSULE => Form::Capsule {
                radius: size[0],
                half: size[1],
            },
            MjtGeomBase::mjGEOM_CYLINDER => Form::Cylinder {
                radius: size[0],
                half: size[1],
            },
            MjtGeomBase::mjGEOM_BOX | MjtGeomBase::mjGEOM_ELLIPSOID => {
                Form::Box(Vec3::from_array(size))
            }
            MjtGeomBase::mjGEOM_MESH => hull(model, model.geom_dataid()[g] as usize),
            _ => continue,
        };
        let body = model.geom_bodyid()[g] as usize;
        out.push(Collider {
            geom: g,
            body,
            form,
            rbound: model.geom_rbound()[g] as f32,
            friction: model.geom_friction()[g][0] as f32,
            first: model.geom_priority()[g] > 0,
            grips: model.geom_condim()[g] == 4,
            fixed: model.body_weldid()[body] == 0,
        });
    }
    out
}

/// The faces of the convex hull that MuJoCo computed for collisions, merged where they lie in one plane.
fn hull(model: &MjModel, mesh: usize) -> Form {
    let first = model.mesh_vertadr()[mesh] as usize;
    let count = model.mesh_vertnum()[mesh] as usize;
    let verts: Vec<Vec3> = model.mesh_vert()[first..first + count]
        .iter()
        .map(|v| Vec3::from_array(*v))
        .collect();
    let center = verts.iter().copied().sum::<Vec3>() / count.max(1) as f32;
    let at = model.mesh_graphadr()[mesh];
    let mut planes: Vec<Vec4> = Vec::new();
    if at >= 0 {
        let graph = &model.mesh_graph()[at as usize..];
        let (nv, nf) = (graph[0] as usize, graph[1] as usize);
        let faces = &graph[2 + 3 * nv + 3 * nf..2 + 3 * nv + 6 * nf];
        for f in faces.chunks(3) {
            let [a, b, c] = [0, 1, 2].map(|k| verts[f[k] as usize]);
            let mut n = (b - a).cross(c - a).normalize_or_zero();
            if n == Vec3::ZERO {
                continue;
            }
            if n.dot(a - center) < 0.0 {
                n = -n;
            }
            let plane = n.extend(n.dot(a));
            if !planes
                .iter()
                .any(|p| p.truncate().dot(n) > 0.9999 && (p.w - plane.w).abs() < 1e-4)
            {
                planes.push(plane);
            }
        }
    }
    if planes.is_empty() {
        let low = verts.iter().copied().fold(Vec3::INFINITY, Vec3::min);
        let high = verts.iter().copied().fold(Vec3::NEG_INFINITY, Vec3::max);
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            planes.push(axis.extend(axis.dot(high)));
            planes.push((-axis).extend(-axis.dot(low)));
        }
    }
    Form::Hull(planes)
}

/// The face of a box through which the way from `from` to `to` enters it, if it does.
fn entered(half: Vec3, from: Vec3, to: Vec3) -> Option<Vec3> {
    let way = to - from;
    let (mut near, mut far, mut face) = (0.0f32, 1.0f32, None);
    for axis in 0..3 {
        if way[axis].abs() < 1e-12 {
            if from[axis].abs() > half[axis] {
                return None;
            }
            continue;
        }
        let a = (-half[axis] - from[axis]) / way[axis];
        let b = (half[axis] - from[axis]) / way[axis];
        let (t0, t1) = (a.min(b), a.max(b));
        if t0 > near {
            near = t0;
            let mut n = Vec3::ZERO;
            n[axis] = -way[axis].signum();
            face = Some(n);
        }
        far = far.min(t1);
        if near > far {
            return None;
        }
    }
    face
}

impl Form {
    /// Signed distance of a point in the shape's frame and the direction out of it.
    /// As [`Self::distance`], but a point that came in from outside during the step goes back out where it came
    /// in, not through the nearest face: a fast point can pass the middle of a thin box.
    pub fn distance_from(&self, q: Vec3, before: Vec3) -> (f32, Vec3) {
        let (d, n) = self.distance(q);
        if d >= 0.0 {
            // A point fast enough may have gone through a thin box within the step.
            if let Form::Box(half) = self
                && q.distance(before) > d
                && let Some(normal) = entered(*half, before, q)
            {
                let axis = normal.abs().max_position();
                return (q[axis] * normal[axis] - half[axis], normal);
            }
            return (d, n);
        }
        match self {
            Form::Box(half) => {
                let out = (before.abs() - *half) / *half;
                if out.max_element() <= 0.0 {
                    return (d, n);
                }
                let axis = if out.x >= out.y && out.x >= out.z {
                    0
                } else if out.y >= out.z {
                    1
                } else {
                    2
                };
                let mut normal = Vec3::ZERO;
                normal[axis] = before[axis].signum();
                (q[axis] * normal[axis] - half[axis], normal)
            }
            Form::Hull(planes) => {
                let entered = planes
                    .iter()
                    .map(|p| (p.truncate().dot(before) - p.w, p))
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                match entered {
                    Some((outside, p)) if outside > 0.0 => {
                        (p.truncate().dot(q) - p.w, p.truncate())
                    }
                    _ => (d, n),
                }
            }
            _ => (d, n),
        }
    }

    pub fn distance(&self, q: Vec3) -> (f32, Vec3) {
        match self {
            Form::Plane => (q.z, Vec3::Z),
            Form::Sphere(r) => {
                let len = q.length();
                (len - r, if len > 1e-9 { q / len } else { Vec3::Z })
            }
            Form::Capsule { radius, half } => {
                let axis = Vec3::new(0.0, 0.0, q.z.clamp(-half, *half));
                let d = q - axis;
                let len = d.length();
                (len - radius, if len > 1e-9 { d / len } else { Vec3::X })
            }
            Form::Cylinder { radius, half } => {
                let rho = q.truncate().length();
                let radial = if rho > 1e-9 {
                    (q.truncate() / rho).extend(0.0)
                } else {
                    Vec3::X
                };
                let (dr, dz) = (rho - radius, q.z.abs() - half);
                let up = Vec3::Z * q.z.signum();
                if dr > 0.0 && dz > 0.0 {
                    let d = radial * dr + up * dz;
                    (d.length(), d.normalize())
                } else if dr > dz {
                    (dr, radial)
                } else {
                    (dz, up)
                }
            }
            Form::Box(half) => {
                let d = q.abs() - *half;
                if d.max_element() <= 0.0 {
                    let axis = if d.x >= d.y && d.x >= d.z {
                        Vec3::X * q.x.signum()
                    } else if d.y >= d.z {
                        Vec3::Y * q.y.signum()
                    } else {
                        Vec3::Z * q.z.signum()
                    };
                    (d.max_element(), axis)
                } else {
                    let out = d.max(Vec3::ZERO) * q.signum();
                    let len = out.length();
                    (len, out / len)
                }
            }
            Form::Hull(planes) => {
                let mut best = (f32::NEG_INFINITY, Vec3::Z);
                for p in planes {
                    let d = p.truncate().dot(q) - p.w;
                    if d > best.0 {
                        best = (d, p.truncate());
                    }
                }
                best
            }
        }
    }
}

/// Where each collider near `regions` is at the end of the step that MuJoCo just took, and whether it moves.
pub(crate) fn place(
    colliders: &[Collider],
    data: &Data,
    regions: &[(Vec3, Vec3)],
    h: f32,
    out: &mut Vec<Placed>,
) {
    out.clear();
    let xpos = data.geom_xpos();
    let xmat = data.geom_xmat();
    for (i, c) in colliders.iter().enumerate() {
        let pos = Vec3::from_array(xpos[c.geom].map(|x| x as f32));
        let near = matches!(c.form, Form::Plane)
            || regions.iter().any(|(low, high)| {
                let closest = pos.clamp(*low, *high);
                closest.distance_squared(pos) <= c.rbound * c.rbound
            });
        if !near {
            continue;
        }
        let m = xmat[c.geom].map(|x| x as f32);
        // MuJoCo's matrices are row-major.
        let rot = Mat3::from_cols_array(&m).transpose();
        let awake = !c.fixed && data.body_awake()[c.body] != MjtSleepState::mjS_ASLEEP;
        let (mut velocity, mut spin) = (Vec3::ZERO, Vec3::ZERO);
        if awake {
            let v = data.object_velocity(MjtObjBase::mjOBJ_BODY, c.body, false);
            spin = Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32);
            let com = Vec3::from_array(data.xipos()[c.body].map(|x| x as f32));
            velocity = Vec3::new(v[3] as f32, v[4] as f32, v[5] as f32) + spin.cross(pos - com);
        }
        let moving = velocity.length() + spin.length() * c.rbound > 0.005;
        // MuJoCo's step leaves poses at its start; carried to its end.
        let turned = Mat3::from_axis_angle(spin.normalize_or(Vec3::Z), spin.length() * h);
        out.push(Placed {
            collider: i,
            pos: pos + velocity * h,
            rot: turned * rot,
            velocity,
            spin,
            awake,
            moving,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_of_simple_shapes() {
        let b = Form::Box(Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(b.distance(Vec3::new(0.0, 0.0, 3.5)), (0.5, Vec3::Z));
        let (d, n) = b.distance(Vec3::new(0.9, 0.0, 0.0));
        assert!((d + 0.1).abs() < 1e-6 && n == Vec3::X);
        let c = Form::Cylinder {
            radius: 0.5,
            half: 1.0,
        };
        let (d, n) = c.distance(Vec3::new(0.0, 0.7, 0.0));
        assert!((d - 0.2).abs() < 1e-6 && n == Vec3::Y);
        let hull = Form::Hull(vec![
            Vec4::new(0.0, 0.0, 1.0, 1.0),
            Vec4::new(0.0, 0.0, -1.0, 1.0),
        ]);
        assert_eq!(hull.distance(Vec3::new(5.0, 5.0, 0.5)), (-0.5, Vec3::Z));
    }
}
