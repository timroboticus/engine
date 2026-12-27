//! Detailed objects: triangles with pictures on them, and convex pieces for collisions.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bevy::prelude::*;

pub(crate) fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A square picture on a surface: sRGB with alpha, row by row from the top. Where alpha is below
/// one half there is a hole.
#[derive(Debug)]
pub struct Texture {
    pub(crate) id: u64,
    pub(crate) rgba: Vec<u8>,
}

impl Texture {
    /// Pixels along a side.
    pub const SIDE: u32 = 1024;

    pub fn new(rgba: Vec<u8>) -> Result<Self, String> {
        let wanted = (Self::SIDE * Self::SIDE * 4) as usize;
        if rgba.len() != wanted {
            return Err(format!(
                "a texture has {0}×{0} RGBA pixels ({wanted} bytes), got {1} bytes",
                Self::SIDE,
                rgba.len()
            ));
        }
        let id = next_id();
        Ok(Self { id, rgba })
    }
}

/// How a part of a mesh looks.
#[derive(Clone, Debug)]
pub struct Surface {
    /// Multiplied with the texture.
    pub color: Color,
    pub texture: Option<Arc<Texture>>,
    /// Like [`crate::catalog::MaterialSpec::roughness`].
    pub roughness: Option<f32>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
    /// (0, 0) is the top left of the texture, which repeats.
    pub uv: Vec2,
}

#[derive(Clone, Copy, Debug)]
pub struct Triangle {
    pub vertices: [u32; 3],
    /// Index into [`MeshAsset`]'s surfaces.
    pub surface: u32,
}

/// The shape and looks of a real object. Make one and share it between all worlds.
#[derive(Debug)]
pub struct MeshAsset {
    pub(crate) id: u64,
    pub(crate) vertices: Vec<Vertex>,
    /// In the order of the leaves of `nodes`.
    pub(crate) triangles: Vec<Triangle>,
    pub(crate) surfaces: Vec<Surface>,
    pub(crate) hulls: Vec<Vec<Vec3>>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) low: Vec3,
    pub(crate) high: Vec3,
}

/// Part of a bounding volume hierarchy, for finding the triangles that a ray may hit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Node {
    pub low: Vec3,
    pub high: Vec3,
    /// First triangle of a leaf, otherwise the first of two children next to each other.
    pub first: u32,
    /// Triangles of a leaf, 0 for other nodes.
    pub count: u32,
}

impl MeshAsset {
    /// `hulls` are the corners of convex pieces that together make up the object: what things
    /// collide with, and what distance sensors see. Without any, it is only for looks.
    pub fn new(
        vertices: Vec<Vertex>,
        mut triangles: Vec<Triangle>,
        surfaces: Vec<Surface>,
        hulls: Vec<Vec<Vec3>>,
    ) -> Result<Self, String> {
        if triangles.is_empty() {
            return Err("a mesh needs triangles".into());
        }
        if hulls.iter().any(|h| h.len() < 4) {
            return Err("a convex piece needs at least 4 corners".into());
        }
        let known = |t: &Triangle| {
            t.vertices.iter().all(|&v| (v as usize) < vertices.len())
                && (t.surface as usize) < surfaces.len()
        };
        if !triangles.iter().all(known) {
            return Err("a triangle refers to a vertex or surface that doesn't exist".into());
        }
        let nodes = build_tree(&vertices, &mut triangles);
        let (low, high) = (nodes[0].low, nodes[0].high);
        Ok(Self {
            id: next_id(),
            vertices,
            triangles,
            surfaces,
            hulls,
            nodes,
            low,
            high,
        })
    }

    /// The corners of the convex pieces that things touch, for another physics engine.
    pub fn hulls(&self) -> &[Vec<Vec3>] {
        &self.hulls
    }

    /// What people see, for another viewer: the triangles of each surface.
    pub fn looks(&self) -> impl Iterator<Item = (bevy::mesh::Mesh, &Surface)> {
        let meshes = (0..).map(|surface| crate::visual::surface_mesh(self, surface));
        meshes.zip(&self.surfaces)
    }

    /// Opposite corners of the box around it.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        (self.low, self.high)
    }

    /// A new object, stretched by `scale` along each axis, with each surface changed by `tint`.
    /// Like [`MeshAsset::new`], make few of these and share them: every one is a new mesh for the
    /// cameras and the viewer.
    pub fn varied(&self, scale: Vec3, tint: impl Fn(&Surface) -> Surface) -> Self {
        let vertices: Vec<Vertex> = self
            .vertices
            .iter()
            .map(|v| Vertex {
                position: v.position * scale,
                normal: (v.normal / scale).normalize_or_zero(),
                uv: v.uv,
            })
            .collect();
        let mut triangles = self.triangles.clone();
        let nodes = build_tree(&vertices, &mut triangles);
        let (low, high) = (nodes[0].low, nodes[0].high);
        Self {
            id: next_id(),
            vertices,
            triangles,
            surfaces: self.surfaces.iter().map(tint).collect(),
            hulls: self
                .hulls
                .iter()
                .map(|h| h.iter().map(|&c| c * scale).collect())
                .collect(),
            nodes,
            low,
            high,
        }
    }

    /// Of the triangles; right for closed meshes only.
    pub fn volume(&self) -> f32 {
        let corner = |v: u32| self.vertices[v as usize].position;
        let signed = |t: &Triangle| {
            let [a, b, c] = t.vertices.map(corner);
            a.dot(b.cross(c)) / 6.0
        };
        self.triangles.iter().map(signed).sum::<f32>().abs()
    }
}

/// Deepest node that the shader's stack has room for.
const MAX_DEPTH: u32 = 30;
const LEAF: usize = 4;
const BINS: usize = 12;

/// Lowest and highest corner of a box.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds(pub Vec3, pub Vec3);

impl Bounds {
    pub const EMPTY: Self = Self(Vec3::INFINITY, Vec3::NEG_INFINITY);

    pub fn and(self, other: Self) -> Self {
        Self(self.0.min(other.0), self.1.max(other.1))
    }

    pub fn padded(self, margin: f32) -> Self {
        Self(self.0 - margin, self.1 + margin)
    }

    /// Around this box when it is turned and moved.
    pub fn moved(self, rotation: Quat, translation: Vec3) -> Self {
        let turn = Mat3::from_quat(rotation);
        let center = turn * ((self.0 + self.1) / 2.0) + translation;
        let half = turn.abs() * ((self.1 - self.0) / 2.0);
        Self(center - half, center + half)
    }

    fn area(self) -> f32 {
        let d = (self.1 - self.0).max(Vec3::ZERO);
        d.x * d.y + d.y * d.z + d.z * d.x
    }
}

pub(crate) fn build_tree(vertices: &[Vertex], triangles: &mut [Triangle]) -> Vec<Node> {
    let bounds_of = |t: &Triangle| {
        let [a, b, c] = t.vertices.map(|v| vertices[v as usize].position);
        Bounds(a.min(b).min(c), a.max(b).max(c))
    };
    let center = |t: &Triangle| {
        let Bounds(low, high) = bounds_of(t);
        (low + high) / 2.0
    };
    let mut nodes = vec![Node {
        low: Vec3::ZERO,
        high: Vec3::ZERO,
        first: 0,
        count: 0,
    }];
    let mut todo = vec![(0usize, 0usize, triangles.len(), 0u32)];
    while let Some((node, from, to, depth)) = todo.pop() {
        let part = &mut triangles[from..to];
        let bounds = part.iter().map(bounds_of).fold(Bounds::EMPTY, Bounds::and);
        nodes[node] = Node {
            low: bounds.0,
            high: bounds.1,
            first: from as u32,
            count: part.len() as u32,
        };
        if part.len() <= LEAF || depth >= MAX_DEPTH {
            continue;
        }
        let spread = part
            .iter()
            .map(center)
            .fold(Bounds::EMPTY, |b, c| b.and(Bounds(c, c)));
        // The split that a random ray is cheapest to follow through (surface area heuristic).
        let mut best: Option<(f32, usize, usize)> = None;
        let bin = |c: Vec3, axis: usize| {
            let size = spread.1[axis] - spread.0[axis];
            (((c[axis] - spread.0[axis]) / size * BINS as f32) as usize).min(BINS - 1)
        };
        for axis in 0..3 {
            if spread.1[axis] - spread.0[axis] < 1e-7 {
                continue;
            }
            let mut bins = [(Bounds::EMPTY, 0usize); BINS];
            for t in part.iter() {
                let b = &mut bins[bin(center(t), axis)];
                *b = (b.0.and(bounds_of(t)), b.1 + 1);
            }
            let sum = |bins: &[(Bounds, usize)]| {
                let all = bins
                    .iter()
                    .fold((Bounds::EMPTY, 0), |a, b| (a.0.and(b.0), a.1 + b.1));
                if all.1 == 0 {
                    0.0
                } else {
                    all.0.area() * all.1 as f32
                }
            };
            for split in 1..BINS {
                let cost = sum(&bins[..split]) + sum(&bins[split..]);
                if best.is_none_or(|(least, ..)| cost < least) {
                    best = Some((cost, axis, split));
                }
            }
        }
        let mut middle = part.len() / 2;
        if let Some((_, axis, split)) = best {
            part.sort_by_key(|t| bin(center(t), axis));
            let at = part.partition_point(|t| bin(center(t), axis) < split);
            if at > 0 && at < part.len() {
                middle = at;
            }
        }
        let first = nodes.len();
        let empty = nodes[node];
        nodes.extend([empty, empty]);
        nodes[node].first = first as u32;
        nodes[node].count = 0;
        todo.push((first, from, from + middle, depth + 1));
        todo.push((first + 1, from + middle, to, depth + 1));
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_varied_mesh_is_stretched_and_tinted() {
        let corner = |i: u32| Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, (i >> 2) as f32);
        let vertices = (0..8)
            .map(|i| Vertex {
                position: corner(i),
                normal: (corner(i) - 0.5).normalize(),
                uv: Vec2::ZERO,
            })
            .collect();
        let faces = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let triangles = faces
            .iter()
            .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
            .map(|vertices| Triangle {
                vertices,
                surface: 0,
            })
            .collect();
        let surface = Surface {
            color: Color::WHITE,
            texture: None,
            roughness: None,
        };
        let hull = (0..8).map(corner).collect();
        let mesh = MeshAsset::new(vertices, triangles, vec![surface], vec![hull]).unwrap();
        let scale = Vec3::new(2.0, 1.0, 0.5);
        let varied = mesh.varied(scale, |s| Surface {
            color: Color::BLACK,
            ..s.clone()
        });
        assert_ne!(varied.id, mesh.id);
        assert_eq!(varied.bounds(), (Vec3::ZERO, scale));
        assert!((varied.volume() - 1.0).abs() < 1e-5);
        assert_eq!(varied.hulls[0][7], scale);
        assert_eq!(varied.surfaces[0].color, Color::BLACK);
        let n = varied.vertices[7].normal;
        assert!((n.length() - 1.0).abs() < 1e-5 && n.z > n.x);
    }
}
