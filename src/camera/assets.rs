//! Meshes and textures on the GPU, uploaded once and shared by the pictures of all worlds.

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::render::{V4, v4};
use super::scene::{Prim, Scene};
use crate::mesh::{MeshAsset, Node, Texture, Triangle, Vertex};
use crate::scene::{Shape, Tiles};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct GpuNode {
    low: [f32; 3],
    first: u32,
    high: [f32; 3],
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct GpuTriangle {
    a: V4,
    b: V4,
    c: V4,
    uv: V4,
    normals: [u32; 3],
    look: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLook {
    /// w: roughness, 0 when matte.
    color: V4,
    /// Layer + 1, whether it has holes.
    texture: [u32; 4],
}

pub(super) struct Assets {
    nodes: Vec<GpuNode>,
    triangles: Vec<GpuTriangle>,
    looks: Vec<GpuLook>,
    roots: HashMap<u64, u32>,
    layers: HashMap<u64, u32>,
    textures: Vec<Arc<Texture>>,
    pub node_buffer: wgpu::Buffer,
    pub triangle_buffer: wgpu::Buffer,
    pub look_buffer: wgpu::Buffer,
    array: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
}

fn upload<T: Pod>(device: &wgpu::Device, data: &[T]) -> wgpu::Buffer {
    let nothing = [T::zeroed()];
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(if data.is_empty() { &nothing } else { data }),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn texture_array(device: &wgpu::Device, layers: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("textures"),
        size: wgpu::Extent3d {
            width: Texture::SIDE,
            height: Texture::SIDE,
            depth_or_array_layers: layers,
        },
        mip_level_count: Texture::SIDE.ilog2() + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn view(array: &wgpu::Texture) -> wgpu::TextureView {
    array.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

impl Assets {
    pub fn new(device: &wgpu::Device) -> Self {
        let array = texture_array(device, 1);
        Self {
            nodes: Vec::new(),
            triangles: Vec::new(),
            looks: Vec::new(),
            roots: HashMap::new(),
            layers: HashMap::new(),
            textures: Vec::new(),
            node_buffer: upload::<GpuNode>(device, &[]),
            triangle_buffer: upload::<GpuTriangle>(device, &[]),
            look_buffer: upload::<GpuLook>(device, &[]),
            view: view(&array),
            array,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
        }
    }

    pub fn root(&self, mesh: &MeshAsset) -> u32 {
        self.roots[&mesh.id]
    }

    /// Layer + 1, and repetitions per meter.
    pub fn tiles(&self, tiles: Option<&Tiles>) -> [u32; 4] {
        tiles.map_or([0; 4], |t| {
            let layer = self.layers[&t.texture.id];
            [layer + 1, (1.0 / t.side_m).to_bits(), 0, 0]
        })
    }

    /// Uploads whatever these scenes need and isn't there yet.
    pub fn add<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scenes: impl Iterator<Item = &'a Arc<Scene>>,
    ) {
        let old = self.textures.len();
        let meshes = self.roots.len();
        for scene in scenes {
            let moving = scene.bodies.iter().flat_map(|b| &b.prims);
            for prim in scene.fixed.iter().chain(moving) {
                self.add_prim(prim);
            }
        }
        if self.roots.len() > meshes {
            self.node_buffer = upload(device, &self.nodes);
            self.triangle_buffer = upload(device, &self.triangles);
            self.look_buffer = upload(device, &self.looks);
        }
        if self.textures.len() as u32 > self.array.depth_or_array_layers() {
            let limit = device.limits().max_texture_array_layers;
            let layers = (self.textures.len() as u32).next_power_of_two().min(limit);
            let array = texture_array(device, layers);
            copy_layers(device, queue, &self.array, &array, old as u32);
            self.array = array;
            self.view = view(&self.array);
        }
        for (layer, levels) in (old..).zip(all_smaller_copies(&self.textures[old..])) {
            for (level, (side, rgba)) in levels.into_iter().enumerate() {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.array,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * side),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
    }

    fn add_texture(&mut self, texture: &Arc<Texture>) -> u32 {
        *self.layers.entry(texture.id).or_insert_with(|| {
            self.textures.push(texture.clone());
            self.textures.len() as u32 - 1
        })
    }

    fn add_prim(&mut self, prim: &Prim) {
        if let Some(tiles) = &prim.tiles {
            self.add_texture(&tiles.texture);
        }
        let Shape::Mesh(mesh) = &prim.shape else {
            return;
        };
        if self.roots.contains_key(&mesh.id) {
            return;
        }
        let first_look = self.looks.len() as u32;
        for surface in &mesh.surfaces {
            let c = surface.color.to_linear();
            let layer = surface.texture.as_ref().map(|t| {
                let holes = t.rgba.iter().skip(3).step_by(4).any(|&a| a < 128);
                (self.add_texture(t) + 1, u32::from(holes))
            });
            let (layer, holes) = layer.unwrap_or_default();
            let roughness = surface.roughness.map_or(0.0, |r| r.clamp(0.3, 1.0));
            self.looks.push(GpuLook {
                color: [c.red, c.green, c.blue, roughness],
                texture: [layer, holes, 0, 0],
            });
        }
        let root = append(
            &mesh.nodes,
            &mesh.vertices,
            &mesh.triangles,
            first_look,
            &mut self.nodes,
            &mut self.triangles,
        );
        self.roots.insert(mesh.id, root);
    }
}

/// Adds a tree of triangles to the buffers and returns its root.
pub(super) fn append(
    tree: &[Node],
    vertices: &[Vertex],
    triangles: &[Triangle],
    first_look: u32,
    nodes: &mut Vec<GpuNode>,
    gpu_triangles: &mut Vec<GpuTriangle>,
) -> u32 {
    {
        let root = nodes.len() as u32;
        let first_triangle = gpu_triangles.len() as u32;
        nodes.extend(tree.iter().map(|n| GpuNode {
            low: n.low.into(),
            high: n.high.into(),
            first: n.first + if n.count > 0 { first_triangle } else { root },
            count: n.count,
        }));
        gpu_triangles.extend(triangles.iter().map(|t| {
            let [a, b, c] = t.vertices.map(|v| vertices[v as usize]);
            let area = (b.position - a.position)
                .cross(c.position - a.position)
                .length();
            let uv_area = (b.uv - a.uv).perp_dot(c.uv - a.uv).abs();
            let per_meter = (uv_area / area.max(1e-12)).sqrt();
            GpuTriangle {
                a: v4(a.position, a.uv.x),
                b: v4(b.position, a.uv.y),
                c: v4(c.position, per_meter),
                uv: [b.uv.x, b.uv.y, c.uv.x, c.uv.y],
                normals: [a, b, c].map(|v| pack_normal(v.normal)),
                look: first_look + t.surface,
            }
        }));
        root
    }
}

/// Octahedral, as the shader unpacks it.
fn pack_normal(n: bevy::math::Vec3) -> u32 {
    let n = n / (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-9);
    let (mut x, mut y) = (n.x, n.y);
    if n.z < 0.0 {
        x = (1.0 - n.y.abs()).copysign(n.x);
        y = (1.0 - n.x.abs()).copysign(n.y);
    }
    let pack = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    pack(x) | pack(y) << 16
}

fn copy_layers(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    from: &wgpu::Texture,
    to: &wgpu::Texture,
    layers: u32,
) {
    if layers == 0 {
        return;
    }
    let mut encoder = device.create_command_encoder(&Default::default());
    for mip_level in 0..from.mip_level_count() {
        let whole = |texture| wgpu::TexelCopyTextureInfo {
            texture,
            mip_level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        };
        let side = Texture::SIDE >> mip_level;
        let size = wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: layers,
        };
        encoder.copy_texture_to_texture(whole(from), whole(to), size);
    }
    queue.submit([encoder.finish()]);
}

/// [`smaller_copies`] of each texture. One takes about 20 ms, and a new room may bring dozens.
fn all_smaller_copies(textures: &[Arc<Texture>]) -> Vec<Vec<(u32, Vec<u8>)>> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut copies: Vec<_> = textures.iter().map(|_| Vec::new()).collect();
    let share = textures.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (textures, copies) in textures.chunks(share).zip(copies.chunks_mut(share)) {
            scope.spawn(move || {
                for (texture, copy) in textures.iter().zip(copies) {
                    *copy = smaller_copies(&texture.rgba);
                }
            });
        }
    });
    copies
}

/// The texture and its halves, quarters, ... averaged as light, not as sRGB numbers.
fn smaller_copies(rgba: &[u8]) -> Vec<(u32, Vec<u8>)> {
    let linear: Vec<f32> = (0..256)
        .map(|i| bevy::color::Srgba::gamma_function(i as f32 / 255.0))
        .collect();
    let mut side = Texture::SIDE;
    let mut last: Vec<[f32; 4]> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| {
            let light = |i: usize| linear[p[i] as usize];
            [light(0), light(1), light(2), p[3] as f32 / 255.0]
        })
        .collect();
    let mut levels = vec![(side, rgba.to_vec())];
    while side > 1 {
        let n = side as usize;
        side /= 2;
        let mut next = Vec::with_capacity((side * side) as usize);
        for y in (0..n).step_by(2) {
            for x in (0..n).step_by(2) {
                let four = [
                    y * n + x,
                    y * n + x + 1,
                    (y + 1) * n + x,
                    (y + 1) * n + x + 1,
                ];
                let alpha: f32 = four.iter().map(|&i| last[i][3]).sum();
                let mut mean = [0.0; 4];
                for i in four {
                    // Holes have no color of their own.
                    let weight = if alpha > 0.0 {
                        last[i][3] / alpha
                    } else {
                        0.25
                    };
                    for (sum, value) in mean.iter_mut().zip(&last[i][..3]) {
                        *sum += weight * value;
                    }
                }
                mean[3] = alpha / 4.0;
                next.push(mean);
            }
        }
        let bytes = next
            .iter()
            .flat_map(|p| {
                let code =
                    |v: f32| (bevy::color::Srgba::gamma_function_inverse(v) * 255.0).round() as u8;
                [
                    code(p[0]),
                    code(p[1]),
                    code(p[2]),
                    (p[3] * 255.0).round() as u8,
                ]
            })
            .collect();
        levels.push((side, bytes));
        last = next;
    }
    levels
}
