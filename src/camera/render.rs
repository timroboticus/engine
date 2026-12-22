//! Runs `trace.wgsl`: light paths through the scene, the sensor and the picture processing.

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::sync::mpsc::channel;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak};

use bevy::math::{Mat3, Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::assets::{Assets, GpuNode, GpuTriangle, append};
use super::control::{CameraSettings, ZONES, settle};
use super::scene::{GRID_M, KEYS, Prim, Scene};
use super::{Photo, Picture, Shot};
use crate::catalog::interpolate;
use crate::cloth::ClothLook;
use crate::light::{Lamp, blackbody_rgb};
use crate::mesh::{Bounds, Triangle, Vertex, build_tree};
use crate::scene::Shape;

/// Side of a texel of stored light, and the most of them along one side.
const TEXEL_M: f32 = 0.25;
const MAX_TEXELS: u32 = 24;
/// Light paths per texel.
const RAYS: u32 = 256;
/// Texels of the light at the arena's center, before those of the geoms.
const PROBE_TEXELS: u32 = 6;
const PROBE: u32 = u32::MAX;
const GRID: u32 = u32::MAX - 1;
/// Added around everything that a ray is tested against, for rounding errors.
const MARGIN_M: f32 = 1e-3;
const SUN_RADIUS: f32 = 0.004_65;
/// Pictures that meter a scene before the first real one.
const METER_SIZE: (u32, u32) = (64, 36);
const MAX_PIXELS: usize = 4_000_000;
const ZONE_COUNT: usize = ZONES.0 * ZONES.1;

pub(super) type V4 = [f32; 4];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
    pictures: u32,
    texels: u32,
    rays: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPicture {
    size: [u32; 4],
    scene: [u32; 4],
    lamps: [u32; 4],
    mount_pos: V4,
    mount_rot: V4,
    lens: V4,
    optics: V4,
    time: V4,
    sky: V4,
    ground: V4,
    response: [V4; 3],
    noise: V4,
    balance: V4,
    correction: [V4; 3],
    /// Lowest point; w: first texel after the slot.
    grid_low: V4,
    grid: [u32; 4],
    grid_step: V4,
    dirt: V4,
    shading: [f32; 16],
    tone: [V4; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBody {
    prims: [u32; 4],
    low: V4,
    high: V4,
    poses: [[V4; 2]; KEYS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPrim {
    pos: V4,
    rot: V4,
    half: V4,
    albedo: V4,
    cache: [u32; 4],
    tiles: [u32; 4],
    low: V4,
    high: V4,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLamp {
    pos: V4,
    dir: V4,
    flux: V4,
    right: V4,
    up: V4,
    flicker: V4,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTexel {
    picture: u32,
    prim: u32,
    face: u32,
    index: u32,
}

pub(super) fn v4(v: Vec3, w: f32) -> V4 {
    [v.x, v.y, v.z, w]
}

fn mat(m: Mat3) -> [V4; 3] {
    [v4(m.x_axis, 0.0), v4(m.y_axis, 0.0), v4(m.z_axis, 0.0)]
}

struct Slot {
    scene: Weak<Scene>,
    start: u32,
}

/// Takes the pictures of any number of worlds at once on the GPU. All renderers of a program share the
/// GPU with its meshes, textures and the light in every arena that still exists, until the last one is
/// dropped.
pub struct Renderer {
    /// `None` only while it is dropped.
    gpu: Option<Arc<Gpu>>,
}

/// Locked while the GPU is opened or closed, which must not happen at the same time: some drivers
/// crash.
static SHARED: Mutex<Weak<Gpu>> = Mutex::new(Weak::new());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    bake: wgpu::ComputePipeline,
    render: wgpu::ComputePipeline,
    /// Like `render`, but through dust.
    render_dust: LazyLock<wgpu::ComputePipeline, Box<dyn FnOnce() -> wgpu::ComputePipeline + Send>>,
    zones: wgpu::ComputePipeline,
    develop: wgpu::ComputePipeline,
    name: String,
    stored: Mutex<Stored>,
}

/// What stays on the GPU between pictures.
struct Stored {
    assets: Assets,
    cache: wgpu::Buffer,
    /// Texels of every slot in `cache`, and the number of slots.
    slot_size: u32,
    slot_count: u32,
    slots: HashMap<u64, Slot>,
}

/// Geoms, lamps and pictures of a batch, as the shader reads them.
#[derive(Default)]
struct Batch {
    pictures: Vec<GpuPicture>,
    bodies: Vec<GpuBody>,
    prims: Vec<GpuPrim>,
    lamps: Vec<GpuLamp>,
    texels: Vec<GpuTexel>,
    cloth_nodes: Vec<GpuNode>,
    cloth_triangles: Vec<GpuTriangle>,
    /// Roots and bounds of the garments of each world in the batch, by where its garments are kept.
    cloth_roots: HashMap<usize, Vec<(u32, Bounds)>>,
}

impl Renderer {
    pub fn new() -> Result<Self, String> {
        let mut shared = lock(&SHARED);
        let gpu = match shared.upgrade() {
            Some(gpu) => gpu,
            None => Arc::new(pollster::block_on(Gpu::open())?),
        };
        *shared = Arc::downgrade(&gpu);
        Ok(Self { gpu: Some(gpu) })
    }

    /// Shares nothing.
    #[cfg(test)]
    pub(super) fn alone() -> Self {
        let gpu = pollster::block_on(Gpu::open()).unwrap();
        Self {
            gpu: Some(Arc::new(gpu)),
        }
    }

    fn gpu(&self) -> &Gpu {
        self.gpu.as_ref().expect("only empty while dropped")
    }

    /// Name of the GPU.
    pub fn name(&self) -> &str {
        &self.gpu().name
    }

    /// Pictures in the order of `shots`. The same shot gives the same picture in any batch, whatever
    /// other renderers do.
    pub fn render(&self, shots: &[Shot]) -> Vec<Photo> {
        self.gpu().render(shots)
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        let _closing = lock(&SHARED);
        self.gpu = None;
    }
}

impl Gpu {
    async fn open() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("simulated cameras need a GPU (Vulkan, Metal or DX12): {e}"))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("can't open the GPU: {e}"))?;
        let source = wgpu::ShaderModuleDescriptor {
            label: Some("robot cameras"),
            source: wgpu::ShaderSource::Wgsl(include_str!("trace.wgsl").into()),
        };
        // SAFETY: every index comes from buffers that this module fills, and every loop ends.
        // Checking them again for each ray takes a good part of the time.
        let shader = unsafe {
            device.create_shader_module_trusted(source, wgpu::ShaderRuntimeChecks::unchecked())
        };
        let mut entries: Vec<_> = (0..12)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match binding {
                        0 => wgpu::BufferBindingType::Uniform,
                        5..=7 => wgpu::BufferBindingType::Storage { read_only: false },
                        _ => wgpu::BufferBindingType::Storage { read_only: true },
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let visible = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        entries.push(visible(
            12,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
        ));
        entries.push(visible(
            13,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        ));
        for binding in [14, 15] {
            entries.push(visible(
                binding,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ));
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let compiler = device.clone();
        let pipeline = move |entry: &str, constants: &[(&str, f64)]| {
            compiler.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        Ok(Self {
            bake: pipeline("bake", &[("BOXES", 0.0)]),
            render: pipeline("render", &[]),
            zones: pipeline("zones", &[]),
            develop: pipeline("develop", &[]),
            render_dust: LazyLock::new(Box::new(move || pipeline("render", &[("DUSTY", 1.0)]))),
            stored: Mutex::new(Stored {
                assets: Assets::new(&device),
                cache: storage(&device, 16, CACHE_USES),
                slot_size: 0,
                slot_count: 0,
                slots: HashMap::new(),
            }),
            name: adapter.get_info().name,
            layout,
            device,
            queue,
        })
    }

    fn render(&self, shots: &[Shot]) -> Vec<Photo> {
        let mut settings: Vec<Option<CameraSettings>> = shots.iter().map(|s| s.settings).collect();
        let unmetered: Vec<usize> = (0..shots.len())
            .filter(|&i| settings[i].is_none())
            .collect();
        for part in unmetered.chunks(MAX_PIXELS / (METER_SIZE.0 * METER_SIZE.1) as usize) {
            let batch: Vec<_> = part.iter().map(|&i| (&shots[i], None)).collect();
            for (&i, (_, zones)) in part.iter().zip(self.run(&batch, METER_SIZE)) {
                settings[i] = Some(settle(&shots[i].spec, shots[i].max_exposure_s, &zones));
            }
        }

        let mut by_size: Vec<((u32, u32), Vec<usize>)> = Vec::new();
        for (i, shot) in shots.iter().enumerate() {
            let size = (shot.width, shot.height);
            match by_size.iter_mut().find(|(s, _)| *s == size) {
                Some((_, members)) => members.push(i),
                None => by_size.push((size, vec![i])),
            }
        }
        let mut photos: Vec<Option<Photo>> = shots.iter().map(|_| None).collect();
        for (size, members) in by_size {
            for part in members.chunks((MAX_PIXELS / (size.0 * size.1) as usize).max(1)) {
                let batch: Vec<_> = part.iter().map(|&i| (&shots[i], settings[i])).collect();
                for (&i, (rgb, zones)) in part.iter().zip(self.run(&batch, size)) {
                    let used = settings[i].expect("metered above");
                    photos[i] = Some(Photo {
                        robot: shots[i].robot,
                        mount: shots[i].mount,
                        metered: shots[i].settings.is_none(),
                        picture: Arc::new(Picture {
                            width: size.0,
                            height: size.1,
                            rgb,
                            settings: used,
                            taken_s: shots[i].end_s,
                        }),
                        zones,
                    });
                }
            }
        }
        photos.into_iter().flatten().collect()
    }

    /// Pictures of one size. Those without settings only measure: their zones are sensor levels
    /// per second of exposure, without noise or clipping.
    fn run(
        &self,
        shots: &[(&Shot, Option<CameraSettings>)],
        (width, height): (u32, u32),
    ) -> Vec<(Vec<u8>, Vec<Vec3>)> {
        assert!(
            width >= ZONES.0 as u32 && height >= ZONES.1 as u32,
            "pictures are at least {}×{} pixels",
            ZONES.0,
            ZONES.1
        );
        // Others may submit their pictures while this one is waited for.
        let mut stored = lock(&self.stored);
        stored.assets.add(
            &self.device,
            &self.queue,
            shots.iter().map(|(s, _)| &s.scene),
        );
        let scenes = shots.iter().map(|(s, _)| &s.scene);
        let fresh = stored.make_room(&self.device, &self.queue, scenes);
        let pixels = (width * height) as usize;
        let words = pixels + 3 * ZONE_COUNT;
        let mut batch = Batch::default();
        for (i, (shot, settings)) in shots.iter().enumerate() {
            let slot = stored.slots[&shot.scene.id].start;
            let bake = fresh.contains(&shot.scene.id)
                && !shots[..i].iter().any(|(s, _)| s.scene.id == shot.scene.id);
            batch.add(
                shot,
                *settings,
                (width, height),
                slot,
                i * words,
                bake,
                &stored.assets,
            );
        }

        let device = &self.device;
        let upload = |bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let n = shots.len();
        let params = GpuParams {
            pictures: n as u32,
            texels: batch.texels.len() as u32,
            rays: RAYS,
            pad: 0,
        };
        if batch.texels.is_empty() {
            batch.texels.push(GpuTexel::zeroed());
        }
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let pictures = upload(bytemuck::cast_slice(&batch.pictures));
        let bodies = upload(bytemuck::cast_slice(&batch.bodies));
        let prims = upload(bytemuck::cast_slice(&batch.prims));
        let lamps = upload(bytemuck::cast_slice(&batch.lamps));
        let texels = upload(bytemuck::cast_slice(&batch.texels));
        if batch.cloth_nodes.is_empty() {
            batch.cloth_nodes.push(GpuNode::zeroed());
            batch.cloth_triangles.push(GpuTriangle::zeroed());
        }
        let cloth_nodes = upload(bytemuck::cast_slice(&batch.cloth_nodes));
        let cloth_triangles = upload(bytemuck::cast_slice(&batch.cloth_triangles));
        let light = storage(
            device,
            (n * (pixels + ZONE_COUNT) * 16) as u64,
            wgpu::BufferUsages::empty(),
        );
        let bytes = (n * words * 4) as u64;
        let output = storage(device, bytes, wgpu::BufferUsages::COPY_SRC);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let buffers = [
            &params,
            &pictures,
            &bodies,
            &prims,
            &lamps,
            &stored.cache,
            &light,
            &output,
            &texels,
            &stored.assets.node_buffer,
            &stored.assets.triangle_buffer,
            &stored.assets.look_buffer,
        ];
        let mut entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 12,
            resource: wgpu::BindingResource::TextureView(&stored.assets.view),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 13,
            resource: wgpu::BindingResource::Sampler(&stored.assets.sampler),
        });
        for (binding, buffer) in [(14, &cloth_nodes), (15, &cloth_triangles)] {
            entries.push(wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            });
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &entries,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &group, &[]);
            if !fresh.is_empty() {
                let groups = (batch.texels.len() as u32).div_ceil(64);
                pass.set_pipeline(&self.bake);
                pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
            }
            let tiles = n as u32 * width.div_ceil(8) * height.div_ceil(8);
            let (x, y) = (tiles.min(32768), tiles.div_ceil(32768));
            let zone_groups = ((n * ZONE_COUNT) as u32).div_ceil(64);
            let dusty = shots.iter().any(|(shot, _)| shot.haze_per_m > 0.0);
            pass.set_pipeline(if dusty {
                &self.render_dust
            } else {
                &self.render
            });
            pass.dispatch_workgroups(x, y, 1);
            pass.set_pipeline(&self.zones);
            pass.dispatch_workgroups(zone_groups, 1, 1);
            pass.set_pipeline(&self.develop);
            pass.dispatch_workgroups(x, y, 1);
            pass.set_pipeline(&self.zones);
            pass.dispatch_workgroups(zone_groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
        let submission = self.queue.submit([encoder.finish()]);
        drop(stored);
        let slice = readback.slice(..);
        let (done, mapped) = channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = done.send(result);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .expect("the GPU stopped responding");
        // Another thread that waits for the GPU may be the one that reports this.
        mapped.recv().expect("reported").expect("GPU read-back");
        let mapped = slice.get_mapped_range().expect("mapped above");
        mapped
            .chunks_exact(words * 4)
            .map(|picture| {
                let (rgba, zones) = picture.split_at(pixels * 4);
                let mut rgb = Vec::with_capacity(pixels * 3);
                for pixel in rgba.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&pixel[..3]);
                }
                let zones = zones
                    .as_chunks::<12>()
                    .0
                    .iter()
                    .map(|z| Vec3::from_array(bytemuck::pod_read_unaligned(z)))
                    .collect();
                (rgb, zones)
            })
            .collect()
    }
}

impl Stored {
    /// Gives every scene a place for its stored light. Returns the ones that still need it
    /// computed.
    fn make_room<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scenes: impl Iterator<Item = &'a Arc<Scene>>,
    ) -> Vec<u64> {
        let mut wanted: Vec<&Arc<Scene>> = Vec::new();
        for scene in scenes {
            if !wanted.iter().any(|s| s.id == scene.id) {
                wanted.push(scene);
            }
        }
        self.slots.retain(|_, slot| slot.scene.strong_count() > 0);
        let size = wanted.iter().map(|s| texel_count(s)).max().unwrap_or(0);
        let new = wanted
            .iter()
            .filter(|s| !self.slots.contains_key(&s.id))
            .count();
        if size > self.slot_size || self.slots.len() + new > self.slot_count as usize {
            let slots = (self.slots.len() + new).next_power_of_two() as u32;
            let old_size = self.slot_size;
            self.slot_count = slots.max(self.slot_count);
            self.slot_size = size.max(self.slot_size).next_multiple_of(1024);
            let bytes = |texels: u32| texels as u64 * 16;
            let cache = storage(device, bytes(self.slot_count * self.slot_size), CACHE_USES);
            let mut encoder = device.create_command_encoder(&Default::default());
            for slot in self.slots.values_mut() {
                let start = slot.start / old_size * self.slot_size;
                let (from, to) = (bytes(slot.start), bytes(start));
                encoder.copy_buffer_to_buffer(&self.cache, from, &cache, to, bytes(old_size));
                slot.start = start;
            }
            queue.submit([encoder.finish()]);
            self.cache = cache;
        }
        let used: Vec<u32> = self.slots.values().map(|s| s.start).collect();
        let mut free = (0..self.slot_count)
            .map(|i| i * self.slot_size)
            .filter(|start| !used.contains(start));
        let mut fresh = Vec::new();
        for scene in wanted {
            if let std::collections::hash_map::Entry::Vacant(e) = self.slots.entry(scene.id) {
                let start = free.next().expect("made room above");
                let scene_ref = Arc::downgrade(scene);
                e.insert(Slot {
                    scene: scene_ref,
                    start,
                });
                fresh.push(scene.id);
            }
        }
        fresh
    }
}

const CACHE_USES: wgpu::BufferUsages =
    wgpu::BufferUsages::COPY_SRC.union(wgpu::BufferUsages::COPY_DST);

fn storage(device: &wgpu::Device, size: u64, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    })
}

/// Grid of stored light along the edges of a box.
fn cells(shape: &Shape) -> Option<[u32; 3]> {
    let Shape::Box(size) = shape else { return None };
    let along = |m: f32| ((m / TEXEL_M).ceil() as u32).clamp(1, MAX_TEXELS);
    Some([along(size.x), along(size.y), along(size.z)])
}

fn face_cells([x, y, z]: [u32; 3]) -> [u32; 3] {
    [y * z, x * z, x * y]
}

fn box_texels(cells: [u32; 3]) -> u32 {
    2 * face_cells(cells).iter().sum::<u32>()
}

fn texel_count(scene: &Scene) -> u32 {
    let boxes = scene.fixed.iter().filter_map(|p| cells(&p.shape));
    let grid = scene
        .light_grid()
        .map_or(0, |(_, n)| 6 * n.iter().product::<u32>());
    PROBE_TEXELS + boxes.map(box_texels).sum::<u32>() + grid
}

fn gpu_prim(prim: &Prim, assets: &Assets) -> GpuPrim {
    let mut cache = [0; 4];
    let (kind, half) = match &prim.shape {
        Shape::Box(size) => (0.0, size / 2.0),
        Shape::Cylinder { radius, length } => (1.0, Vec3::new(*radius, length / 2.0, 0.0)),
        Shape::Sphere(radius) => (2.0, Vec3::new(*radius, 0.0, 0.0)),
        Shape::Heightfield(_) => unreachable!("a camera sees its triangles"),
        Shape::Mesh(mesh) => {
            cache[0] = assets.root(mesh);
            (3.0, Vec3::ZERO)
        }
    };
    let Bounds(low, high) = prim.bounds().padded(MARGIN_M);
    GpuPrim {
        pos: v4(prim.pose.translation, kind),
        rot: prim.pose.rotation.into(),
        half: v4(half, 0.0),
        albedo: v4(
            prim.albedo,
            prim.roughness.map_or(0.0, |r| r.clamp(0.3, 1.0)),
        ),
        cache,
        tiles: assets.tiles(prim.tiles.as_ref()),
        low: v4(low, 0.0),
        high: v4(high, 0.0),
    }
}

fn gpu_lamp(lamp: &Lamp, pos: Vec3, rot: Quat, body: f32, end_s: f64) -> GpuLamp {
    let flicker = lamp.flicker.map_or([0.0; 4], |f| {
        // At the end of the picture, where the shader's time is 0.
        let phase = (end_s * f.hz as f64).fract() as f32 * TAU + f.phase;
        [TAU * f.hz, f.depth, phase, 0.0]
    });
    GpuLamp {
        pos: v4(pos, lamp.radius_m.max(1e-4)),
        dir: v4(rot * Vec3::NEG_Z, 0.0),
        flux: v4(
            blackbody_rgb(lamp.color_temperature_k) * lamp.peak_intensity_cd(),
            lamp.beam_exponent(),
        ),
        right: [0.0, 0.0, 0.0, body],
        up: [0.0; 4],
        flicker,
    }
}

impl Batch {
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        shot: &Shot,
        settings: Option<CameraSettings>,
        (width, height): (u32, u32),
        slot: u32,
        output: usize,
        bake: bool,
        assets: &Assets,
    ) {
        let scene = &shot.scene;
        let spec = &shot.spec;
        let picture = self.pictures.len() as u32;

        let first_body = self.bodies.len() as u32;
        let first_prim = self.prims.len() as u32;
        let mut texel = PROBE_TEXELS;
        if bake {
            self.texels.extend((0..6).map(|face| GpuTexel {
                picture,
                prim: PROBE,
                face,
                index: 0,
            }));
        }
        for prim in &scene.fixed {
            let mut gpu = gpu_prim(prim, assets);
            if let Some(cells) = cells(&prim.shape) {
                gpu.cache = [texel, cells[0], cells[1], cells[2]];
                if bake {
                    let prim = self.prims.len() as u32;
                    for (axis, count) in face_cells(cells).into_iter().enumerate() {
                        for side in 0..2 {
                            self.texels.extend((0..count).map(|index| GpuTexel {
                                picture,
                                prim,
                                face: 2 * axis as u32 + side,
                                index,
                            }));
                        }
                    }
                }
                texel += box_texels(cells);
            }
            self.prims.push(gpu);
        }
        let (grid_low, grid) = scene.light_grid().unwrap_or_default();
        if bake {
            let points = grid.iter().product::<u32>();
            self.texels.extend((0..6 * points).map(|i| GpuTexel {
                picture,
                prim: GRID,
                face: i % 6,
                index: i / 6,
            }));
        }
        self.bodies.push(GpuBody {
            prims: [first_prim, self.prims.len() as u32, 0, 0],
            ..GpuBody::zeroed()
        });
        for (body, motion) in scene.bodies.iter().zip(&shot.motion) {
            let start = self.prims.len() as u32;
            self.prims
                .extend(body.prims.iter().map(|p| gpu_prim(p, assets)));
            // The shader blends quaternions linearly, so neighbours must be on the same side.
            let mut last = motion[0].1;
            let Bounds(low, high) = body.bounds_during(motion).padded(MARGIN_M);
            self.bodies.push(GpuBody {
                prims: [start, self.prims.len() as u32, 1, 0],
                low: v4(low, 0.0),
                high: v4(high, 0.0),
                poses: motion.map(|pose| {
                    last = if pose.1.dot(last) < 0.0 {
                        -pose.1
                    } else {
                        pose.1
                    };
                    [v4(pose.0, 0.0), last.into()]
                }),
            });
        }

        if let Some(cloth) = &shot.cloth {
            self.add_cloth(cloth);
        }

        let sky = &scene.sky;
        let sun = blackbody_rgb(sky.sun_temperature_k) * sky.sun_lux;
        let sky_light = blackbody_rgb(sky.sky_temperature_k) * sky.sky_lux / PI;
        let ground = 0.2 / PI * (sky_light * PI + sun * sky.sun_direction.y.max(0.0));
        let mut lamps = [self.lamps.len() as u32; 4];
        if sky.sky_lux > 0.0 || sky.sun_lux > 0.0 {
            self.lamps.extend(sky.windows.iter().map(|w| GpuLamp {
                pos: v4(w.center, 0.0),
                dir: v4(w.half_width.cross(w.half_height).normalize_or_zero(), 2.0),
                right: v4(w.half_width, -1.0),
                up: v4(w.half_height, 0.0),
                ..GpuLamp::zeroed()
            }));
        }
        lamps[1] = self.lamps.len() as u32;
        if sky.sun_lux > 0.0 {
            self.lamps.push(GpuLamp {
                pos: [0.0, 0.0, 0.0, SUN_RADIUS],
                dir: v4(-sky.sun_direction, 1.0),
                flux: v4(sun, 0.0),
                right: [0.0, 0.0, 0.0, -1.0],
                ..GpuLamp::zeroed()
            });
        }
        for (lamp, pose) in scene.lamps.iter().filter(|(l, _)| l.lumens > 0.0) {
            self.lamps.push(gpu_lamp(
                lamp,
                pose.translation,
                pose.rotation,
                -1.0,
                shot.end_s,
            ));
        }
        lamps[2] = self.lamps.len() as u32;
        for (lamp, body, pose) in &shot.lamps {
            let body = (first_body + 1 + *body as u32) as f32;
            self.lamps.push(gpu_lamp(
                lamp,
                pose.translation,
                pose.rotation,
                body,
                shot.end_s,
            ));
        }
        lamps[3] = self.lamps.len() as u32;
        if self.lamps.is_empty() {
            // An empty buffer can't be bound.
            self.lamps.push(GpuLamp::zeroed());
        }

        let exposure_s = settings.map_or(shot.max_exposure_s, |s| s.exposure_s);
        let total = settings.map_or(1.0, |s| s.exposure_s * s.gain);
        let gain = settings.map_or(1.0, |s| s.gain);
        let kelvin = settings.map_or(5000.0, |s| s.color_temperature_k);
        let (red, blue) = spec.white(kelvin);
        let noisy = if settings.is_some() { 1.0 } else { 0.0 };
        let (w_mm, h_mm) = spec.sensor_size_mm;
        let sensor_pixels = (spec.sensor_px.0 * spec.sensor_px.1) as f32;
        let curve = |i: usize| interpolate(&spec.tone_curve, (i as f32 / 63.0).powi(2));
        self.pictures.push(GpuPicture {
            size: [width, height, shot.samples, shot.seed],
            scene: [first_body, self.bodies.len() as u32, slot, output as u32],
            lamps,
            mount_pos: v4(
                shot.local.translation,
                (first_body + 1 + shot.body as u32) as f32,
            ),
            mount_rot: shot.local.rotation.into(),
            lens: spec.lens_polynomial(),
            optics: [
                w_mm / 2.0,
                h_mm / 2.0,
                spec.focal_length_mm / spec.f_number / 2000.0,
                spec.focus_m,
            ],
            time: [
                -shot.window_s,
                spec.readout_s,
                exposure_s,
                stored_flicker(scene, shot.end_s, exposure_s, spec.readout_s),
            ],
            sky: v4(sky_light, f32::from(!sky.windows.is_empty())),
            ground: v4(ground, if settings.is_some() { spec.glare } else { 0.0 }),
            response: mat(spec.sensitivity() * total),
            noise: [
                noisy * spec.noise_slope.powi(2) * gain,
                noisy * (spec.read_noise * gain).powi(2),
                sensor_pixels / (width * height) as f32,
                if settings.is_some() {
                    spec.clip_level
                } else {
                    1e9
                },
            ],
            balance: [1.0 / red, 1.0, 1.0 / blue, spec.shading_correction],
            correction: mat(spec.color_matrix(kelvin)),
            shading: std::array::from_fn(|i| interpolate(&spec.shading, i as f32 / 15.0)),
            tone: std::array::from_fn(|i| std::array::from_fn(|j| curve(4 * i + j))),
            grid_low: v4(grid_low, 0.0),
            grid: [grid[0], grid[1], grid[2], slot + texel],
            grid_step: v4(GRID_M, shot.haze_per_m),
            dirt: shot.dirt,
        });
    }
}

impl Batch {
    /// Garments as a last body that doesn't move, after the robots' so that their numbers stay. Their trees
    /// are built once per batch and world.
    fn add_cloth(&mut self, cloth: &Arc<Vec<ClothLook>>) {
        let key = Arc::as_ptr(cloth) as usize;
        if !self.cloth_roots.contains_key(&key) {
            let mut roots = Vec::new();
            for look in cloth.iter() {
                let mut normals = vec![Vec3::ZERO; look.points.len()];
                for t in look.triangles.iter() {
                    let [a, b, c] = t.map(|i| look.points[i as usize]);
                    let n = (b - a).cross(c - a);
                    for &i in t {
                        normals[i as usize] += n;
                    }
                }
                let vertices: Vec<Vertex> = look
                    .points
                    .iter()
                    .zip(&normals)
                    .map(|(&position, n)| Vertex {
                        position,
                        normal: n.normalize_or(Vec3::Y),
                        uv: Default::default(),
                    })
                    .collect();
                let mut triangles: Vec<Triangle> = look
                    .triangles
                    .iter()
                    .map(|&vertices| Triangle {
                        vertices,
                        surface: 0,
                    })
                    .collect();
                let tree = build_tree(&vertices, &mut triangles);
                let bounds = Bounds(tree[0].low, tree[0].high);
                let root = append(
                    &tree,
                    &vertices,
                    &triangles,
                    0,
                    &mut self.cloth_nodes,
                    &mut self.cloth_triangles,
                );
                roots.push((root, bounds));
            }
            self.cloth_roots.insert(key, roots);
        }
        let start = self.prims.len() as u32;
        for (look, &(root, bounds)) in cloth.iter().zip(&self.cloth_roots[&key]) {
            let Bounds(low, high) = bounds.padded(MARGIN_M);
            self.prims.push(GpuPrim {
                pos: v4(Vec3::ZERO, 4.0),
                rot: Quat::IDENTITY.into(),
                half: [0.0; 4],
                albedo: v4(look.albedo, 0.0),
                cache: [root, 0, 0, 0],
                tiles: [0; 4],
                low: v4(low, 0.0),
                high: v4(high, 0.0),
            });
        }
        self.bodies.push(GpuBody {
            prims: [start, self.prims.len() as u32, 0, 0],
            ..GpuBody::zeroed()
        });
    }
}

/// How much brighter or darker than average the fixed lamps are during this picture, for the
/// light stored with their mean brightness.
fn stored_flicker(scene: &Scene, end_s: f64, exposure_s: f32, readout_s: f32) -> f32 {
    let lumens: f32 = scene.lamps.iter().map(|(l, _)| l.lumens).sum();
    if scene.sky.sky_lux > 0.0 || lumens <= 0.0 {
        return 1.0;
    }
    let middle = end_s - (exposure_s + readout_s) as f64 / 2.0;
    let swing: f32 = scene
        .lamps
        .iter()
        .filter_map(|(lamp, _)| {
            let f = lamp.flicker?;
            let x = PI * f.hz * exposure_s;
            let phase = (middle * f.hz as f64).fract() as f32 * TAU + f.phase;
            Some(lamp.lumens * f.depth * x.sin() / x.max(1e-6) * phase.sin())
        })
        .sum();
    1.0 + swing / lumens
}
