//! Cameras on robots: pictures as a real sensor would take them, traced on the GPU.
//!
//! A world only takes [`Shot`]s: what its cameras faced, and how everything moved meanwhile. One
//! [`Renderer`] turns the shots of any number of worlds into pictures. [`CameraPlugin`] does all
//! of it for a single world.

mod assets;
mod control;
mod render;
mod scene;
mod spec;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use bevy::prelude::*;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

pub use control::CameraSettings;
pub use render::Renderer;
pub use spec::{Calibration, CameraSpec, DepthSpec};

use crate::circuit::{Circuit, SampleClock, TagPicture};
use crate::light::Lamp;
use crate::sim::{Physics, TIMESTEP_HZ};
use control::AutoControl;
pub(crate) use scene::{Film, Pose, Prim, Scene};

/// What a program asks of its cameras.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PictureFormat {
    /// The whole sensor is scaled down to this. At least 32×18.
    pub width: u32,
    pub height: u32,
    pub rate_hz: f32,
    /// Light paths per pixel, a square number. More is slower and has less noise of its own.
    pub samples: u32,
}

impl Default for PictureFormat {
    fn default() -> Self {
        Self {
            width: 640,
            height: 360,
            rate_hz: 30.0,
            samples: 4,
        }
    }
}

#[derive(Clone, PartialEq)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    /// 8-bit sRGB, row by row from the top left.
    pub rgb: Vec<u8>,
    pub settings: CameraSettings,
    /// Simulated time at which the last row was read.
    pub taken_s: f64,
}

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Picture({}x{}, {:?})",
            self.width, self.height, self.settings
        )
    }
}

/// A picture that was taken but not computed yet.
#[derive(Clone, Debug)]
pub struct Shot {
    robot: Entity,
    mount: usize,
    scene: Arc<Scene>,
    spec: Arc<CameraSpec>,
    width: u32,
    height: u32,
    samples: u32,
    body: usize,
    local: Transform,
    motion: Vec<[Pose; scene::KEYS]>,
    /// Lamps on robots: brightness now, body and pose on it.
    lamps: Vec<(Lamp, usize, Transform)>,
    end_s: f64,
    /// When the robot gets the picture or sets up the next one, whichever is first.
    due_s: f64,
    /// Time covered by `motion`.
    window_s: f32,
    /// `None` for the first picture, which is measured first.
    settings: Option<CameraSettings>,
    max_exposure_s: f32,
    haze_per_m: f32,
    dirt: [f32; 4],
    seed: u32,
    cloth: Option<Arc<Vec<crate::cloth::ClothLook>>>,
}

impl Shot {
    /// The same moment in another resolution, for example to show it.
    pub fn resized(&self, width: u32, height: u32, samples: u32) -> Self {
        Self {
            width,
            height,
            samples,
            ..self.clone()
        }
    }
}

/// A finished picture on its way to the robot that took it.
#[derive(Clone, Debug)]
pub struct Photo {
    robot: Entity,
    mount: usize,
    metered: bool,
    pub picture: Arc<Picture>,
    zones: Vec<Vec3>,
}

/// The distances that a program asks of its depth cameras: single pixels, spread evenly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthFormat {
    pub width: u32,
    pub height: u32,
    /// At most the camera's own.
    pub rate_hz: f32,
}

impl Default for DepthFormat {
    fn default() -> Self {
        Self {
            width: 16,
            height: 9,
            rate_hz: 10.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DepthPicture {
    pub width: u32,
    pub height: u32,
    /// Distance along the camera's axis, row by row from the top left. `NaN` where it sees nothing
    /// within its range.
    pub distances_m: Vec<f32>,
    pub taken_s: f32,
}

/// Everything observable about a running camera.
#[derive(Clone, Debug, Default)]
pub struct CameraState {
    /// The newest one that the computer has received.
    pub picture: Option<Arc<Picture>>,
    pub depth: Option<Arc<DepthPicture>>,
    /// The newest look for tags, if any were asked for.
    pub tags: Option<TagPicture>,
}

/// A camera on a robot.
pub(crate) struct CameraMount {
    pub part: usize,
    /// The computer it is wired to.
    pub host: usize,
    pub body: String,
    pub local: Transform,
    pub spec: Arc<CameraSpec>,
    pub format: PictureFormat,
    /// Index of `body` in the scene.
    pub link: Option<usize>,
    control: AutoControl,
    started_s: Option<f64>,
    taken: u64,
    shot: Option<Shot>,
    on_the_way: VecDeque<(f64, Arc<Picture>)>,
    pub depth_format: DepthFormat,
    pub depth_clock: SampleClock,
    pub depth_on_the_way: VecDeque<DepthPicture>,
    /// Dust on its lens: middle (x and y as shares of the picture's width), radius (the same) and cover.
    pub dirt: [f32; 4],
}

/// No dust; the radius only keeps the shader's arithmetic finite.
pub(crate) const CLEAN_LENS: [f32; 4] = [0.5, 0.5, 0.5, 0.0];

impl CameraMount {
    pub fn new(part: usize, host: usize, body: &str, local: Transform, spec: &CameraSpec) -> Self {
        Self {
            part,
            host,
            body: body.into(),
            local,
            spec: Arc::new(spec.clone()),
            format: PictureFormat::default(),
            link: None,
            control: AutoControl::default(),
            started_s: None,
            taken: 0,
            shot: None,
            on_the_way: VecDeque::new(),
            depth_format: DepthFormat::default(),
            depth_clock: SampleClock::default(),
            depth_on_the_way: VecDeque::new(),
            dirt: CLEAN_LENS,
        }
    }

    pub fn stop(&mut self) {
        self.control = AutoControl::default();
        self.started_s = None;
        self.shot = None;
        self.on_the_way.clear();
    }

    fn max_exposure_s(&self) -> f32 {
        let (longest, _) = *self.spec.exposure_stages.last().expect("checked");
        longest.min(1.0 / self.format.rate_hz)
    }

    /// Takes a picture if one ends now. A picture nobody computed is dropped for the new one.
    pub fn film(
        &mut self,
        now: f64,
        film: &Film,
        robot: Entity,
        mount: usize,
        lamps: &[(Lamp, usize, Transform)],
        rng: &mut ChaCha8Rng,
    ) {
        let start = *self.started_s.get_or_insert_with(|| {
            self.taken = 0;
            now
        });
        let due = start + (self.taken + 1) as f64 / self.format.rate_hz as f64;
        if now + 1e-6 < due {
            return;
        }
        self.taken += 1;
        let (Some(scene), Some(body)) = (&film.scene, self.link) else {
            return;
        };
        let settings = self.control.next();
        let max_exposure_s = self.max_exposure_s();
        let window_s = self.spec.readout_s + settings.map_or(max_exposure_s, |s| s.exposure_s);
        self.shot = Some(Shot {
            robot,
            mount,
            scene: scene.clone(),
            spec: self.spec.clone(),
            width: self.format.width,
            height: self.format.height,
            samples: self.format.samples,
            body,
            local: self.local,
            motion: film.motion(now - window_s as f64, now),
            lamps: lamps.to_vec(),
            end_s: now,
            due_s: now + f64::from(self.spec.delay_s.min(1.0 / self.format.rate_hz)),
            window_s,
            settings,
            max_exposure_s,
            haze_per_m: film.haze_per_m,
            dirt: self.dirt,
            seed: rng.random(),
            cloth: film.cloth.clone(),
        });
    }

    /// The newest picture that has reached the computer by now.
    pub fn received(&mut self, now: f64) -> Option<Arc<Picture>> {
        let mut newest = None;
        while self.on_the_way.front().is_some_and(|(at, _)| *at <= now) {
            newest = self.on_the_way.pop_front().map(|(_, picture)| picture);
        }
        newest
    }

    fn deliver(&mut self, photo: Photo) {
        // Switched off in the meantime.
        if self.started_s.is_none() {
            return;
        }
        let used = photo.picture.settings;
        if photo.metered {
            self.control.start(used);
        }
        let max_exposure_s = self.max_exposure_s();
        self.control
            .update(&self.spec, max_exposure_s, used, &photo.zones);
        // A camera that has just been started is treated as if it had been on for a while.
        let delay = if photo.metered {
            0.0
        } else {
            self.spec.delay_s as f64
        };
        self.on_the_way
            .push_back((photo.picture.taken_s + delay, photo.picture));
    }
}

/// Pictures taken since the last call. Compute and [`deliver`] them before the camera takes
/// another, or it is dropped.
pub fn take_shots(world: &mut World) -> Vec<Shot> {
    let mut shots = Vec::new();
    for mut circuit in world.query::<&mut Circuit>().iter_mut(world) {
        // Without this, looking at it would mark every circuit as changed.
        if circuit.cameras.iter().any(|c| c.shot.is_some()) {
            shots.extend(circuit.cameras.iter_mut().filter_map(|c| c.shot.take()));
        }
    }
    shots
}

/// Hands pictures to the robots that took them. They arrive after the camera's delay.
pub fn deliver(world: &mut World, photos: impl IntoIterator<Item = Photo>) {
    let now = world.resource::<Physics>().time_s();
    for photo in photos {
        let Some(mut circuit) = world.get_mut::<Circuit>(photo.robot) else {
            continue;
        };
        let mount = photo.mount;
        circuit.cameras[mount].deliver(photo);
        circuit.receive_pictures(now);
    }
}

/// Computes the pictures of every camera in the world. They are computed in the background, and
/// the simulation only waits for one that a robot would already have.
#[derive(Default)]
pub struct CameraPlugin {
    /// Also computes each picture in this size, for people to look at. Programs that use small
    /// pictures are hard to follow otherwise.
    pub preview: Option<(u32, u32)>,
}

#[derive(Resource)]
struct PreviewSize(Option<(u32, u32)>);

/// The newest large picture, see [`CameraPlugin::preview`].
#[derive(Resource, Default)]
pub struct Preview(pub Option<Arc<Picture>>);

impl Plugin for CameraPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<GpuSlot>()
            .insert_resource(PreviewSize(self.preview))
            .init_resource::<Preview>()
            .add_systems(
                FixedUpdate,
                take_pictures
                    .after(crate::sim::step)
                    .in_set(crate::sim::PhysicsStep),
            );
    }
}

#[derive(Resource, Default)]
enum GpuSlot {
    #[default]
    Unopened,
    Open(Worker),
    Missing,
}

struct Worker {
    /// `None` only while it is dropped.
    shots: Option<Sender<Vec<Shot>>>,
    thread: Option<JoinHandle<()>>,
    photos: Mutex<Receiver<Vec<Photo>>>,
    running: Option<Running>,
}

struct Running {
    due_s: f64,
    with_preview: bool,
}

impl Worker {
    fn start() -> Result<Self, String> {
        let renderer = Renderer::new()?;
        let (shots, to_do) = channel::<Vec<Shot>>();
        let (done, photos) = channel();
        let thread = std::thread::spawn(move || {
            for shots in to_do {
                if done.send(renderer.render(&shots)).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            shots: Some(shots),
            thread: Some(thread),
            photos: Mutex::new(photos),
            running: None,
        })
    }

    /// Hands over finished pictures, and waits for them if `now` is the last moment.
    fn collect(&mut self, world: &mut World, now: f64) {
        let Some(running) = &self.running else {
            return;
        };
        let photos = self.photos.get_mut().expect("only used here");
        let next_update = now + 1.0 / TIMESTEP_HZ + 1e-6;
        let photos = if running.due_s <= next_update {
            photos.recv().ok()
        } else {
            photos.try_recv().ok()
        };
        let Some(mut photos) = photos else {
            return;
        };
        if running.with_preview {
            world.resource_mut::<Preview>().0 = photos.pop().map(|photo| photo.picture);
        }
        self.running = None;
        deliver(world, photos);
    }
}

impl Drop for Worker {
    /// Graphics drivers crash if the program ends while a thread still closes the graphics card.
    fn drop(&mut self) {
        self.shots = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn take_pictures(world: &mut World) {
    let now = world.resource::<Physics>().time_s();
    let mut gpu = world.remove_resource::<GpuSlot>().unwrap_or_default();
    if let GpuSlot::Open(worker) = &mut gpu {
        worker.collect(world, now);
    }
    let mut shots = take_shots(world);
    if !shots.is_empty() && matches!(gpu, GpuSlot::Unopened) {
        gpu = match Worker::start() {
            Ok(worker) => GpuSlot::Open(worker),
            Err(error) => {
                error!("{error}");
                GpuSlot::Missing
            }
        };
    }
    if let GpuSlot::Open(worker) = &mut gpu
        && !shots.is_empty()
    {
        // Of several robots, some may take a picture while those of others are computed.
        if let Some(running) = &mut worker.running {
            running.due_s = now;
            worker.collect(world, now);
        }
        let preview = world.resource::<PreviewSize>().0;
        // The first picture sets up the camera and arrives at once.
        let first = shots.iter().any(|shot| shot.settings.is_none());
        let due_s = shots.iter().map(|s| s.due_s).fold(f64::INFINITY, f64::min);
        if let Some((width, height)) = preview {
            shots.push(shots[0].resized(width, height, PictureFormat::default().samples));
        }
        worker.running = Some(Running {
            due_s: if first { now } else { due_s },
            with_preview: preview.is_some(),
        });
        if worker.shots.as_ref().is_some_and(|s| s.send(shots).is_ok()) {
            worker.collect(world, now);
        }
    }
    world.insert_resource(gpu);
}
