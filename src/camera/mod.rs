//! Cameras on robots: pictures as a real sensor would take them, traced on the GPU.
//!
//! A world only takes [`Shot`]s: what its cameras faced, and how everything moved meanwhile. One
//! [`Renderer`] turns the shots of any number of worlds into pictures. [`CameraPlugin`] does all
//! of it for a single world.

mod control;
mod render;
mod scene;
mod spec;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::sync::Arc;

use bevy::prelude::*;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

pub use control::CameraSettings;
pub use render::Renderer;
pub use spec::{Calibration, CameraSpec};

use crate::circuit::Circuit;
use crate::light::Lamp;
use crate::sim::Physics;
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
    /// Time covered by `motion`.
    window_s: f32,
    /// `None` for the first picture, which is measured first.
    settings: Option<CameraSettings>,
    max_exposure_s: f32,
    seed: u32,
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

/// Everything observable about a running camera.
#[derive(Clone, Debug, Default)]
pub struct CameraState {
    /// The newest one that the computer has received.
    pub picture: Option<Arc<Picture>>,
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
}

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
            window_s,
            settings,
            max_exposure_s,
            seed: rng.random(),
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

/// Computes the pictures of every camera in the world, right after each simulation step.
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
            .add_systems(FixedUpdate, take_pictures.after(crate::sim::step));
    }
}

#[derive(Resource, Default)]
enum GpuSlot {
    #[default]
    Unopened,
    Open(Box<Renderer>),
    Missing,
}

fn take_pictures(world: &mut World) {
    let mut shots = take_shots(world);
    if shots.is_empty() {
        return;
    }
    let mut gpu = world.remove_resource::<GpuSlot>().unwrap_or_default();
    if matches!(gpu, GpuSlot::Unopened) {
        gpu = match Renderer::new() {
            Ok(renderer) => GpuSlot::Open(Box::new(renderer)),
            Err(error) => {
                error!("{error}");
                GpuSlot::Missing
            }
        };
    }
    if let GpuSlot::Open(renderer) = &mut gpu {
        let size = world.resource::<PreviewSize>().0;
        let small = shots.len();
        if let Some((width, height)) = size {
            shots.push(shots[0].resized(width, height, PictureFormat::default().samples));
        }
        let mut photos = renderer.render(&shots);
        if photos.len() > small {
            world.resource_mut::<Preview>().0 = photos.pop().map(|photo| photo.picture);
        }
        deliver(world, photos);
    }
    world.insert_resource(gpu);
}
