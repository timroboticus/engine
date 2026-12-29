pub(crate) mod queries;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use bevy::{ecs::schedule::SingleThreadedExecutor, prelude::*, time::TimeUpdateStrategy};
use mujoco_rs::error::MjEditError;
use mujoco_rs::prelude::*;
use mujoco_rs::wrappers::mj_editing::{MjsBody, MjsGeom, MjtLimited};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::arena::Floor;
use crate::camera::{Film, Pose, Prim, Scene};
use crate::circuit::{AmbientTemperature, Circuit, Radio, SimRng};
use crate::cloth::ClothWorld;
use crate::dirt::Carpet;
use crate::health::DamageEffects;
use crate::imperfect::{ImperfectRng, Imperfections, contact};
use crate::light::{Lamp, Sky};
use crate::mesh::MeshAsset;
use crate::mj::{inertia_to_mj, quat_from_mj, quat_to_mj, vec_from_mj, vec_to_mj};
use crate::scene::{
    BodyDef, BodyTree, CARPET_ROLLING_M, Catch, Catches, GeomDef, JointDef, Shape, SimBody,
    SpawnOrder, StaticGeom, TreeBodies,
};
use crate::spread::{Spread, vary_body};
use crate::terrain::Heightfield;
use crate::visual::ShapeVisual;
use crate::weather::{Air, Sail, Weather, steadiness_n};

mod compile;
mod spare;
mod spec;
mod step;

use compile::*;
pub use compile::{export_mjcf, start_penetrations};
pub use spare::SpareBodies;
use spare::*;
use spec::*;
pub(crate) use spec::{HARD_S, JointExtra, JointExtras, clutch_name, horn, play_name};
pub(crate) use step::step;
use step::*;

/// ECS fixed-update rate: controllers, sensors and rendering see the world at this rate or
/// faster; physics runs [`PHYSICS_HZ`] / [`TIMESTEP_HZ`] steps per fixed update.
pub const TIMESTEP_HZ: f64 = 60.0;
/// Default physics rate: 16 steps per fixed update. About 1 kHz keeps stiff contacts and light
/// parts (wheels, feet) stable.
pub const PHYSICS_HZ: f64 = 960.0;

/// In worlds with a `Pad`: a held ball creeps 0.012 mm in 10 s at half of what friction holds, against 1.2 mm
/// without (docs/physics/cleaning-audit.md in the project root).
const NOSLIP_ITERATIONS: i32 = 5;

/// Seed for everything random in a simulation run (arena generation, sensor noise).
#[derive(Resource, Clone, Copy, Debug)]
pub struct SimSeed(pub u64);

/// The physics step, in `FixedUpdate`: a system that spawns or shoves things goes before it, one that reads where they
/// got to after it. Bevy picks the order of systems that don't say. The dirt's and the cameras' systems are in it too.
#[derive(SystemSet, Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PhysicsStep;

/// MuJoCo rigid-body physics, circuits and controllers at a fixed step. Works with or without a
/// window.
pub struct SimPlugin {
    pub seed: u64,
}

impl Plugin for SimPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(SimSeed(self.seed))
            .insert_resource(sensor_noise(self.seed))
            .insert_resource(Air::new(self.seed))
            .insert_resource(Time::<Fixed>::from_hz(TIMESTEP_HZ))
            .init_resource::<Physics>()
            .init_resource::<AmbientTemperature>()
            .init_resource::<Sky>()
            .init_resource::<Weather>()
            .init_resource::<DamageEffects>()
            .init_resource::<Imperfections>()
            .insert_resource(ImperfectRng::new(self.seed))
            .init_resource::<ClothWorld>()
            .add_systems(FixedUpdate, (compile, step).chain().in_set(PhysicsStep));
    }
}

fn sensor_noise(seed: u64) -> SimRng {
    // Salted, so that noise doesn't repeat the random numbers of an arena with the same seed.
    SimRng(ChaCha8Rng::seed_from_u64(seed ^ 0x5EED))
}

/// Restarts the world's randomness, for running another episode in the same world.
pub fn reseed(world: &mut World, seed: u64) {
    world.insert_resource(SimSeed(seed));
    world.insert_resource(sensor_noise(seed));
    world.insert_resource(Air::new(seed));
    world.insert_resource(ImperfectRng::new(seed));
}

/// An app without window or renderer where every `update()` advances exactly one fixed step
/// (1/60 s). After adding your own plugins, call `app.finish(); app.cleanup();` before the first
/// `update()`.
pub fn headless_app(seed: u64) -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, TransformPlugin, SimPlugin { seed }))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / TIMESTEP_HZ,
        )));
    // The first update of a clock only sets its starting point, so do that here. Otherwise the
    // first `update()` would simulate nothing.
    let mut clock = app.world_mut().resource_mut::<Time<Real>>();
    let startup = clock.startup();
    clock.update_with_instant(startup);
    // Training runs many of these at once, one per thread; parallel systems would only compete.
    app.add_plugins(single_threaded);
    app
}

fn single_threaded(app: &mut App) {
    for (_, schedule) in app.world_mut().resource_mut::<Schedules>().iter_mut() {
        schedule.set_executor(SingleThreadedExecutor::new());
    }
}

/// The MuJoCo world: everything spawned as [`BodyTree`] and [`StaticGeom`], compiled into one
/// model before the next step (and again whenever trees or geoms are added).
#[derive(Resource)]
pub struct Physics {
    /// Physics steps per second, a multiple of [`TIMESTEP_HZ`]. Set it before the first update.
    pub physics_hz: f64,
    model: Option<Arc<MjModel>>,
    pub(crate) data: Option<MjData<Arc<MjModel>>>,
    compiled: Vec<Entity>,
    /// Body entities and their MuJoCo body ids.
    bodies: Vec<(Entity, usize)>,
    /// The same, to look one up by the other: with thousands of bodies, searching the list took most of a step.
    ids: HashMap<Entity, usize>,
    entities: Vec<Option<Entity>>,
    /// Per geom: the [`BodyTree`] or [`StaticGeom`] entity it belongs to.
    geom_owner: Vec<Entity>,
    touches: BTreeSet<(Entity, Entity)>,
    /// Bodies of the same tree that touched: (tree, body, body).
    inner_touches: BTreeSet<(Entity, Entity, Entity)>,
    film: Film,
    /// For the next physics step: a force (N) and the point it acts at, or a torque (N·m) with no point.
    pushes: Vec<(Entity, Vec3, Option<Vec3>)>,
    /// For the next physics step: where to put bodies, and how they move (m/s) and turn (rad/s) there.
    places: Vec<(Entity, Transform, Vec3, Vec3)>,
    /// Worked out when the wind first blows.
    sails: Option<Vec<Sail>>,
    /// Whether MuJoCo still has forces of the wind.
    blown: bool,
    /// Of each degree of freedom, as compiled.
    dry_friction: Vec<f64>,
    /// Spare bodies that the model was compiled with, and where they wait.
    spares: usize,
    waiting: Vec3,
    /// Bodies that a new tree can take, the lowest last.
    free: Vec<usize>,
    /// Trees that sit in a body which another could take after them, and that body.
    slots: BTreeMap<Entity, usize>,
    /// A spare body compiled alone, to empty one with.
    blank: Option<MjModel>,
    /// What bodies were shoved by (m/s) since the last step: MuJoCo works out how bodies move only when it steps.
    shoved: BTreeMap<usize, Vec3>,
}

impl Default for Physics {
    fn default() -> Self {
        Self {
            physics_hz: PHYSICS_HZ,
            model: None,
            data: None,
            compiled: Vec::new(),
            bodies: Vec::new(),
            ids: HashMap::new(),
            entities: Vec::new(),
            geom_owner: Vec::new(),
            touches: BTreeSet::new(),
            inner_touches: BTreeSet::new(),
            film: Film::default(),
            pushes: Vec::new(),
            places: Vec::new(),
            sails: None,
            blown: false,
            dry_friction: Vec::new(),
            spares: 0,
            waiting: Vec3::ZERO,
            free: Vec::new(),
            slots: BTreeMap::new(),
            blank: None,
            shoved: BTreeMap::new(),
        }
    }
}

impl Physics {
    /// How many simple bodies can still join the world without compiling it again. See [`SpareBodies`].
    pub fn spares(&self) -> usize {
        self.free.len()
    }

    fn id_of(&self, body: Entity) -> Option<usize> {
        self.ids.get(&body).copied()
    }

    fn entity_of(&self, id: usize) -> Option<Entity> {
        self.entities.get(id).copied().flatten()
    }

    /// After `bodies` changed.
    fn index(&mut self) {
        self.ids = self.bodies.iter().copied().collect();
        let bodies = self.model.as_ref().map_or(0, |m| m.ffi().nbody as usize);
        self.entities = vec![None; bodies];
        for &(entity, id) in &self.bodies {
            self.entities[id] = Some(entity);
        }
    }

    /// Simulated time.
    pub fn time_s(&self) -> f64 {
        self.data.as_ref().map_or(0.0, |d| d.ffi().time)
    }

    #[cfg(test)]
    pub(crate) fn data_mut(&mut self) -> Option<&mut Data> {
        self.data.as_mut()
    }

    /// The compiled model, e.g. to save it as MJCF for inspection.
    pub fn model(&self) -> Option<&MjModel> {
        self.model.as_deref()
    }

    /// The static geoms and other trees that a tree touched at any moment of the last update.
    pub fn touching(&self, tree: Entity) -> impl Iterator<Item = Entity> + '_ {
        self.touches.iter().filter_map(move |&(a, b)| {
            if a == tree {
                Some(b)
            } else {
                (b == tree).then_some(a)
            }
        })
    }

    /// Pairs of a tree's own bodies that touched each other at any moment of the last update. Bodies
    /// next to each other in the tree never do.
    pub fn touching_itself(&self, tree: Entity) -> impl Iterator<Item = (Entity, Entity)> + '_ {
        let own = self.inner_touches.iter().filter(move |t| t.0 == tree);
        own.map(|&(_, a, b)| (a, b))
    }

    /// Which of a tree's own bodies touch what now: pairs of a body and the static geom or other tree
    /// that it touches.
    pub fn bodies_touching(&self, tree: Entity) -> BTreeSet<(Entity, Entity)> {
        let Some(data) = &self.data else {
            return BTreeSet::new();
        };
        let pairs = data.contact().iter().filter_map(|contact| {
            let [a, b] = contact.geom.map(|g| g as usize);
            let (own, other) = if self.geom_owner[a] == tree {
                (a, b)
            } else {
                (b, a)
            };
            let touched = self.geom_owner[other];
            if self.geom_owner[own] != tree || touched == tree {
                return None;
            }
            let id = data.model().geom_bodyid()[own] as usize;
            let body = self.entity_of(id)?;
            Some((body, touched))
        });
        pairs.collect()
    }

    /// Solid shapes of different trees, or of a tree and a static geom, that are inside each other by more
    /// than `depth_m`, whatever MuJoCo's contact filters say: (geom, geom, depth), deepest first. Things may
    /// never pass through each other, so a test can ask this of any world. The last field says whether MuJoCo
    /// has a contact between them: if not, a filter lets them through; if so, the contact is too soft.
    pub fn overlaps(&mut self, depth_m: f64) -> Vec<(String, String, f64, bool)> {
        self.inside(depth_m, false)
    }

    /// Like [`Physics::overlaps`], and also static geoms inside each other: whatever a generator made that
    /// passes through something else. Ask it right after spawning a world, to check the generator.
    pub fn penetrations(&mut self, tolerance_m: f64) -> Vec<(String, String, f64, bool)> {
        self.inside(tolerance_m, true)
    }

    fn inside(&mut self, depth_m: f64, statics: bool) -> Vec<(String, String, f64, bool)> {
        let Some(data) = &mut self.data else {
            return Vec::new();
        };
        let model = data.model().clone();
        let solid: Vec<usize> = (0..model.ffi().ngeom as usize)
            .filter(|&g| model.geom_contype()[g] | model.geom_conaffinity()[g] != 0)
            .collect();
        let fixed = |g: usize| model.body_weldid()[model.geom_bodyid()[g] as usize] == 0;
        let mut found = Vec::new();
        for (i, &a) in solid.iter().enumerate() {
            for &b in &solid[i + 1..] {
                let both_fixed = fixed(a) && fixed(b);
                if self.geom_owner[a] == self.geom_owner[b] || both_fixed && !statics {
                    continue;
                }
                let [pa, pb] = [a, b].map(|g| data.geom_xpos()[g]);
                let apart = (0..3).map(|k| (pa[k] - pb[k]).powi(2)).sum::<f64>().sqrt();
                let planes = [a, b].map(|g| model.geom_type()[g] == MjtGeomBase::mjGEOM_PLANE);
                if !planes.contains(&true)
                    && apart > model.geom_rbound()[a] + model.geom_rbound()[b]
                {
                    continue;
                }
                let distance = data.geom_distance(a, b, 0.0, None);
                if distance < -depth_m {
                    let name = |g| {
                        model
                            .id_to_name(MjtObjBase::mjOBJ_GEOM, g)
                            .map_or_else(|| format!("geom {g}"), str::to_owned)
                    };
                    let touching = data.contact().iter().any(|c| {
                        let [x, y] = c.geom.map(|g| g as usize);
                        (x, y) == (a, b) || (y, x) == (a, b)
                    });
                    found.push((name(a), name(b), -distance, touching));
                }
            }
        }
        found.sort_by(|x, y| y.2.total_cmp(&x.2));
        found
    }

    /// Whether a body is at rest and skipped until something wakes it.
    pub fn asleep(&self, body: Entity) -> bool {
        let Some(data) = &self.data else { return false };
        let body = self.id_of(body);
        body.is_some_and(|id| data.body_awake()[id] == MjtSleepState::mjS_ASLEEP)
    }

    /// Contacts of sleeping things are not in MuJoCo's list, but haven't changed.
    fn forget_touches(&mut self) {
        let mut touches = std::mem::take(&mut self.touches);
        touches.retain(|&(a, b)| self.asleep(a) || self.asleep(b));
        self.touches = touches;
        let mut inner = std::mem::take(&mut self.inner_touches);
        inner.retain(|&(tree, ..)| self.asleep(tree));
        self.inner_touches = inner;
    }

    fn record_touches(&mut self) {
        let Some(data) = &self.data else { return };
        for contact in data.contact() {
            let [a, b] = contact.geom.map(|g| self.geom_owner[g as usize]);
            if a != b {
                self.touches.insert((a.min(b), a.max(b)));
            } else {
                let body = |geom: i32| {
                    let id = data.model().geom_bodyid()[geom as usize] as usize;
                    self.entity_of(id)
                };
                let [first, second] = contact.geom.map(body);
                if let (Some(first), Some(second)) = (first, second) {
                    let pair = (a, first.min(second), first.max(second));
                    self.inner_touches.insert(pair);
                }
            }
        }
    }

    /// Gets ready for wind, or takes its forces away once it is over.
    fn catch_wind(&mut self, world: &World, windy: bool) {
        if !windy {
            if std::mem::take(&mut self.blown)
                && let Some(data) = &mut self.data
            {
                data.xfrc_applied_mut().fill([0.0; 6]);
            }
            return;
        }
        self.blown = true;
        let (None, Some(model), Some(data)) = (&self.sails, self.model.as_deref(), &self.data)
        else {
            return;
        };
        let floor_friction = world.resource::<Weather>().floor_friction;
        let mut sails = Vec::new();
        for &tree in &self.compiled {
            let Some(BodyTree(root)) = world.get::<BodyTree>(tree) else {
                continue;
            };
            let robot = world.get::<Circuit>(tree).is_some();
            let prefix = prefix(tree);
            let ids = ModelIds { model, prefix };
            let mut bodies = vec![root];
            while let Some(def) = bodies.pop() {
                bodies.extend(&def.children);
                // A tree in a spare body has that body's name in the model.
                let slot = self.slots.get(&tree).copied();
                let Some(id) = slot.or_else(|| ids.body(&def.name)) else {
                    continue;
                };
                let holds_n = (!robot).then(|| {
                    let pose = Transform::from_translation(vec_from_mj(&data.xpos()[id]))
                        .with_rotation(quat_from_mj(&data.xquat()[id]));
                    let center = vec_from_mj(&data.xipos()[id]);
                    steadiness_n(def, pose, center, floor_friction)
                });
                sails.extend(Sail::new(def, id, holds_n));
            }
        }
        self.sails = Some(sails);
    }

    /// Adds dry friction to degrees of freedom, on top of what they were compiled with.
    fn stiffen(&mut self, friction: &BTreeMap<usize, f32>) {
        let (Some(model), Some(data)) = (&self.model, &mut self.data) else {
            return;
        };
        let mut worn = MjModel::clone(model);
        for (&dof, &more) in friction {
            let total = self.dry_friction[dof] + f64::from(more);
            // SAFETY: `dof` is one of the model's, and nobody else has this copy yet.
            unsafe { *worn.ffi_mut().dof_frictionloss.add(dof) = total };
        }
        for (dof, &compiled) in self.dry_friction.iter().enumerate() {
            if !friction.contains_key(&dof) {
                // SAFETY: as above.
                unsafe { *worn.ffi_mut().dof_frictionloss.add(dof) = compiled };
            }
        }
        let worn = Arc::new(worn);
        data.swap_model(worn.clone());
        self.model = Some(worn);
    }

    /// Sets how far joints turn against their horns, by tendon name, on the model.
    fn widen_play(&mut self, tree: Entity, play: &[(String, f32)]) {
        let (Some(model), Some(data)) = (&self.model, &mut self.data) else {
            return;
        };
        let mut worn = MjModel::clone(model);
        let ids = ModelIds {
            model,
            prefix: prefix(tree),
        };
        for (name, half) in play {
            if let Some(tendon) = ids.tendon(name) {
                let half = f64::from(*half);
                // SAFETY: `tendon` is one of the model's, and nobody else has this copy yet.
                unsafe {
                    *worn.ffi_mut().tendon_range.add(2 * tendon) = -half;
                    *worn.ffi_mut().tendon_range.add(2 * tendon + 1) = half;
                }
            }
        }
        let worn = Arc::new(worn);
        data.swap_model(worn.clone());
        self.model = Some(worn);
    }

    /// Angle (rad, 0 in the pose in which the body is defined) and velocity (rad/s) of the hinge that the body named
    /// `body` of a tree turns on. `None` before the first update, and for bodies without a hinge.
    pub fn hinge(&self, tree: Entity, body: &str) -> Option<(f32, f32)> {
        let (model, data) = (self.model.as_deref()?, self.data.as_ref()?);
        let prefix = prefix(tree);
        let joint = ModelIds { model, prefix }.joint_of(body)?;
        if model.jnt_type()[joint] != MjtJoint::mjJNT_HINGE {
            return None;
        }
        let angle = data.qpos()[model.jnt_qposadr()[joint] as usize];
        let velocity = data.qvel()[model.jnt_dofadr()[joint] as usize];
        Some((angle as f32, velocity as f32))
    }

    /// Each catch with the joint's place in `qpos` and its degree of freedom.
    fn catches(&self, world: &mut World) -> Vec<(usize, usize, Catch)> {
        let Some(model) = self.model.as_deref() else {
            return Vec::new();
        };
        let mut found = Vec::new();
        let mut trees = world.query::<(Entity, &Catches)>();
        for (tree, catches) in trees.iter(world) {
            let ids = ModelIds {
                model,
                prefix: prefix(tree),
            };
            for catch in &catches.0 {
                if let Some(joint) = ids.joint_of(&catch.body) {
                    let qpos = model.jnt_qposadr()[joint] as usize;
                    let dof = model.jnt_dofadr()[joint] as usize;
                    found.push((qpos, dof, catch.clone()));
                }
            }
        }
        found
    }

    /// Place (m) and speed (m/s) of a body on a [`JointDef::Slide`], 0 in the pose in which it is defined.
    pub fn slide(&self, tree: Entity, body: &str) -> Option<(f32, f32)> {
        let (model, data) = (self.model.as_deref()?, self.data.as_ref()?);
        let prefix = prefix(tree);
        let joint = ModelIds { model, prefix }.joint_of(body)?;
        if model.jnt_type()[joint] != MjtJoint::mjJNT_SLIDE {
            return None;
        }
        let place = data.qpos()[model.jnt_qposadr()[joint] as usize];
        let speed = data.qvel()[model.jnt_dofadr()[joint] as usize];
        Some((place as f32, speed as f32))
    }

    /// Linear and angular velocity of a body entity's frame in the world (Bevy frame), as it was at the end of the
    /// last update plus what it was shoved by since.
    pub fn body_velocity(&self, body: Entity) -> Option<(Vec3, Vec3)> {
        let data = self.data.as_ref()?;
        let id = self.id_of(body)?;
        let res = data.object_velocity(MjtObjBase::mjOBJ_BODY, id, false);
        let mut linear = vec_from_mj(&[res[3], res[4], res[5]]);
        let root = data.model().body_rootid()[id] as usize;
        if let Some(&by_mps) = self.shoved.get(&root) {
            linear += by_mps;
        }
        Some((linear, vec_from_mj(&[res[0], res[1], res[2]])))
    }

    /// Puts a body that moves freely somewhere else, with everything attached to it, where it then moves (m/s) and turns
    /// (rad/s), all in the world. Like a push it is done when the physics steps, so it also works on a body spawned in
    /// the same step: call it before [`PhysicsStep`]. For what somebody else moves: a program beside this one, a test.
    pub fn place(&mut self, body: Entity, at: Transform, velocity_mps: Vec3, turn_rad_s: Vec3) {
        self.places.push((body, at, velocity_mps, turn_rad_s));
    }

    fn put_in_place(&mut self) {
        let places = std::mem::take(&mut self.places);
        let (Some(model), Some(data)) = (self.model.as_deref(), self.data.as_mut()) else {
            return;
        };
        for &(body, at, velocity, turn) in &places {
            let Some(&id) = self.ids.get(&body) else {
                continue;
            };
            let joint = model.body_jntadr()[id];
            if joint < 0 || model.jnt_type()[joint as usize] != MjtJoint::mjJNT_FREE {
                continue;
            }
            let q = model.jnt_qposadr()[joint as usize] as usize;
            let v = model.jnt_dofadr()[joint as usize] as usize;
            // MuJoCo counts how a free body turns along its own axes.
            let turn = vec_to_mj(at.rotation.inverse() * turn);
            let qpos = &mut data.qpos_mut()[q..q + 7];
            qpos[..3].copy_from_slice(&vec_to_mj(at.translation));
            qpos[3..].copy_from_slice(&quat_to_mj(at.rotation));
            let qvel = &mut data.qvel_mut()[v..v + 6];
            qvel[..3].copy_from_slice(&vec_to_mj(velocity));
            qvel[3..].copy_from_slice(&turn);
            if qvel.iter().all(|&v| v == 0.0) {
                qvel[0] = WAKES;
            }
        }
        // Pushes act on where bodies are.
        if !places.is_empty() && !self.pushes.is_empty() {
            data.forward();
        }
    }

    /// Pushes a body with a force (N) at a point, both in the world, during the next physics step: call it in
    /// `FixedUpdate`, before [`PhysicsStep`], in every step to keep pushing. Pushes add up, wake what sleeps, and
    /// work on any body, also one on a hinge or a slide, or one spawned in the same step. The point moves along
    /// with the body, but doesn't turn with it.
    pub fn push(&mut self, body: Entity, force_n: Vec3, at: Vec3) {
        self.pushes.push((body, force_n, Some(at)));
    }

    /// Like [`Physics::push`], with a torque (N·m) that turns the body around the axis it points along.
    pub fn twist(&mut self, body: Entity, torque_nm: Vec3) {
        self.pushes.push((body, torque_nm, None));
    }

    /// The pushes for this step: force and torque about the center of mass, by MuJoCo's body ids.
    fn take_pushes(&mut self) -> Vec<(usize, [f64; 6])> {
        let mut pushes = BTreeMap::<usize, [f64; 6]>::new();
        let given = std::mem::take(&mut self.pushes);
        let Some(data) = &self.data else {
            return Vec::new();
        };
        for (body, push, at) in given {
            let Some(&(_, id)) = self.bodies.iter().find(|(e, _)| *e == body) else {
                continue;
            };
            let (force, torque) = match at {
                Some(at) => (push, (at - vec_from_mj(&data.xipos()[id])).cross(push)),
                None => (Vec3::ZERO, push),
            };
            let more = [vec_to_mj(force), vec_to_mj(torque)];
            let sum = pushes.entry(id).or_default();
            for (sum, more) in sum.iter_mut().zip(more.as_flattened()) {
                *sum += more;
            }
        }
        pushes.into_iter().collect()
    }

    /// Adds to the velocity (m/s, Bevy frame) of a body that moves freely, with everything attached to
    /// it, and wakes it.
    pub fn shove(&mut self, body: Entity, by_mps: Vec3) {
        let Some(id) = self.id_of(body) else {
            return;
        };
        let (Some(model), Some(data)) = (self.model.as_deref(), self.data.as_mut()) else {
            return;
        };
        let joint = model.body_jntadr()[id];
        if joint < 0 || model.jnt_type()[joint as usize] != MjtJoint::mjJNT_FREE {
            return;
        }
        let at = model.jnt_dofadr()[joint as usize] as usize;
        let speed = &mut data.qvel_mut()[at..at + 3];
        for (speed, by) in speed.iter_mut().zip(vec_to_mj(by_mps)) {
            *speed += by;
        }
        *self.shoved.entry(id).or_default() += by_mps;
    }
}

pub(crate) type Data = MjData<Arc<MjModel>>;

/// Ids into the compiled model, for a circuit's mounts.
pub(crate) struct ModelIds<'a> {
    pub model: &'a MjModel,
    pub prefix: String,
}

impl ModelIds<'_> {
    pub fn body(&self, name: &str) -> Option<usize> {
        self.model
            .name_to_id(MjtObjBase::mjOBJ_BODY, &format!("{}{name}", self.prefix))
    }

    /// Of a shape of a body: one geom, or one per convex piece of a mesh.
    pub fn geoms(&self, body: &str, geom: &str) -> Vec<usize> {
        let name = format!("{}{body}/{geom}", self.prefix);
        let id = |n: &str| self.model.name_to_id(MjtObjBase::mjOBJ_GEOM, n);
        if let Some(g) = id(&name) {
            return vec![g];
        }
        (0..).map_while(|i| id(&format!("{name}/{i}"))).collect()
    }

    pub fn joint_of(&self, body: &str) -> Option<usize> {
        self.model
            .name_to_id(MjtObjBase::mjOBJ_JOINT, &format!("{}{body}", self.prefix))
    }

    pub fn tendon(&self, name: &str) -> Option<usize> {
        self.model
            .name_to_id(MjtObjBase::mjOBJ_TENDON, &format!("{}{name}", self.prefix))
    }

    pub fn actuator(&self, name: &str) -> Option<usize> {
        self.model.name_to_id(
            MjtObjBase::mjOBJ_ACTUATOR,
            &format!("{}{name}", self.prefix),
        )
    }

    pub fn sensor(&self, name: &str) -> Option<usize> {
        self.model
            .name_to_id(MjtObjBase::mjOBJ_SENSOR, &format!("{}{name}", self.prefix))
    }
}

fn prefix(tree: Entity) -> String {
    format!("{}/", tree.to_bits())
}
