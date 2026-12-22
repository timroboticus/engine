pub(crate) mod queries;

use std::collections::{BTreeMap, BTreeSet, HashSet};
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
            .add_systems(FixedUpdate, (compile, step).chain());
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
    data: Option<MjData<Arc<MjModel>>>,
    compiled: Vec<Entity>,
    /// Body entities and their MuJoCo body ids.
    bodies: Vec<(Entity, usize)>,
    /// Per geom: the [`BodyTree`] or [`StaticGeom`] entity it belongs to.
    geom_owner: Vec<Entity>,
    touches: BTreeSet<(Entity, Entity)>,
    /// Bodies of the same tree that touched: (tree, body, body).
    inner_touches: BTreeSet<(Entity, Entity, Entity)>,
    film: Film,
    /// Worked out when the wind first blows.
    sails: Option<Vec<Sail>>,
    /// Whether MuJoCo still has forces of the wind.
    blown: bool,
    /// Of each degree of freedom, as compiled.
    dry_friction: Vec<f64>,
}

impl Default for Physics {
    fn default() -> Self {
        Self {
            physics_hz: PHYSICS_HZ,
            model: None,
            data: None,
            compiled: Vec::new(),
            bodies: Vec::new(),
            geom_owner: Vec::new(),
            touches: BTreeSet::new(),
            inner_touches: BTreeSet::new(),
            film: Film::default(),
            sails: None,
            blown: false,
            dry_friction: Vec::new(),
        }
    }
}

impl Physics {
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
            let body = self.bodies.iter().find(|b| b.1 == id)?.0;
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
        let body = self.bodies.iter().find(|(e, _)| *e == body);
        body.is_some_and(|&(_, id)| data.body_awake()[id] == MjtSleepState::mjS_ASLEEP)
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
                    self.bodies.iter().find(|b| b.1 == id).map(|b| b.0)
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
                let Some(id) = ids.body(&def.name) else {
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

    /// Linear and angular velocity of a body entity's frame in the world (Bevy frame).
    pub fn body_velocity(&self, body: Entity) -> Option<(Vec3, Vec3)> {
        let data = self.data.as_ref()?;
        let &(_, id) = self.bodies.iter().find(|(e, _)| *e == body)?;
        let res = data.object_velocity(MjtObjBase::mjOBJ_BODY, id, false);
        Some((
            vec_from_mj(&[res[3], res[4], res[5]]),
            vec_from_mj(&[res[0], res[1], res[2]]),
        ))
    }

    /// Adds to the velocity (m/s, Bevy frame) of a body that moves freely and isn't asleep, with
    /// everything attached to it.
    pub fn shove(&mut self, body: Entity, by_mps: Vec3) {
        let Some(&(_, id)) = self.bodies.iter().find(|(e, _)| *e == body) else {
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

fn in_spawn_order<T: Component>(world: &mut World) -> Vec<Entity> {
    let mut entities: Vec<(SpawnOrder, Entity)> = world
        .query_filtered::<(&SpawnOrder, Entity), With<T>>()
        .iter(world)
        .map(|(order, entity)| (*order, entity))
        .collect();
    entities.sort_unstable();
    entities.into_iter().map(|(_, entity)| entity).collect()
}

type Placed<T> = Vec<(Entity, T, Transform)>;

/// What MuJoCo compiles.
fn describe(
    world: &World,
    tree_entities: &[Entity],
    static_entities: &[Entity],
) -> (MjSpec, Vec<(Entity, BodyDef)>, Placed<GeomDef>) {
    let spread = world.get_resource::<Spread>().copied().unwrap_or_default();
    let trees: Vec<(Entity, BodyDef)> = tree_entities
        .iter()
        .filter_map(|&e| {
            let mut def = world.get::<BodyTree>(e)?.0.clone();
            if world.get::<Circuit>(e).is_some() {
                vary_body(&mut def, spread.amount, spread.seed);
            }
            Some((e, def))
        })
        .collect();
    let statics: Placed<GeomDef> = static_entities
        .iter()
        .filter_map(|&e| {
            let mut geom = world.get::<StaticGeom>(e)?.0.clone();
            if world.get::<Carpet>(e).is_some() && geom.rolling_m == 0.0 {
                geom.rolling_m = CARPET_ROLLING_M;
            }
            let pose = world.get::<Transform>(e).copied().unwrap_or_default();
            Some((e, geom, pose))
        })
        .collect();

    let physics_hz = world.resource::<Physics>().physics_hz;
    let steps = physics_hz / TIMESTEP_HZ;
    assert!(
        steps >= 1.0 && (steps - steps.round()).abs() < 1e-6,
        "Physics::physics_hz must be a multiple of {TIMESTEP_HZ}, such as 480 or 960, not {physics_hz}"
    );
    let mut spec = MjSpec::new();
    {
        let opt = spec.option_mut();
        opt.timestep = 1.0 / physics_hz;
        opt.integrator = MjtIntegrator::mjINT_IMPLICITFAST as i32;
        opt.cone = MjtCone::mjCONE_ELLIPTIC as i32;
        // Robots never sleep (see `keep_awake`), and alone they are a few percent faster without it.
        if trees
            .iter()
            .any(|(e, _)| world.get::<Circuit>(*e).is_none())
        {
            opt.enableflags |= MjtEnableBit::mjENBL_SLEEP as i32;
            // MuJoCo's 1 mm/s put a ball let go on a 1.5 % slope to sleep before it reached that speed.
            opt.sleep_tolerance = 1e-4;
        }
        // Friction stiffer than the push of a contact, so that a held thing doesn't creep.
        if trees.iter().any(|(_, def)| grips(def)) {
            opt.impratio = 10.0;
        }
        let pad = |g: &GeomDef| g.pad.is_some();
        if trees.iter().any(|(_, def)| has(def, &pad)) || statics.iter().any(|(_, g, _)| pad(g)) {
            opt.impratio = 10.0;
            // Soft friction lets a held thing creep at a tenth of a millimetre per second; this
            // projection after each step removes nearly all of it.
            opt.noslip_iterations = NOSLIP_ITERATIONS;
        }
        // Without it, rolling friction is a damper: a ball on carpet creeps down any slope.
        if statics.iter().any(|(_, g, _)| g.rolling_m > 0.0) {
            opt.noslip_iterations = NOSLIP_ITERATIONS;
        }
    }
    spec.compiler_mut().set_degree(false);
    let mut meshes = HashSet::new();
    for (_, geom, _) in &statics {
        add_mesh(&mut spec, &mut meshes, geom);
        add_hfield(&mut spec, &mut meshes, geom);
    }
    for (_, def) in &trees {
        add_meshes(&mut spec, &mut meshes, def);
    }
    let dusty = world.resource::<Weather>().floor_friction;
    let bounce = world.resource::<Imperfections>().bounce;
    for (entity, geom, pose) in &statics {
        let mut geom = GeomDef {
            pose: *pose * geom.pose,
            ..geom.clone()
        };
        let dusty = dusty.filter(|_| world.get::<Floor>(*entity).is_some());
        geom.material.friction = dusty.unwrap_or(geom.material.friction);
        add_geom(
            spec.world_body_mut(),
            &format!("static/{}/{}", geom.name, entity.to_bits()),
            &geom,
            // Of two surfaces MuJoCo takes the higher friction, unless one has priority.
            i32::from(dusty.is_some()),
            bounce,
        );
    }
    for (entity, def) in &trees {
        let extras = world
            .get::<Circuit>(*entity)
            .map(|c| c.joint_extras())
            .unwrap_or_default();
        add_body(
            spec.world_body_mut(),
            def,
            &prefix(*entity),
            &extras,
            bounce,
        );
        touch_parents(&mut spec, def, &prefix(*entity));
        if def.joint == JointDef::Fixed {
            leave_room(&mut spec, def, def, &prefix(*entity));
        }
        if let Some(circuit) = world.get::<Circuit>(*entity) {
            circuit.add_to_spec(&mut spec, &prefix(*entity));
            keep_awake(&mut spec, def, &prefix(*entity));
        }
    }
    (spec, trees, statics)
}

/// The scene as it was spawned, in MuJoCo's XML format, for other programs. Names of a robot's
/// parts start with the bits of its entity and a slash.
pub fn export_mjcf(world: &mut World) -> Result<String, String> {
    let trees = in_spawn_order::<BodyTree>(world);
    let statics = in_spawn_order::<StaticGeom>(world);
    let (mut spec, ..) = describe(world, &trees, &statics);
    spec.compile().map_err(|e| e.to_string())?;
    let mut size = 1 << 20;
    loop {
        match spec.save_xml_string(size) {
            Err(MjEditError::XmlBufferTooSmall { required_size }) => size = required_size + 1,
            other => return other.map_err(|e| e.to_string()),
        }
    }
}

/// [`Physics::penetrations`] of the [`BodyTree`]s and [`StaticGeom`]s in `world` as they were spawned, with
/// their joints where they start, without simulating anything: (geom, geom, depth). For a generator to check
/// what it made in a `World` of its own, where this costs a few milliseconds.
pub fn start_penetrations(world: &mut World, tolerance_m: f64) -> Vec<(String, String, f64)> {
    world.init_resource::<Physics>();
    world.init_resource::<Weather>();
    world.init_resource::<Imperfections>();
    compile(world);
    let mut physics = world.resource_mut::<Physics>();
    let found = physics.penetrations(tolerance_m).into_iter();
    found.map(|(a, b, depth, _)| (a, b, depth)).collect()
}

fn compile(world: &mut World) {
    let tree_entities = in_spawn_order::<BodyTree>(world);
    let static_entities = in_spawn_order::<StaticGeom>(world);
    let lamp_entities = in_spawn_order::<Lamp>(world);
    let current = [tree_entities.as_slice(), &static_entities, &lamp_entities].concat();
    if current == world.resource::<Physics>().compiled {
        refresh_sky(world);
        return;
    }
    let imperfections = *world.resource::<Imperfections>();
    for mut circuit in world.query::<&mut Circuit>().iter_mut(world) {
        circuit.set_imperfections(imperfections);
    }
    let (mut spec, trees, statics) = describe(world, &tree_entities, &static_entities);
    let model = Arc::new(
        spec.compile()
            .unwrap_or_else(|e| panic!("the scene does not compile in MuJoCo: {e}")),
    );
    let mut data = MjData::new(model.clone());
    for (entity, def) in &trees {
        let ids = ModelIds {
            model: &model,
            prefix: prefix(*entity),
        };
        bend_joints(&ids, def, &mut data);
    }

    // Keep the motion of everything that was already simulated.
    let mut physics = world.resource_mut::<Physics>();
    if let (Some(old_model), Some(old_data)) = (&physics.model, &physics.data) {
        copy_joint_state(old_model, old_data, &model, &mut data);
        unsafe { data.ffi_mut().time = old_data.ffi().time };
    }
    data.forward();
    physics.model = Some(model.clone());
    physics.data = Some(data);
    physics.compiled = current;
    physics.sails = None;
    physics.blown = false;
    physics.dry_friction = model.dof_frictionloss().to_vec();

    let mut bodies = Vec::new();
    for (entity, def) in &trees {
        let p = prefix(*entity);
        let mut map = world
            .get::<TreeBodies>(*entity)
            .cloned()
            .unwrap_or_default();
        register_bodies(world, &model, *entity, def, &p, true, &mut map, &mut bodies);
        world.entity_mut(*entity).insert(map);
        let ids = ModelIds {
            model: &model,
            prefix: p,
        };
        if let Some(mut circuit) = world.get_mut::<Circuit>(*entity) {
            let own: HashSet<usize> = all_names(def).iter().filter_map(|n| ids.body(n)).collect();
            circuit.link(&ids, own, def);
        }
    }
    for (entity, geom, _) in &statics {
        if world.get::<ShapeVisual>(*entity).is_none() {
            world.entity_mut(*entity).insert(ShapeVisual::of(geom));
        }
    }
    // Static geoms are compiled first, in order; the rest belong to trees.
    let mut geom_owner: Vec<Entity> = statics
        .iter()
        .flat_map(|(e, geom, _)| std::iter::repeat_n(*e, pieces(geom)))
        .collect();
    for (entity, def) in &trees {
        let horns = world.get::<Circuit>(*entity).map_or(0, |c| {
            let extras = c.joint_extras();
            let names = all_names(def);
            names
                .iter()
                .filter(|n| {
                    let horned = |e: &JointExtra| e.clutch_nm.or(e.play_rad).is_some();
                    extras.get(*n).is_some_and(horned)
                })
                .count()
        });
        geom_owner.extend(std::iter::repeat_n(*entity, geom_count(def) + horns));
    }
    assert_eq!(geom_owner.len(), model.ffi().ngeom as usize);
    let film = film_scene(world, &trees, &statics, &lamp_entities);
    let mut physics = world.resource_mut::<Physics>();
    physics.film.load(film);
    physics.bodies = bodies;
    physics.geom_owner = geom_owner;
    sync_transforms(world);
}

/// What cameras see. `None` in worlds without one, which then cost nothing extra.
fn film_scene(
    world: &mut World,
    trees: &[(Entity, BodyDef)],
    statics: &[(Entity, GeomDef, Transform)],
    lamps: &[Entity],
) -> Option<Scene> {
    let bodies: Vec<(Entity, String)> = trees
        .iter()
        .flat_map(|(tree, def)| all_names(def).into_iter().map(|name| (*tree, name)))
        .collect();
    let mut any = false;
    for (tree, mut circuit) in world.query::<(Entity, &mut Circuit)>().iter_mut(world) {
        if circuit.has_cameras() {
            any = true;
        }
        circuit.link_optics(|name| {
            bodies
                .iter()
                .position(|(owner, body)| *owner == tree && body == name)
        });
    }
    if !any {
        return None;
    }
    let fixed = statics
        .iter()
        .map(|(_, geom, pose)| Prim::new(geom, *pose * geom.pose))
        .collect();
    let lamps = lamps
        .iter()
        .filter_map(|&e| {
            let pose = world.get::<Transform>(e).copied().unwrap_or_default();
            Some((*world.get::<Lamp>(e)?, pose))
        })
        .collect();
    Some(Scene::new(
        fixed,
        trees,
        lamps,
        world.resource::<Sky>().clone(),
    ))
}

fn refresh_sky(world: &mut World) {
    if !world.is_resource_changed::<Sky>() {
        return;
    }
    let sky = world.resource::<Sky>().clone();
    let film = &mut world.resource_mut::<Physics>().film;
    if let Some(scene) = &film.scene
        && scene.sky != sky
    {
        let changed = scene.with_sky(sky);
        film.scene = Some(Arc::new(changed));
    }
}

/// MuJoCo geoms that a geom becomes.
fn pieces(geom: &GeomDef) -> usize {
    match &geom.shape {
        Shape::Mesh(mesh) => mesh.hulls.len(),
        Shape::Heightfield(field) => tiles(field).len(),
        _ => 1,
    }
}

fn geom_count(def: &BodyDef) -> usize {
    def.geoms.iter().map(pieces).sum::<usize>() + def.children.iter().map(geom_count).sum::<usize>()
}

fn all_names(def: &BodyDef) -> Vec<String> {
    let mut names = vec![def.name.clone()];
    for c in &def.children {
        names.extend(all_names(c));
    }
    names
}

#[allow(clippy::too_many_arguments)]
fn register_bodies(
    world: &mut World,
    model: &MjModel,
    tree: Entity,
    def: &BodyDef,
    prefix: &str,
    is_root: bool,
    map: &mut TreeBodies,
    bodies: &mut Vec<(Entity, usize)>,
) {
    let id = model
        .name_to_id(MjtObjBase::mjOBJ_BODY, &format!("{prefix}{}", def.name))
        .expect("compiled body");
    let entity = match map.0.get(&def.name) {
        Some(&e) => e,
        None => {
            let e = if is_root {
                tree
            } else {
                world.spawn(Name::new(def.name.clone())).id()
            };
            world.entity_mut(e).insert(SimBody {
                tree,
                name: def.name.clone(),
            });
            for geom in def.geoms.iter().filter(|g| !g.hidden) {
                world.spawn((
                    Name::new(geom.name.clone()),
                    ChildOf(e),
                    geom.pose,
                    ShapeVisual::of(geom),
                ));
            }
            map.0.insert(def.name.clone(), e);
            e
        }
    };
    bodies.push((entity, id));
    for child in &def.children {
        register_bodies(world, model, tree, child, prefix, false, map, bodies);
    }
}

/// Extra armature, dry friction and damping per hinge body name, from motors coupled to it.
/// What a motor adds to the joint that it turns.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct JointExtra {
    pub armature: f32,
    pub friction: f32,
    pub damping: f32,
    /// A clutch between the motor and the joint, slipping at this torque: the motor then turns a horn of its own.
    pub clutch_nm: Option<f32>,
    /// Play of the gears: the motor turns a horn of its own, which the joint follows within this.
    pub play_rad: Option<f32>,
}

pub(crate) type JointExtras = BTreeMap<String, JointExtra>;

/// The body and joint of a clutch's gear side, beside the body that it turns.
pub(crate) fn horn(body: &str) -> String {
    format!("{body} horn")
}

pub(crate) fn clutch_name(body: &str) -> String {
    format!("{body} clutch")
}

pub(crate) fn play_name(body: &str) -> String {
    format!("{body} play")
}

fn add_body(parent: &mut MjsBody, def: &BodyDef, prefix: &str, extras: &JointExtras, bounce: bool) {
    let name = format!("{prefix}{}", def.name);
    let body = parent
        .add_body()
        .with_name(&name)
        .with_pos(vec_to_mj(def.pose.translation))
        .with_quat(quat_to_mj(def.pose.rotation));
    if let Some(inertial) = &def.inertial {
        body.with_mass(f64::from(inertial.mass_kg))
            .with_ipos(vec_to_mj(inertial.center))
            .with_fullinertia(inertia_to_mj(inertial.inertia_kg_m2))
            .with_explicitinertial(true);
    }
    let mut horn_of = None;
    match &def.joint {
        JointDef::Fixed => {}
        JointDef::Free => {
            body.add_joint()
                .with_name(&name)
                .with_type(MjtJoint::mjJNT_FREE);
        }
        JointDef::Hinge {
            axis,
            armature,
            damping,
            frictionloss,
            limits_rad,
            start_rad: _,
        } => {
            let extra = extras.get(&def.name).copied().unwrap_or_default();
            // With a clutch or play, the motor's share goes to a horn of its own on the same axis.
            let (on_joint, on_horn) = match extra.clutch_nm.or(extra.play_rad) {
                Some(_) => (JointExtra::default(), Some(extra)),
                None => (extra, None),
            };
            let joint = body
                .add_joint()
                .with_name(&name)
                .with_type(MjtJoint::mjJNT_HINGE)
                .with_axis(vec_to_mj(*axis))
                .with_armature((armature + on_joint.armature) as f64)
                .with_damping([(damping + on_joint.damping) as f64, 0.0, 0.0])
                .with_frictionloss((frictionloss + on_joint.friction) as f64)
                // MuJoCo's dry friction is a soft constraint that creeps under load. As stiff as it
                // gets, it creeps about 9000 times slower than with the defaults.
                .with_solref_friction([2.0 / PHYSICS_HZ, 1.0])
                .with_solimp_friction([0.9999, 0.9999, 0.001, 0.5, 2.0]);
            if let Some((low, high)) = *limits_rad {
                joint
                    .with_limited(MjtLimited::mjLIMITED_TRUE)
                    .with_range([low as f64, high as f64]);
            }
            horn_of = on_horn.map(|extra| (extra, *axis));
        }
        JointDef::Ball { damping } => {
            body.add_joint()
                .with_name(&name)
                .with_type(MjtJoint::mjJNT_BALL)
                .with_damping([*damping as f64, 0.0, 0.0]);
        }
        JointDef::Slide {
            axis,
            damping,
            frictionloss,
            spring_n_per_m,
            limits_m,
            start_m: _,
        } => {
            let joint = body
                .add_joint()
                .with_name(&name)
                .with_type(MjtJoint::mjJNT_SLIDE)
                .with_axis(vec_to_mj(*axis))
                .with_damping([*damping as f64, 0.0, 0.0])
                .with_stiffness([*spring_n_per_m as f64, 0.0, 0.0])
                .with_frictionloss(*frictionloss as f64)
                .with_solref_friction([2.0 / PHYSICS_HZ, 1.0])
                .with_solimp_friction([0.9999, 0.9999, 0.001, 0.5, 2.0]);
            if let Some((low, high)) = *limits_m {
                joint
                    .with_limited(MjtLimited::mjLIMITED_TRUE)
                    .with_range([low as f64, high as f64]);
            }
        }
    }
    for geom in &def.geoms {
        add_geom(body, &format!("{name}/{}", geom.name), geom, 0, bounce);
    }
    for child in &def.children {
        add_body(body, child, prefix, extras, bounce);
    }
    if let Some((extra, axis)) = horn_of {
        let horn = format!("{prefix}{}", horn(&def.name));
        let horn_body = parent
            .add_body()
            .with_name(&horn)
            .with_pos(vec_to_mj(def.pose.translation))
            .with_quat(quat_to_mj(def.pose.rotation));
        // The horn's own mass is in the body it turns; MuJoCo wants some. A shape that touches nothing carries it,
        // because MuJoCo leaves an explicit inertial out of the XML of a body without shapes.
        horn_body
            .add_geom()
            .with_name(&format!("{horn}/mass"))
            .with_type(MjtGeomBase::mjGEOM_SPHERE)
            .with_size([0.005, 0.0, 0.0])
            .with_mass(1e-4)
            .with_contype(0)
            .with_conaffinity(0)
            .with_group(3);
        horn_body
            .add_joint()
            .with_name(&horn)
            .with_type(MjtJoint::mjJNT_HINGE)
            .with_axis(vec_to_mj(axis))
            .with_armature(extra.armature as f64)
            .with_damping([extra.damping as f64, 0.0, 0.0])
            .with_frictionloss(extra.friction as f64)
            .with_solref_friction([2.0 / PHYSICS_HZ, 1.0])
            .with_solimp_friction([0.9999, 0.9999, 0.001, 0.5, 2.0]);
    }
}

fn grips(def: &BodyDef) -> bool {
    has(def, &|g: &GeomDef| g.grips)
}

fn has(def: &BodyDef, test: &impl Fn(&GeomDef) -> bool) -> bool {
    def.geoms.iter().any(test) || def.children.iter().any(|c| has(c, test))
}

/// Pairs of shapes with `touches_parent` on a body and on its parent, which MuJoCo would leave out.
fn touch_parents(spec: &mut MjSpec, def: &BodyDef, prefix: &str) {
    let marked = |body: &BodyDef| {
        let geoms = body.geoms.iter().filter(|g| g.touches_parent && g.collides);
        geoms
            .filter(|g| !matches!(g.shape, Shape::Mesh(_)))
            .cloned()
            .collect::<Vec<_>>()
    };
    let parents = marked(def);
    for child in &def.children {
        for own in marked(child) {
            for other in &parents {
                let friction = own.material.friction.max(other.material.friction) as f64;
                spec.add_pair()
                    .with_geomname1(&format!("{prefix}{}/{}", child.name, own.name))
                    .with_geomname2(&format!("{prefix}{}/{}", def.name, other.name))
                    .with_condim(3)
                    .with_friction([friction, friction, 0.005, 0.0001, 0.0001])
                    // MuJoCo's default softness scales with the light child's mass: a jaw that a fallen robot lies
                    // on went 2 cm into its stop. Nearly hard, as the engine's dry friction, it gives about 0.3 mm at 1 kN.
                    .with_solref([2.0 / PHYSICS_HZ, 1.0])
                    .with_solimp([0.9999, 0.9999, 0.001, 0.5, 2.0]);
            }
        }
        touch_parents(spec, child, prefix);
    }
}

/// Bodies next to each other don't collide, except in MuJoCo if the first is welded to the world.
fn leave_room(spec: &mut MjSpec, root: &BodyDef, welded: &BodyDef, prefix: &str) {
    for child in &welded.children {
        if child.joint == JointDef::Fixed {
            leave_room(spec, root, child, prefix);
        } else {
            exclude_welded(spec, root, &child.name, prefix);
        }
    }
}

fn exclude_welded(spec: &mut MjSpec, welded: &BodyDef, moving: &str, prefix: &str) {
    spec.add_exclude()
        .with_bodyname1(&format!("{prefix}{}", welded.name))
        .with_bodyname2(&format!("{prefix}{moving}"));
    for child in &welded.children {
        if child.joint == JointDef::Fixed {
            exclude_welded(spec, child, moving, prefix);
        }
    }
}

/// MuJoCo only does this by itself for trees with motors. Its trees start at the first body that
/// moves.
fn keep_awake(spec: &mut MjSpec, def: &BodyDef, prefix: &str) {
    if def.joint == JointDef::Fixed {
        for child in &def.children {
            keep_awake(spec, child, prefix);
        }
    } else if let Some(body) = spec.body_mut(&format!("{prefix}{}", def.name)) {
        body.set_sleep(MjtSleepPolicy::mjSLEEP_NEVER);
    }
}

fn add_meshes(spec: &mut MjSpec, known: &mut HashSet<u64>, def: &BodyDef) {
    for geom in &def.geoms {
        add_mesh(spec, known, geom);
    }
    for child in &def.children {
        add_meshes(spec, known, child);
    }
}

fn piece_name(mesh: &MeshAsset, piece: usize) -> String {
    format!("mesh/{}/{piece}", mesh.id)
}

fn add_mesh(spec: &mut MjSpec, known: &mut HashSet<u64>, geom: &GeomDef) {
    let Shape::Mesh(mesh) = &geom.shape else {
        return;
    };
    if !known.insert(mesh.id) {
        return;
    }
    for (i, hull) in mesh.hulls.iter().enumerate() {
        let corners: Vec<f32> = hull
            .iter()
            .flat_map(|&v| vec_to_mj(v).map(|x| x as f32))
            .collect();
        spec.add_mesh()
            .with_name(&piece_name(mesh, i))
            .set_uservert(&corners);
    }
}

/// Cells along a side of one MuJoCo hfield. A ray tests every cell in the rectangle that it crosses, so a
/// field in one piece made a rover's range sensors cost as much as the rest of it; more pieces cost more
/// in collisions. 16 was the cheapest of 8, 16 and 32.
const TILE_CELLS: usize = 16;

/// A heightfield in pieces: the first column and row of each and its points along x and z. Neighbours
/// share their edge.
fn tiles(field: &Heightfield) -> Vec<(usize, usize, usize, usize)> {
    let starts = |n: usize| {
        (0..n - 1)
            .step_by(TILE_CELLS)
            .map(move |s| (s, (n - s).min(TILE_CELLS + 1)))
    };
    let rows = starts(field.rows()).collect::<Vec<_>>();
    starts(field.columns())
        .flat_map(|(c, w)| rows.iter().map(move |&(r, h)| (c, r, w, h)))
        .collect()
}

fn hfield_name(field: &Heightfield, tile: usize) -> String {
    format!("hfield/{}/{tile}", field.id)
}

/// Lowest and highest point of a tile, and its middle in the field's frame.
fn tile_place(field: &Heightfield, (c, r, w, h): (usize, usize, usize, usize)) -> (f32, f32, Vec3) {
    let heights = field.heights();
    let points =
        (r..r + h).flat_map(|row| (c..c + w).map(move |column| row * field.columns() + column));
    let (low, high) = points.fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), i| {
        (low.min(heights[i]), high.max(heights[i]))
    });
    let half = field.size() / 2.0;
    let cell = field.cell_m();
    let middle = Vec3::new(
        (c as f32 + (w - 1) as f32 / 2.0) * cell - half.x,
        low,
        (r as f32 + (h - 1) as f32 / 2.0) * cell - half.y,
    );
    (low, high, middle)
}

/// MuJoCo scales heights from 0 to 1 by the third size; its rows run along its y, which is our −z.
fn add_hfield(spec: &mut MjSpec, known: &mut HashSet<u64>, geom: &GeomDef) {
    let Shape::Heightfield(field) = &geom.shape else {
        return;
    };
    if !known.insert(field.id) {
        return;
    }
    let heights = field.heights();
    for (i, tile) in tiles(field).into_iter().enumerate() {
        let (c, r, w, h) = tile;
        let (low, high, _) = tile_place(field, tile);
        let range = high - low;
        let data: Vec<f32> = (r..r + h)
            .rev()
            .flat_map(|row| (c..c + w).map(move |column| row * field.columns() + column))
            .map(|i| {
                if range > 0.0 {
                    (heights[i] - low) / range
                } else {
                    0.0
                }
            })
            .collect();
        let half = Vec2::new((w - 1) as f32, (h - 1) as f32) * field.cell_m() / 2.0;
        let size = [half.x, half.y, range.max(1e-6), Heightfield::BASE_M].map(f64::from);
        let hfield = spec.add_hfield();
        hfield.set_name(&hfield_name(field, i)).expect("a new name");
        hfield.set_nrow(h as i32);
        hfield.set_ncol(w as i32);
        hfield.with_size(size);
        hfield.set_userdata(data);
    }
}

/// Sliding, twisting (m) and rolling (m) friction. A pad's counts alone and twists as its patch does.
fn friction(geom: &GeomDef, priority: i32) -> ([f64; 3], i32) {
    let mu = geom.material.friction as f64;
    match geom.pad {
        Some(pad) => ([mu, 2.0 / 3.0 * mu * pad.patch_radius_m as f64, 0.0001], 2),
        None => ([mu, 0.005, 0.0001], priority),
    }
}

fn add_geom(body: &mut MjsBody, name: &str, geom: &GeomDef, priority: i32, bounce: bool) {
    let (friction, priority) = friction(geom, priority);
    let grips = geom.grips || geom.pad.is_some();
    // Pads keep the contact without bounce.
    let restitution = if grips {
        0.0
    } else {
        geom.material.restitution
    };
    let bounce = bounce.then_some(restitution);
    if let Shape::Mesh(mesh) = &geom.shape {
        // Each piece weighs in proportion to the box around it.
        let sizes: Vec<f32> = mesh
            .hulls
            .iter()
            .map(|hull| {
                let low = hull.iter().copied().reduce(Vec3::min).unwrap_or_default();
                let high = hull.iter().copied().reduce(Vec3::max).unwrap_or_default();
                (high - low).element_product().max(1e-12)
            })
            .collect();
        let total: f32 = sizes.iter().sum();
        for (i, size) in sizes.iter().enumerate() {
            let g = body
                .add_geom()
                .with_name(&format!("{name}/{i}"))
                .with_type(MjtGeomBase::mjGEOM_MESH)
                .with_meshname(&piece_name(mesh, i))
                .with_pos(vec_to_mj(geom.pose.translation))
                .with_quat(quat_to_mj(geom.pose.rotation))
                .with_mass((geom.mass_kg * size / total) as f64)
                .with_friction(friction)
                .with_priority(priority);
            if !geom.collides {
                g.with_contype(0).with_conaffinity(0);
            }
            hard(g, bounce);
            if grips {
                grip(g);
            }
        }
        return;
    }
    if let Shape::Heightfield(field) = &geom.shape {
        for (i, tile) in tiles(field).into_iter().enumerate() {
            let (_, _, middle) = tile_place(field, tile);
            let g = body
                .add_geom()
                .with_name(&format!("{name}/{i}"))
                .with_type(MjtGeomBase::mjGEOM_HFIELD)
                .with_hfieldname(&hfield_name(field, i))
                .with_pos(vec_to_mj(geom.pose.transform_point(middle)))
                .with_quat(quat_to_mj(geom.pose.rotation))
                .with_friction(friction)
                .with_priority(priority);
            hard(g, bounce);
        }
        return;
    }
    let (kind, size) = match geom.shape {
        Shape::Mesh(_) | Shape::Heightfield(_) => unreachable!("handled above"),
        // MuJoCo sizes are half extents in its own (Z-up) local frame.
        Shape::Box(s) => (
            MjtGeomBase::mjGEOM_BOX,
            [s.x as f64 / 2.0, s.z as f64 / 2.0, s.y as f64 / 2.0],
        ),
        Shape::Sphere(r) => (MjtGeomBase::mjGEOM_SPHERE, [r as f64, 0.0, 0.0]),
        Shape::Cylinder { radius, length } => (
            MjtGeomBase::mjGEOM_CYLINDER,
            [radius as f64, length as f64 / 2.0, 0.0],
        ),
    };
    let c = geom.color.to_srgba();
    let g = body
        .add_geom()
        .with_name(name)
        .with_type(kind)
        .with_size(size)
        .with_pos(vec_to_mj(geom.pose.translation))
        .with_quat(quat_to_mj(geom.pose.rotation))
        .with_mass(geom.mass_kg as f64)
        .with_friction(friction)
        .with_priority(priority)
        .with_rgba([c.red, c.green, c.blue, 1.0]);
    if !geom.collides {
        g.with_contype(0).with_conaffinity(0);
    }
    hard(g, bounce);
    if grips {
        grip(g);
    }
    if geom.rolling_m > 0.0 {
        // Its contacts resist twisting and rolling too; MuJoCo takes the larger of two geoms' condim.
        g.with_condim(6)
            .with_friction([friction[0], friction[1], geom.rolling_m as f64]);
    }
}

pub(crate) const HARD_S: f64 = 4.0 / PHYSICS_HZ;

/// MuJoCo's default contact gives with the lighter body's mass: a leg or a door leaf pushed hard went 2–3 cm
/// into furniture, a dropped baseball 3 cm into the floor. Solid things must not pass through each other: a
/// time constant of four steps and nearly full impedance keep it under a millimetre. Two steps, MuJoCo's
/// least, threw a tumbling box up into the air.
///
/// With [`Imperfections::bounce`], stiffness and damping of a material's `restitution` instead, see
/// [`contact`](crate::imperfect::contact).
fn hard(geom: &mut MjsGeom, bounce: Option<f32>) {
    let solref = bounce.map_or([HARD_S, 1.0], |e| {
        let (stiffness, damping) = contact(e);
        [-stiffness, -damping]
    });
    geom.with_solref(solref)
        .with_solimp([0.95, 0.99, 0.001, 0.5, 2.0]);
}

fn grip(geom: &mut MjsGeom) {
    // Its push, sliding friction both ways, and friction against twisting. With MuJoCo's defaults, a held
    // thing creeps out at 0.2 mm/s. The weight makes these values count, whatever it touches. Friction is a
    // damper toward no slip that acts within the time constant of `hard`: two steps stop a slide, as a real
    // pad does (with the default 20 ms a walking hand let a mug slide down 2.5 mm/s).
    geom.with_condim(4)
        .with_solimp([0.998, 0.998, 0.001, 0.5, 2.0])
        .with_solmix(1e3);
}

/// Puts hinges and slides where they start.
fn bend_joints(ids: &ModelIds, def: &BodyDef, data: &mut Data) {
    let start = match def.joint {
        JointDef::Hinge { start_rad, .. } => Some(start_rad),
        JointDef::Slide { start_m, .. } => Some(start_m),
        _ => None,
    };
    if let Some(start) = start {
        for name in [def.name.clone(), horn(&def.name)] {
            if let Some(joint) = ids.joint_of(&name) {
                data.qpos_mut()[ids.model.jnt_qposadr()[joint] as usize] = f64::from(start);
            }
        }
    }
    for child in &def.children {
        bend_joints(ids, child, data);
    }
}

fn copy_joint_state(old_model: &MjModel, old: &Data, model: &MjModel, data: &mut Data) {
    let njnt = model.ffi().njnt as usize;
    for j in 0..njnt {
        let Some(name) = model.id_to_name(MjtObjBase::mjOBJ_JOINT, j) else {
            continue;
        };
        let Some(old_j) = old_model.name_to_id(MjtObjBase::mjOBJ_JOINT, name) else {
            continue;
        };
        let (nq, nv) = match model.jnt_type()[j] {
            MjtJoint::mjJNT_FREE => (7, 6),
            MjtJoint::mjJNT_BALL => (4, 3),
            _ => (1, 1),
        };
        let (q, oq) = (
            model.jnt_qposadr()[j] as usize,
            old_model.jnt_qposadr()[old_j] as usize,
        );
        let (v, ov) = (
            model.jnt_dofadr()[j] as usize,
            old_model.jnt_dofadr()[old_j] as usize,
        );
        data.qpos_mut()[q..q + nq].copy_from_slice(&old.qpos()[oq..oq + nq]);
        data.qvel_mut()[v..v + nv].copy_from_slice(&old.qvel()[ov..ov + nv]);
    }
}

/// Adds the catches' forces to what else is applied (cloth's pushes, if any this step).
fn hold(data: &mut Data, catches: &[(usize, usize, Catch)], added: bool) {
    // Shut and still, the stop holds it: no force, so that the tree may sleep.
    let at: Vec<Option<f32>> = catches
        .iter()
        .map(|(qpos, dof, catch)| {
            let at = data.qpos()[*qpos] as f32;
            let still = data.qvel()[*dof].abs() < 1e-3;
            (!(still && at / catch.within < 0.02)).then_some(at)
        })
        .collect();
    let applied = data.qfrc_applied_mut();
    if !added {
        for (_, dof, _) in catches {
            applied[*dof] = 0.0;
        }
    }
    for ((_, dof, catch), at) in catches.iter().zip(at) {
        if let Some(at) = at {
            applied[*dof] += f64::from(catch.force(at));
        }
    }
}

pub(crate) fn step(world: &mut World) {
    let fixed_dt = world.resource::<Time<Fixed>>().timestep().as_secs_f64();
    let ambient = *world.resource::<AmbientTemperature>();
    let weather = *world.resource::<Weather>();
    let effects = *world.resource::<DamageEffects>();
    let imperfections = *world.resource::<Imperfections>();
    world.resource_scope(|world, mut physics: Mut<Physics>| {
        let physics = &mut *physics;
        physics.forget_touches();
        let Some(dt) = physics.data.as_ref().map(|d| d.model().ffi().opt.timestep) else {
            return;
        };
        let steps = (fixed_dt / dt).round().max(1.0) as usize;
        let mut air = world.resource_mut::<Air>();
        air.advance(&weather, fixed_dt as f32);
        let wind = air.wind_mps;
        let windy = wind != Vec3::ZERO;
        physics.catch_wind(world, windy);
        physics.film.haze_per_m = weather.haze_per_m();
        let mut cloth = world.remove_resource::<ClothWorld>().unwrap_or_default();
        if let (Some(model), Some(data)) = (&physics.model, &physics.data) {
            cloth.adopt(world, model, data, dt as f32);
        }
        let catches = physics.catches(world);
        let mut streams = world.remove_resource::<ImperfectRng>();
        world.resource_scope(|world, mut rng: Mut<SimRng>| {
            let Some(streams) = streams.as_mut() else {
                return;
            };
            let mut circuits = world.query::<(Entity, &mut Circuit, Option<&Radio>)>();
            for (_, mut circuit, _) in circuits.iter_mut(world) {
                circuit.set_air(wind.length(), weather.haze_per_m());
                circuit.set_damage_effects(effects.0);
                circuit.set_imperfections(imperfections);
            }
            for _ in 0..steps {
                let Some(data) = physics.data.as_mut() else {
                    return;
                };
                for (_, mut circuit, radio) in circuits.iter_mut(world) {
                    circuit.before_step(data, radio.copied(), &mut rng.0, streams);
                }
                if windy {
                    for sail in physics.sails.iter().flatten() {
                        sail.push(data, wind);
                    }
                }
                if cloth.active() {
                    cloth.push(data);
                }
                if !catches.is_empty() {
                    hold(data, &catches, cloth.active());
                }
                data.step();
                if cloth.active() {
                    cloth.step(data, wind, dt as f32);
                }
                for (_, mut circuit, _) in circuits.iter_mut(world) {
                    circuit.after_step(data, ambient, dt as f32);
                }
                if physics.film.scene.is_some() {
                    if cloth.active() && physics.film.wants(data.ffi().time) {
                        physics.film.cloth = Some(cloth.picture());
                    }
                    film(
                        &mut physics.film,
                        data,
                        &physics.bodies,
                        circuits.iter_mut(world),
                        &mut rng.0,
                    );
                }
                physics.record_touches();
            }
            for (tree, mut circuit, _) in circuits.iter_mut(world) {
                circuit.settle_heat(ambient, fixed_dt as f32);
                if let Some(friction) = circuit.health.new_friction() {
                    physics.stiffen(friction);
                }
                if let Some(play) = circuit.new_play() {
                    physics.widen_play(tree, &play);
                }
            }
        });
        if let Some(streams) = streams {
            world.insert_resource(streams);
        }
        cloth.sync(world, &physics.bodies);
        world.insert_resource(cloth);
    });
    sync_transforms(world);
}

/// Remembers how everything moves, and lets cameras take their pictures.
fn film<'w>(
    film: &mut Film,
    data: &Data,
    bodies: &[(Entity, usize)],
    circuits: impl Iterator<Item = (Entity, Mut<'w, Circuit>, Option<&'w Radio>)>,
    rng: &mut ChaCha8Rng,
) {
    let now = data.ffi().time;
    if film.wants(now) {
        film.record(
            now,
            bodies.iter().map(|&(_, id)| {
                Pose(
                    vec_from_mj(&data.xpos()[id]),
                    quat_from_mj(&data.xquat()[id]),
                )
            }),
        );
    }
    let mut circuits: Vec<_> = circuits.collect();
    let lamps: Vec<_> = circuits
        .iter()
        .flat_map(|(_, circuit, _)| circuit.lit_lamps())
        .collect();
    for (robot, circuit, _) in &mut circuits {
        circuit.film(now, film, *robot, &lamps, rng);
    }
}

fn sync_transforms(world: &mut World) {
    world.resource_scope(|world, physics: Mut<Physics>| {
        let Some(data) = physics.data.as_ref() else {
            return;
        };
        for &(entity, id) in &physics.bodies {
            if let Some(mut transform) = world.get_mut::<Transform>(entity) {
                transform.translation = vec_from_mj(&data.xpos()[id]);
                transform.rotation = quat_from_mj(&data.xquat()[id]);
            }
        }
    });
}
