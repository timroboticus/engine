//! Dirt: many small specks (sand, crumbs, dust, hair, fluff), each an entity of its own, not a MuJoCo
//! body. They rest on whatever is below them and cost nothing until a nozzle, a cloth or a plough comes
//! near, which finds them in a grid of cells. They never push back on the bodies of the world, so
//! worlds with dirt simulate their bodies exactly as without. The physics behind the numbers is in
//! `docs/physics/cleaning-audit.md` of the project.

use bevy::math::Affine3A;
use bevy::platform::collections::{HashMap, HashSet};
use bevy::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::arena::Floor;
use crate::scene::{Shape, StaticGeom};
use crate::sim::{Physics, PhysicsStep, SimSeed, TIMESTEP_HZ, step};
use crate::weather::{Air, Weather};

/// Side of a cell of the grid that finds resting specks.
const CELL_M: f32 = 0.1;
/// Where specks are dropped from, and the highest place they can rest.
const TOP_M: f32 = 3.0;
/// Speed of a stroke in the standard tests (IEC 62885-2): a share taken per pass counts for this speed.
const STROKE_MPS: f32 = 0.5;
/// Gap that air still finds under a nozzle that touches the floor (estimate).
const LIP_GAP_M: f32 = 0.002;
/// Highest a nozzle can be above a speck and still have an effect.
const NOZZLE_REACH_M: f32 = 0.05;
/// Share of each kind taken per pass on carpet: dust pick-up of at least 0.75 after five double strokes
/// (EU 666/2013, Annex I, from 2017) is 0.13 per pass.
const CARPET_PASS: f32 = 0.13;
/// Pressure of a cloth at which it takes 63 % of what it can (estimate).
const WIPE_PRESSURE_PA: f32 = 1000.0;
/// Mass of one speck of settling dust from the air, which stands for many real grains.
const DUST_PARCEL_KG: f32 = 1e-6;
/// Mass extinction of coarse mineral dust, m²/kg: turns visibility into mass in the air (estimate, 0.6 m²/g).
const DUST_EXTINCTION_M2_PER_KG: f32 = 600.0;
const GRAVITY: f32 = 9.81;
/// What an edge pushes ahead of it per metre of its width before the rest passes under it: a pile of
/// about 1 x 1 cm (estimate).
const PILE_KG_PER_M: f32 = 0.1;

/// What a kind of dirt is like. Numbers are listed with their sources in [`DirtKind::presets`].
#[derive(Clone, Debug, PartialEq)]
pub struct DirtKind {
    pub name: String,
    pub diameter_m: f32,
    pub mass_kg: f32,
    /// Speed at which it falls through still air.
    pub fall_mps: f32,
    /// Speed of air through the gap under a nozzle from which it is lifted off a hard floor.
    pub lift_air_mps: f32,
    /// Wind that blows it along the floor.
    pub wind_mps: f32,
    /// Share that a nozzle takes in one pass at `STROKE_MPS` on a hard floor, once the air lifts it.
    pub vacuum_pass: f32,
    /// Share that a clean cloth takes in one pass when pressed hard.
    pub wipe_pass: f32,
}

impl DirtKind {
    /// `sand`, `crumb`, `dust`, `hair` and `fluff`. Fall speeds from the drag of spheres (Stokes for
    /// dust); thresholds and shares per pass are estimates scaled to the standards: see
    /// `docs/physics/cleaning-audit.md`.
    pub fn presets() -> Vec<Self> {
        let kind = |name: &str,
                    diameter_m,
                    mass_kg,
                    fall_mps,
                    lift_air_mps,
                    wind_mps,
                    vacuum_pass,
                    wipe_pass| Self {
            name: name.into(),
            diameter_m,
            mass_kg,
            fall_mps,
            lift_air_mps,
            wind_mps,
            vacuum_pass,
            wipe_pass,
        };
        vec![
            // Quartz of 0.3 mm, 2650 kg/m³.
            kind("sand", 3e-4, 3.7e-8, 2.3, 4.0, 6.0, 0.9, 0.7),
            // Bread of 2 mm, 250 kg/m³.
            kind("crumb", 2e-3, 1.0e-6, 3.5, 3.0, 5.0, 0.95, 0.6),
            // A parcel of grains of 10 µm, 2000 kg/m³.
            kind("dust", 1e-5, DUST_PARCEL_KG, 0.006, 8.0, 15.0, 0.75, 0.9),
            // 60 mm of hair, 70 µm thick.
            kind("hair", 7e-5, 3e-7, 0.3, 6.0, 4.0, 0.7, 0.8),
            // A ball of fluff of 20 mm, a dust bunny.
            kind("fluff", 0.02, 5e-6, 0.5, 2.0, 2.0, 0.95, 0.8),
        ]
    }
}

/// One piece of dirt.
#[derive(Component, Clone, Copy, Debug)]
pub struct Speck {
    /// Index into [`Dirt::kinds`].
    pub kind: u16,
    /// Bevy frame.
    pub at: Vec3,
    pub velocity: Vec3,
    /// What it rests on (a body or a static geom), and where in the frame of a body that moves. `None` while
    /// it flies.
    pub on: Option<(Entity, Option<Vec3>)>,
}

/// Marks a [`crate::scene::StaticGeom`] as carpet, from which nozzles take less and cloths little.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Carpet;

/// A vacuum nozzle on a body entity ([`crate::scene::SimBody`]). Its opening is a rectangle at `at` (in
/// the body's frame), facing its local −Y, `width_m` along local X and `depth_m` along local Z.
#[derive(Component, Clone, Debug)]
pub struct Nozzle {
    pub at: Transform,
    pub airflow_m3_s: f32,
    pub width_m: f32,
    pub depth_m: f32,
    pub collected_kg: f32,
}

/// A cloth on its own body entity: a rectangle at `at` facing local −Y. The push on that body from
/// what it touches, over its area, is the pressure.
#[derive(Component, Clone, Debug)]
pub struct Wiper {
    pub at: Transform,
    pub width_m: f32,
    pub length_m: f32,
    /// What it holds before it takes nothing more.
    pub capacity_kg: f32,
    pub held_kg: f32,
    last: Option<Vec3>,
}

impl Wiper {
    pub fn new(at: Transform, width_m: f32, length_m: f32, capacity_kg: f32) -> Self {
        Self {
            at,
            width_m,
            length_m,
            capacity_kg,
            held_kg: 0.0,
            last: None,
        }
    }
}

/// Something that pushes specks ahead of it, such as a foot or a wheel: a rectangle at `at` (local −Y
/// down) of `half_size` along local X and Z, on a body entity.
#[derive(Component, Clone, Debug)]
pub struct Plough {
    pub at: Transform,
    pub half_size: Vec2,
    last: Option<Vec3>,
}

impl Plough {
    pub fn new(at: Transform, half_size: Vec2) -> Self {
        Self {
            at,
            half_size,
            last: None,
        }
    }
}

/// Every speck of a world, and the kinds there are.
#[derive(Resource)]
pub struct Dirt {
    pub kinds: Vec<DirtKind>,
    /// Where scattered specks fall from: below the ceiling of a room.
    pub drop_from_m: f32,
    grid: HashMap<IVec2, Vec<Entity>>,
    riding: Vec<Entity>,
    flying: Vec<Entity>,
    pending: Vec<(u16, u32, Vec2, Vec2)>,
    count: usize,
    rng: ChaCha8Rng,
    dust_due: f32,
}

impl Dirt {
    pub fn new(seed: u64) -> Self {
        Self {
            kinds: DirtKind::presets(),
            drop_from_m: TOP_M,
            grid: HashMap::new(),
            riding: Vec::new(),
            flying: Vec::new(),
            pending: Vec::new(),
            count: 0,
            // Salted, so that dirt doesn't repeat the random numbers of anything else.
            rng: ChaCha8Rng::seed_from_u64(seed ^ 0xD1A7),
            dust_due: 0.0,
        }
    }

    pub fn kind(&self, name: &str) -> Option<u16> {
        self.kinds
            .iter()
            .position(|k| k.name == name)
            .map(|i| i as u16)
    }

    /// Drops `count` specks of a kind at random places between two corners (x, z), onto whatever is
    /// below, at the next update.
    pub fn scatter(&mut self, kind: u16, count: u32, low: Vec2, high: Vec2) {
        self.pending.push((kind, count, low, high));
    }

    pub fn count(&self) -> usize {
        self.count
    }

    /// Specks resting between two corners (x, z), on things that don't move.
    pub fn count_in(&self, low: Vec2, high: Vec2) -> usize {
        cells(low, high)
            .filter_map(|c| self.grid.get(&c))
            .map(Vec::len)
            .sum()
    }

    fn rest(&mut self, entity: Entity, speck: &Speck) {
        match speck.on {
            Some((_, Some(_))) => self.riding.push(entity),
            Some((_, None)) => self.grid.entry(cell(speck.at)).or_default().push(entity),
            None => self.flying.push(entity),
        }
    }

    /// Takes what left a patch out of its cells, all at once: piles in front of a cloth hold thousands.
    fn detach(&mut self, patch: &Patch, gone: &HashSet<Entity>) {
        if gone.is_empty() {
            return;
        }
        let (low, high) = patch.bounds();
        for c in cells(low, high) {
            if let Some(list) = self.grid.get_mut(&c) {
                list.retain(|e| !gone.contains(e));
            }
        }
        self.riding.retain(|e| !gone.contains(e));
    }

    fn unrest(&mut self, entity: Entity, speck: &Speck) {
        let list = match speck.on {
            Some((_, Some(_))) => &mut self.riding,
            Some((_, None)) => self.grid.entry(cell(speck.at)).or_default(),
            None => &mut self.flying,
        };
        if let Some(i) = list.iter().position(|&e| e == entity) {
            list.swap_remove(i);
        }
    }
}

/// Dirt in a world. Add it after [`crate::sim::SimPlugin`]. Without it, or without specks, nothing changes.
pub struct DirtPlugin;

impl Plugin for DirtPlugin {
    fn build(&self, app: &mut App) {
        let seed = app.world().get_resource::<SimSeed>().map_or(0, |s| s.0);
        app.insert_resource(Dirt::new(seed))
            .add_systems(FixedUpdate, update.after(step).in_set(PhysicsStep));
    }
}

fn cell(at: Vec3) -> IVec2 {
    IVec2::new(
        (at.x / CELL_M).floor() as i32,
        (at.z / CELL_M).floor() as i32,
    )
}

fn cells(low: Vec2, high: Vec2) -> impl Iterator<Item = IVec2> {
    let (a, b) = (cell(low.extend(0.0).xzy()), cell(high.extend(0.0).xzy()));
    (a.y..=b.y).flat_map(move |z| (a.x..=b.x).map(move |x| IVec2::new(x, z)))
}

/// Where a speck that falls from above `xz` comes to rest.
fn land(physics: &mut Physics, xz: Vec2, from_y: f32) -> Option<(Vec3, Entity, Option<Vec3>)> {
    let from = Vec3::new(xz.x, from_y, xz.y);
    let hit = physics.below(from, from_y + 1.0)?;
    let at = from - Vec3::Y * hit.distance_m;
    let local = if hit.moves {
        Some(
            physics
                .pose_of(hit.entity)?
                .compute_affine()
                .inverse()
                .transform_point3(at),
        )
    } else {
        None
    };
    Some((at, hit.entity, local))
}

/// A rectangle on the floor: its middle, its axes and half sizes along them, and the corners of the box
/// around it.
struct Patch {
    middle: Vec3,
    axes: [Vec3; 2],
    half: Vec2,
}

impl Patch {
    fn new(pose: Transform, half: Vec2) -> Self {
        Self {
            middle: pose.translation,
            axes: [pose.rotation * Vec3::X, pose.rotation * Vec3::Z],
            half,
        }
    }

    fn covers(&self, at: Vec3) -> bool {
        let rel = at - self.middle;
        rel.dot(self.axes[0]).abs() <= self.half.x && rel.dot(self.axes[1]).abs() <= self.half.y
    }

    fn bounds(&self) -> (Vec2, Vec2) {
        let reach = self.axes[0].xz().abs() * self.half.x + self.axes[1].xz().abs() * self.half.y;
        (self.middle.xz() - reach, self.middle.xz() + reach)
    }

    /// How far a speck has to go along `dir` to leave the patch, and a little more.
    fn ahead(&self, at: Vec3, dir: Vec3) -> f32 {
        let along =
            self.axes[0].dot(dir).abs() * self.half.x + self.axes[1].dot(dir).abs() * self.half.y;
        along - (at - self.middle).dot(dir) + 0.002
    }
}

/// Resting specks under a patch, on things that don't move or that do.
fn under(dirt: &Dirt, patch: &Patch) -> Vec<Entity> {
    let (low, high) = patch.bounds();
    let mut found: Vec<Entity> = cells(low, high)
        .filter_map(|c| dirt.grid.get(&c))
        .flatten()
        .copied()
        .collect();
    found.extend(&dirt.riding);
    found
}

#[allow(clippy::too_many_arguments)]
fn update(
    mut commands: Commands,
    mut dirt: ResMut<Dirt>,
    mut physics: ResMut<Physics>,
    air: Res<Air>,
    weather: Res<Weather>,
    mut specks: Query<&mut Speck>,
    mut nozzles: Query<(Entity, &mut Nozzle)>,
    mut wipers: Query<(Entity, &mut Wiper)>,
    mut ploughs: Query<(Entity, &mut Plough)>,
    carpets: Query<(), With<Carpet>>,
    floors: Query<(&StaticGeom, &Transform), With<Floor>>,
) {
    let dt = 1.0 / TIMESTEP_HZ as f32;
    let dirt = &mut *dirt;
    for (kind, count, low, high) in std::mem::take(&mut dirt.pending) {
        for _ in 0..count {
            let xz = Vec2::new(
                dirt.rng.random_range(low.x..=high.x),
                dirt.rng.random_range(low.y..=high.y),
            );
            spawn(&mut commands, dirt, &mut physics, kind, xz);
        }
    }
    let floor = floors.iter().find_map(|(geom, pose)| match geom.0.shape {
        Shape::Box(size) => Some((
            pose.translation.xz() - size.xz() / 2.0,
            pose.translation.xz() + size.xz() / 2.0,
        )),
        _ => None,
    });
    if let Some(floor) = floor {
        deposit(&mut commands, dirt, &mut physics, &weather, floor, dt);
    }
    if dirt.count == 0 {
        return;
    }
    let wind = air.wind_mps;

    for entity in dirt.riding.clone() {
        let Ok(mut speck) = specks.get_mut(entity) else {
            continue;
        };
        if let Some((body, Some(local))) = speck.on
            && let Some(pose) = physics.pose_of(body)
        {
            speck.at = pose.transform_point(local);
        }
    }

    // Wind blows away what it can lift, everywhere at once, so this costs all specks only while it does.
    let speed = wind.length();
    if dirt.kinds.iter().any(|k| k.wind_mps < speed) {
        let lifted: Vec<Entity> = dirt
            .grid
            .values()
            .flatten()
            .chain(&dirt.riding)
            .copied()
            .collect();
        for entity in lifted {
            let Ok(mut speck) = specks.get_mut(entity) else {
                continue;
            };
            if dirt.kinds[speck.kind as usize].wind_mps < speed {
                dirt.unrest(entity, &speck);
                speck.on = None;
                dirt.rest(entity, &speck);
            }
        }
    }

    for (body, mut nozzle) in &mut nozzles {
        let Some(pose) = physics.pose_of(body) else {
            continue;
        };
        let pose = pose * nozzle.at;
        if (pose.rotation * Vec3::NEG_Y).y > -0.7 {
            continue;
        }
        let patch = Patch::new(pose, Vec2::new(nozzle.width_m, nozzle.depth_m) / 2.0);
        let gap_area = 2.0 * (nozzle.width_m + nozzle.depth_m);
        let passes = dt * STROKE_MPS / nozzle.depth_m;
        let mut gone = HashSet::default();
        for entity in under(dirt, &patch) {
            let Ok(speck) = specks.get(entity) else {
                continue;
            };
            let height = patch.middle.y - speck.at.y;
            if !(0.0..=NOZZLE_REACH_M).contains(&height) || !patch.covers(speck.at) {
                continue;
            }
            let kind = &dirt.kinds[speck.kind as usize];
            let air_mps = nozzle.airflow_m3_s / (gap_area * height.max(LIP_GAP_M));
            if air_mps < kind.lift_air_mps {
                continue;
            }
            let carpet = speck.on.is_some_and(|(on, _)| carpets.contains(on));
            let share = if carpet {
                CARPET_PASS
            } else {
                kind.vacuum_pass
            };
            let mass = kind.mass_kg;
            if dirt.rng.random::<f32>() < 1.0 - (1.0 - share).powf(passes) {
                nozzle.collected_kg += mass;
                take(&mut commands, dirt, entity, &mut gone);
            }
        }
        dirt.detach(&patch, &gone);
    }

    for (body, mut wiper) in &mut wipers {
        let Some(pose) = physics.pose_of(body) else {
            continue;
        };
        let pose = pose * wiper.at;
        let last = wiper.last.replace(pose.translation);
        let pressure = physics.push_on(body) / (wiper.width_m * wiper.length_m);
        let Some(last) = last else { continue };
        let moved = (pose.translation - last).with_y(0.0);
        if pressure < 10.0 || moved.length() < 1e-4 {
            continue;
        }
        let patch = Patch::new(pose, Vec2::new(wiper.width_m, wiper.length_m) / 2.0);
        let room = (1.0 - wiper.held_kg / wiper.capacity_kg).max(0.0);
        let pressed = 1.0 - (-pressure / WIPE_PRESSURE_PA).exp();
        let swept = (moved.length() / wiper.length_m).min(1.0);
        let dir = moved.normalize();
        let landing = landing(&mut physics, &patch, dir);
        let mut pushed = Pushed::new(&patch, dir);
        for entity in under(dirt, &patch) {
            let Ok(mut speck) = specks.get_mut(entity) else {
                continue;
            };
            if (speck.at.y - patch.middle.y).abs() > 0.01 || !patch.covers(speck.at) {
                continue;
            }
            let kind = &dirt.kinds[speck.kind as usize];
            let carpet = if speck.on.is_some_and(|(on, _)| carpets.contains(on)) {
                0.1
            } else {
                1.0
            };
            let mass = kind.mass_kg;
            if dirt.rng.random::<f32>() < swept * kind.wipe_pass * pressed * room * carpet {
                wiper.held_kg += mass;
                take(&mut commands, dirt, entity, &mut pushed.gone);
            } else {
                push(entity, &mut speck, mass, &patch, dir, &landing, &mut pushed);
            }
        }
        dirt.detach(&patch, &pushed.gone);
        for (entity, speck) in pushed.back {
            dirt.rest(entity, &speck);
        }
    }

    for (body, mut plough) in &mut ploughs {
        let Some(pose) = physics.pose_of(body) else {
            continue;
        };
        let pose = pose * plough.at;
        let last = plough.last.replace(pose.translation);
        let Some(last) = last else { continue };
        let moved = (pose.translation - last).with_y(0.0);
        if moved.length() < 1e-4 {
            continue;
        }
        let patch = Patch::new(pose, plough.half_size);
        let dir = moved.normalize();
        let landing = landing(&mut physics, &patch, dir);
        let mut pushed = Pushed::new(&patch, dir);
        for entity in under(dirt, &patch) {
            let Ok(mut speck) = specks.get_mut(entity) else {
                continue;
            };
            let height = patch.middle.y - speck.at.y;
            if (-0.005..=0.01).contains(&height) && patch.covers(speck.at) {
                let mass = dirt.kinds[speck.kind as usize].mass_kg;
                push(entity, &mut speck, mass, &patch, dir, &landing, &mut pushed);
            }
        }
        dirt.detach(&patch, &pushed.gone);
        for (entity, speck) in pushed.back {
            dirt.rest(entity, &speck);
        }
    }

    // In flight, a speck relaxes to falling at its own speed through the wind: exactly, since for dust
    // that takes far less than a step.
    for entity in dirt.flying.clone() {
        let Ok(mut speck) = specks.get_mut(entity) else {
            continue;
        };
        let kind = &dirt.kinds[speck.kind as usize];
        let steady = wind - Vec3::Y * kind.fall_mps;
        let fade = (-dt * GRAVITY / kind.fall_mps).exp();
        speck.velocity = steady + (speck.velocity - steady) * fade;
        let from = speck.at;
        let step_m = speck.velocity * dt;
        speck.at += step_m;
        if speck.at.y < -1.0 {
            dirt.unrest(entity, &speck);
            dirt.count -= 1;
            commands.entity(entity).despawn();
            continue;
        }
        let ground = physics.below(from + Vec3::Y * 0.01, 0.02 + (from.y - speck.at.y).max(0.0));
        let Some(ground) = ground else { continue };
        if speck.at.y <= from.y + 0.01 - ground.distance_m && kind.wind_mps >= wind.length() {
            let at = from.with_y(from.y + 0.01 - ground.distance_m);
            let local = ground
                .moves
                .then(|| {
                    physics
                        .pose_of(ground.entity)
                        .map(|p| p.compute_affine().inverse().transform_point3(at))
                })
                .flatten();
            dirt.unrest(entity, &speck);
            speck.at = at;
            speck.velocity = Vec3::ZERO;
            speck.on = Some((ground.entity, local));
            dirt.rest(entity, &speck);
        } else if speck.at.y <= from.y + 0.01 - ground.distance_m {
            speck.at.y = from.y + 0.01 - ground.distance_m;
            speck.velocity.y = 0.0;
        }
    }
}

fn spawn(commands: &mut Commands, dirt: &mut Dirt, physics: &mut Physics, kind: u16, xz: Vec2) {
    let Some((at, on, local)) = land(physics, xz, dirt.drop_from_m) else {
        return;
    };
    let speck = Speck {
        kind,
        at,
        velocity: Vec3::ZERO,
        on: Some((on, local)),
    };
    let entity = commands.spawn(speck).id();
    dirt.rest(entity, &speck);
    dirt.count += 1;
}

/// Dust from the air settles at its fall speed: the mass in the air, from visibility, times that speed.
fn deposit(
    commands: &mut Commands,
    dirt: &mut Dirt,
    physics: &mut Physics,
    weather: &Weather,
    bounds: (Vec2, Vec2),
    dt: f32,
) {
    let (Some(visibility), Some(kind)) = (weather.visibility_m, dirt.kind("dust")) else {
        return;
    };
    let in_air_kg_m3 = 3.912 / visibility / DUST_EXTINCTION_M2_PER_KG;
    let falls = dirt.kinds[kind as usize].fall_mps;
    let area = (bounds.1 - bounds.0).element_product();
    dirt.dust_due += in_air_kg_m3 * falls * area * dt / DUST_PARCEL_KG;
    while dirt.dust_due >= 1.0 {
        dirt.dust_due -= 1.0;
        let xz = Vec2::new(
            dirt.rng.random_range(bounds.0.x..=bounds.1.x),
            dirt.rng.random_range(bounds.0.y..=bounds.1.y),
        );
        spawn(commands, dirt, physics, kind, xz);
    }
}

fn take(commands: &mut Commands, dirt: &mut Dirt, entity: Entity, gone: &mut HashSet<Entity>) {
    gone.insert(entity);
    dirt.count -= 1;
    commands.entity(entity).despawn();
}

/// What is ahead of a patch that moves along `dir`: its height, and what it is, with the way into
/// the frame of a body that moves. One ray for all that the patch pushes.
fn landing(
    physics: &mut Physics,
    patch: &Patch,
    dir: Vec3,
) -> Option<(f32, Entity, Option<Affine3A>)> {
    let ahead = patch.middle + dir * patch.ahead(patch.middle, dir);
    let (at, on, local) = land(physics, ahead.xz(), patch.middle.y + 0.02)?;
    let frame = local
        .and_then(|_| physics.pose_of(on))
        .map(|p| p.compute_affine().inverse());
    Some((at.y, on, frame))
}

struct Pushed {
    gone: HashSet<Entity>,
    back: Vec<(Entity, Speck)>,
    /// Mass it can still push.
    room_kg: f32,
}

impl Pushed {
    fn new(patch: &Patch, dir: Vec3) -> Self {
        let edge = patch.axes[0].dot(dir).abs() * patch.half.y
            + patch.axes[1].dot(dir).abs() * patch.half.x;
        Self {
            gone: HashSet::default(),
            back: Vec::new(),
            room_kg: 2.0 * edge * PILE_KG_PER_M,
        }
    }
}

fn push(
    entity: Entity,
    speck: &mut Speck,
    mass_kg: f32,
    patch: &Patch,
    dir: Vec3,
    landing: &Option<(f32, Entity, Option<Affine3A>)>,
    pushed: &mut Pushed,
) {
    let Some((y, on, frame)) = *landing else {
        return;
    };
    if pushed.room_kg < mass_kg {
        return;
    }
    pushed.room_kg -= mass_kg;
    pushed.gone.insert(entity);
    let at = (speck.at + dir * patch.ahead(speck.at, dir)).with_y(y);
    speck.at = at;
    speck.on = Some((on, frame.map(|f| f.transform_point3(at))));
    pushed.back.push((entity, *speck));
}
