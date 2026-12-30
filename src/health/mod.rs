//! Heat and damage of every part and link of a robot. Both are always worked out. They change what the robot
//! does only with [`DamageEffects`].

mod damage;
mod heat;

use std::collections::{BTreeMap, BTreeSet};

use bevy::prelude::*;

use crate::assembly::Netlist;
use crate::catalog::{HeatSpec, Limits, Model, PartSpec, Strength};
use crate::circuit::Clutch;
use crate::scene::{BodyDef, JointDef, Shape};
use crate::sim::{Data, ModelIds, clutch_name, horn};
use damage::{Peaks, Section, bounds, fatigue, shock_mps, shocked, solid, structure};
pub(crate) use heat::ROOM_C;
pub(crate) use heat::to_air;
use heat::{COPPER_PER_K, Lump, MAGNET_PER_K, ageing, softened, surface};

/// Whether heat and damage change what robots do. Off by default.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DamageEffects(pub bool);

/// What did the damage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// Forces at its joint, or torque on its gears.
    Load,
    /// Blows on a link.
    Hit,
    /// Being stopped or thrown.
    Shock,
    /// Turning under load.
    Wear,
    Heat,
}

impl Cause {
    pub const ALL: [Cause; 5] = [
        Cause::Load,
        Cause::Hit,
        Cause::Shock,
        Cause::Wear,
        Cause::Heat,
    ];
}

/// Damage by [`Cause`], each from 0.
pub type Damage = [f64; Cause::ALL.len()];

/// How worn each part and link is, by name. Those that it doesn't mention are new.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Wear(pub BTreeMap<String, Damage>);

/// A part, or a link: one body with what is welded to it left out, and rollers without a motor counted in.
#[derive(Clone, Debug)]
pub struct Item {
    /// A link's starts with `link:`.
    pub name: String,
    /// Of the case, for a motor.
    pub temperature_c: f32,
    /// Of a motor's winding.
    pub winding_c: Option<f32>,
    pub damage: Damage,
    /// The highest of its loads since [`Health::forget_loads`], as a share of what breaks or burns it.
    pub load: f32,
    /// Damage since then. Nothing more once it is broken.
    pub harm: f64,
}

impl Item {
    /// From 0 (new) to 1 (broken).
    pub fn total(&self) -> f32 {
        self.damage.iter().sum::<f64>().min(1.0) as f32
    }

    pub fn broken(&self) -> bool {
        self.damage.iter().sum::<f64>() >= 1.0
    }

    /// Its hottest place.
    pub fn hottest_c(&self) -> f32 {
        self.winding_c.unwrap_or(self.temperature_c)
    }

    fn hurt(&mut self, cause: Cause, damage: f64) {
        let left = 1.0 - self.damage.iter().sum::<f64>();
        self.damage[cause as usize] += damage;
        self.harm += damage.min(left.max(0.0));
    }

    fn feel(&mut self, load: f32) {
        self.load = self.load.max(load);
    }
}

/// Real limbs and gears give, which rigid ones here don't: a load takes about this long to get through. An estimate, from
/// 1 kg on a printed leg and its gears of 10 kN/m; larger robots are stiffer in proportion.
const LOAD_SETTLES_S: f32 = 0.01;
/// A blow is over when its energy hasn't grown for so long.
const HIT_ENDS_S: f32 = 0.005;
/// Speeds that change slower than this don't count as a shock. Longer than contacts in MuJoCo take to stop a fall,
/// and short enough that gravity alone makes no difference.
const SHOCK_S: f32 = 0.03;
/// Volume (m³) that a dry plastic bearing loses per N of load and m of sliding on steel: POM's is about 1e-5 mm³/N/m
/// (Unal 2003). An estimate for other plastics.
const WEAR_M3_PER_NM: f64 = 1e-14;
/// A roller's bearing is worn out when it has lost this much over an area as wide and long as the roller's radius.
const WORN_M: f64 = 1e-3;
/// Copper's share of a motor's mass, an estimate.
const COPPER_SHARE: f32 = 0.15;
/// Share of the rated torque that worn-out gears take.
const WORN_FRICTION: f32 = 0.5;

/// What is known of a part, with estimates for the rest.
struct PartNode {
    /// Where it sits, as an index of `links`.
    link: usize,
    lump: Lump,
    area_m2: f32,
    length_m: f32,
    contact_w_per_k: f32,
    max_c: f32,
    fails_c: f32,
    shuts_off_c: Option<f32>,
    shut_off: bool,
    shock_mps: f32,
    /// Heat from its motor since the last settling.
    heat_j: f32,
    motor: Option<MotorNode>,
}

struct MotorNode {
    winding: Lump,
    to_case_w_per_k: f32,
    heat_j: f32,
}

struct Link {
    body: usize,
    parent: Option<usize>,
    /// Of the link itself and of what it hangs on.
    sections: Vec<Section>,
    /// Joint in the model, for a hinge.
    hinge: Option<usize>,
    force: Vec3,
    moment: Vec3,
    strain: Peaks,
    hit_area_m2: f32,
    strength: Strength,
    heat: HeatSpec,
    hit_j: f32,
    hit_peak_j: f32,
    hit_over_s: f32,
    /// Shapes of another material than the link's, such as a pad, that take the blows that strike them.
    cushions: Vec<Cushion>,
    /// Parts that sit on it.
    carries: Vec<usize>,
    usual_speed: Option<Vec3>,
    shock: Peaks,
    lump: Lump,
    area_m2: f32,
    length_m: f32,
    rollers: Vec<Roller>,
}

/// A shape of a softer and tougher material than its link, such as a pad of TPU on a printed shin. It takes
/// the blows that strike it on its whole face, where the link itself would take them on a dent.
struct Cushion {
    name: String,
    /// Its geoms in the model, once known.
    geoms: Vec<usize>,
    face_m2: f32,
    strength: Strength,
    hit_j: f32,
    hit_peak_j: f32,
    hit_over_s: f32,
}

/// A wheel or ball without a motor.
struct Roller {
    body: usize,
    dofs: std::ops::Range<usize>,
    radius_m: f32,
    pressed_n: f32,
}

/// A motor that drives a hinge, with everything at the joint.
pub(crate) struct GearSpec {
    pub motor: usize,
    /// Parts beside the motor.
    pub with: Vec<usize>,
    pub body: String,
    /// At the joint.
    pub rated_nm: f32,
    pub breaking_nm: f32,
    pub full_speed: f32,
    pub life_h: f32,
    pub resistance_ohm: f32,
    pub phases: f32,
    /// What the winding withstands for long.
    pub continuous_a: Option<f32>,
    pub clutch: Option<Clutch>,
}

/// A clutch between gears and joint, as the model has it.
struct GearClutch {
    slip_nm: f32,
    life_turns: f32,
    tendon: usize,
    /// Of the joint; the gear's own is the horn's.
    joint_dof: usize,
}

struct Gear {
    motor: usize,
    link: usize,
    dof: usize,
    limits: Option<(f32, f32)>,
    qpos: usize,
    rated_nm: f32,
    breaking_nm: f32,
    full_speed: f32,
    life_s: f64,
    teeth: Peaks,
    clutch: Option<GearClutch>,
}

#[derive(Default)]
pub struct Health {
    /// Parts by the index that they have in the netlist, then the links.
    pub items: Vec<Item>,
    parts: Vec<PartNode>,
    links: Vec<Link>,
    gears: Vec<Gear>,
    /// Link of each body of the model.
    owner: Vec<Option<usize>>,
    weight_n: f32,
    root: usize,
    start: Wear,
    effects: bool,
    warm: bool,
    /// Whether MuJoCo works out the forces inside the robot anyway, for an accelerometer.
    forces_known: bool,
    /// What worn gears and broken rollers add to the friction of each degree of freedom.
    friction: BTreeMap<usize, f32>,
}

/// Names of everything that has a temperature and damage, in the order of [`Health::items`].
pub fn health_names(netlist: &Netlist, body: &BodyDef, driven: &BTreeSet<String>) -> Vec<String> {
    let parts = netlist.parts.iter().map(|(name, _)| name.clone());
    let mut links = Vec::new();
    visit(body, None, driven, &mut |def, parent, rolls| {
        if rolls {
            return parent.expect("rollers have a parent");
        }
        links.push(format!("link:{}", def.name));
        links.len() - 1
    });
    parts.chain(links).collect()
}

impl PartNode {
    fn new(spec: &PartSpec, material: &HeatSpec) -> Self {
        let Limits {
            max_c,
            fails_c,
            shuts_off_c,
            shock,
            ..
        } = spec.limits;
        let size = Vec3::from(spec.size_m);
        let battery = matches!(spec.model, Model::Battery { .. });
        let (hot, dead, knock) = match spec.model {
            // Cells go off above this (UN 38.3 tests them with this shock).
            Model::Battery { .. } => (60.0, 130.0, (150.0, 6.0)),
            // Enamelled wire of class E, whose enamel is taken to give way at 200 °C.
            Model::DcMotor { .. } | Model::BrushlessMotor { .. } | Model::Servo { .. } => {
                (120.0, 200.0, (1500.0, 0.5))
            }
            _ if spec.pins.is_empty() => (material.max_c, f32::MAX, (1500.0, 0.5)),
            _ => (85.0, 200.0, (1500.0, 0.5)),
        };
        // A cell is as a liquid inside, about 1000 J/kg/K.
        let specific = if battery {
            1000.0
        } else {
            material.specific_heat_j_per_kg_k
        };
        Self {
            link: 0,
            lump: Lump {
                capacity_j_per_k: spec.mass_kg * specific,
                temperature_c: ROOM_C,
            },
            area_m2: surface(size),
            length_m: size.max_element(),
            contact_w_per_k: 0.0,
            max_c: max_c.unwrap_or(hot),
            fails_c: fails_c.unwrap_or(dead),
            shuts_off_c,
            shut_off: false,
            shock_mps: shock_mps(shock.unwrap_or(knock)),
            heat_j: 0.0,
            motor: None,
        }
    }
}

impl Link {
    fn new(def: &BodyDef, parent: Option<(usize, &BodyDef, f32)>, own_kg: f32) -> Self {
        let mut sections: Vec<Section> = Vec::new();
        if let Some((_, holds, holds_kg)) = parent {
            sections.extend(Section::near(def, Vec3::ZERO, own_kg));
            sections.extend(Section::near(holds, def.pose.translation, holds_kg));
            // Welded bodies are often one piece, of which each has a shape for a detail only.
            if matches!(def.joint, JointDef::Fixed) {
                let weaker = |a: &Section, b: &Section| b.area_m2.total_cmp(&a.area_m2);
                sections.sort_by(weaker);
                sections.truncate(1);
            }
        }
        let boxes = || {
            def.geoms
                .iter()
                .filter(solid)
                .filter_map(|g| Some((g, bounds(g)?.1)))
        };
        let largest = structure(def)
            .filter_map(|g| Some((g, bounds(g)?.1)))
            .max_by(|a, b| {
                let volume = |size: Vec3| size.element_product();
                volume(a.1).total_cmp(&volume(b.1))
            });
        let body = Section::near(
            def,
            largest.map_or(Vec3::ZERO, |l| l.0.pose.translation),
            own_kg,
        );
        let areas = body.iter().chain(&sections).map(|s| s.area_m2);
        let hit_area_m2 = match def.joint {
            JointDef::Fixed => areas.reduce(f32::max),
            _ => body.as_ref().map(|s| s.area_m2),
        };
        let hit_area_m2 = hit_area_m2.unwrap_or(1e-4);
        let size = largest.map_or(Vec3::splat(0.01), |l| l.1);
        let material = largest.map(|l| &l.0.material);
        let heat = material.and_then(|m| m.heat).unwrap_or_default();
        let strength = material.and_then(|m| m.strength).unwrap_or_default();
        let cushions = def
            .geoms
            .iter()
            .filter(|g| g.collides)
            .filter_map(|g| {
                let own = g.material.strength?;
                let softer = own.tensile_mpa < strength.tensile_mpa;
                (softer && own.impact_kj_m2 > strength.impact_kj_m2).then_some(())?;
                let (_, size) = bounds(g)?;
                let mut sides = size.to_array();
                sides.sort_by(f32::total_cmp);
                Some(Cushion {
                    geoms: Vec::new(),
                    name: g.name.clone(),
                    face_m2: sides[1] * sides[2],
                    strength: own,
                    hit_j: 0.0,
                    hit_peak_j: 0.0,
                    hit_over_s: 0.0,
                })
            })
            .collect();
        Self {
            body: 0,
            parent: parent.map(|p| p.0),
            sections,
            hinge: None,
            force: Vec3::ZERO,
            moment: Vec3::ZERO,
            strain: Peaks::default(),
            hit_area_m2,
            strength,
            heat,
            hit_j: 0.0,
            hit_peak_j: 0.0,
            hit_over_s: 0.0,
            cushions,
            carries: Vec::new(),
            usual_speed: None,
            shock: Peaks::default(),
            lump: Lump {
                capacity_j_per_k: own_kg.max(1e-3) * heat.specific_heat_j_per_kg_k,
                temperature_c: ROOM_C,
            },
            area_m2: boxes().map(|b| surface(b.1)).sum::<f32>().max(1e-4),
            length_m: size.max_element(),
            rollers: Vec::new(),
        }
    }
}

/// Of the body alone, without its children and the parts in it.
fn own_mass(def: &BodyDef, parts_kg: f32) -> f32 {
    let geoms = def.geoms.iter().map(|g| g.mass_kg).sum::<f32>();
    let all = def.inertial.map_or(geoms, |i| i.mass_kg);
    (all - parts_kg).max(0.1 * all)
}

fn radius(def: &BodyDef) -> f32 {
    let largest = def.geoms.iter().map(|g| match g.shape {
        Shape::Sphere(r) => r,
        Shape::Cylinder { radius, .. } => radius,
        _ => bounds(g).map_or(0.0, |b| b.1.max_element() / 2.0),
    });
    largest.fold(0.001, f32::max)
}

impl Health {
    pub(crate) fn new(netlist: &Netlist) -> Self {
        let items = netlist.parts.iter().map(|(name, _)| Item {
            name: name.clone(),
            temperature_c: ROOM_C,
            winding_c: None,
            damage: Damage::default(),
            load: 0.0,
            harm: 0.0,
        });
        Self {
            items: items.collect(),
            ..default()
        }
    }

    pub fn item(&self, name: &str) -> Option<&Item> {
        self.items.iter().find(|i| i.name == name)
    }

    /// Starts to look for the highest loads again, and to count harm.
    pub fn forget_loads(&mut self) {
        for item in &mut self.items {
            item.load = 0.0;
            item.harm = 0.0;
        }
    }

    pub fn wear(&self) -> Wear {
        let worn = self.items.iter().filter(|i| i.damage != Damage::default());
        Wear(worn.map(|i| (i.name.clone(), i.damage)).collect())
    }

    /// Makes the robot as worn as this, also before it is simulated for the first time.
    pub fn set_wear(&mut self, wear: Wear) {
        self.start = wear;
        for item in &mut self.items {
            item.damage = self.start.0.get(&item.name).copied().unwrap_or_default();
        }
    }

    pub(crate) fn set_effects(&mut self, effects: bool) {
        self.effects = effects;
    }

    /// Broken, and it matters.
    pub(crate) fn out_of_order(&self, part: usize) -> bool {
        self.effects && self.items[part].broken()
    }

    /// Whether the motor can't turn the body: it is broken, or what holds the body is.
    pub(crate) fn limp(&self, motor: usize) -> bool {
        self.effects
            && (self.items[motor].broken()
                || self
                    .gears
                    .iter()
                    .any(|g| g.motor == motor && self.items[self.parts.len() + g.link].broken()))
    }

    /// A servo that protects itself from heat.
    pub(crate) fn shut_off(&self, part: usize) -> bool {
        self.effects && self.parts.get(part).is_some_and(|p| p.shut_off)
    }

    /// How much more resistance a motor has than at 25 °C, and how much of its torque per ampere.
    pub(crate) fn warm_motor(&self, part: usize) -> (f32, f32) {
        let item = &self.items[part];
        let (true, Some(winding)) = (self.effects, item.winding_c) else {
            return (1.0, 1.0);
        };
        (
            1.0 + COPPER_PER_K * (winding - ROOM_C),
            (1.0 - MAGNET_PER_K * (item.temperature_c - ROOM_C)).max(0.2),
        )
    }

    /// Heat of a motor over a step: `copper_w` for a winding at 25 °C.
    pub(crate) fn run_motor(&mut self, part: usize, copper_w: f32, friction_w: f32, dt: f32) {
        let warm = self.items[part]
            .winding_c
            .map_or(1.0, |c| 1.0 + COPPER_PER_K * (c - ROOM_C));
        let Some(node) = self.parts.get_mut(part) else {
            return;
        };
        match &mut node.motor {
            Some(motor) => motor.heat_j += copper_w * warm * dt,
            None => node.heat_j += copper_w * dt,
        }
        node.heat_j += friction_w * dt;
    }

    /// Gets to know the robot's bodies. Keeps what is worn and warm.
    pub(crate) fn link(
        &mut self,
        ids: &ModelIds,
        netlist: &Netlist,
        root: &BodyDef,
        places: &BTreeMap<usize, String>,
        gears: Vec<GearSpec>,
        forces_known: bool,
    ) {
        let before: BTreeMap<String, Item> = self
            .items
            .drain(..)
            .map(|item| (item.name.clone(), item))
            .collect();
        let driven: BTreeSet<String> = gears.iter().map(|g| g.body.clone()).collect();
        let names = health_names(netlist, root, &driven);

        // Parts sit where they were put, a motor on what holds the joint that it turns, the rest on the trunk.
        let mut holds: BTreeMap<String, String> = BTreeMap::new();
        let mut bodies = vec![root];
        while let Some(def) = bodies.pop() {
            for child in &def.children {
                holds.insert(child.name.clone(), def.name.clone());
                bodies.push(child);
            }
        }
        let mut places = places.clone();
        for gear in &gears {
            if let Some(on) = holds.get(&gear.body) {
                for part in gear.with.iter().chain([&gear.motor]) {
                    places.entry(*part).or_insert_with(|| on.clone());
                }
            }
        }
        let mut carried: BTreeMap<&str, f32> = BTreeMap::new();
        for (part, (_, spec)) in netlist.parts.iter().enumerate() {
            let on = places.get(&part).map_or(root.name.as_str(), String::as_str);
            *carried.entry(on).or_default() += spec.mass_kg;
        }
        let own_kg =
            |def: &BodyDef| own_mass(def, carried.get(def.name.as_str()).copied().unwrap_or(0.0));

        let model = ids.model;
        let mut links: Vec<Link> = Vec::new();
        let mut defs: Vec<&BodyDef> = Vec::new();
        let mut owner = vec![None; model.ffi().nbody as usize];
        visit(root, None, &driven, &mut |def, parent, rolls| {
            let Some(body) = ids.body(&def.name) else {
                return parent.unwrap_or(0);
            };
            if rolls {
                let link = parent.expect("rollers have a parent");
                owner[body] = Some(link);
                if let Some(joint) = ids.joint_of(&def.name) {
                    let first = model.jnt_dofadr()[joint] as usize;
                    let count = if matches!(def.joint, JointDef::Ball { .. }) {
                        3
                    } else {
                        1
                    };
                    links[link].rollers.push(Roller {
                        body,
                        dofs: first..first + count,
                        radius_m: radius(def),
                        pressed_n: 0.0,
                    });
                }
                return link;
            }
            let parent = parent.map(|p| (p, defs[p], own_kg(defs[p])));
            let mut link = Link::new(def, parent, own_kg(def));
            link.body = body;
            for cushion in &mut link.cushions {
                cushion.geoms = ids.geoms(&def.name, &cushion.name);
            }
            if matches!(def.joint, JointDef::Hinge { .. }) {
                link.hinge = ids.joint_of(&def.name);
            }
            owner[body] = Some(links.len());
            links.push(link);
            defs.push(def);
            links.len() - 1
        });

        let place = |part: usize| {
            let on = places.get(&part)?;
            owner[ids.body(on)?]
        };
        self.parts = netlist
            .parts
            .iter()
            .enumerate()
            .map(|(i, (_, spec))| {
                let mut node = PartNode::new(spec, &netlist.heat[i]);
                node.link = place(i).unwrap_or(0);
                let on = &links[node.link];
                let mut sides = spec.size_m;
                if sides.1 > sides.2 {
                    sides = (sides.0, sides.2, sides.1);
                }
                let thin = on.sections.first().map_or(0.003, |s| s.area_m2.sqrt());
                node.contact_w_per_k =
                    sides.0 * sides.2 * on.heat.conductivity_w_per_m_k / (thin / 2.0).max(5e-4);
                node
            })
            .collect();
        self.gears = gears
            .into_iter()
            .filter_map(|gear| {
                let body = ids.body(&gear.body)?;
                let clutch = match gear.clutch {
                    Some(c) => Some(GearClutch {
                        slip_nm: c.slip_nm,
                        life_turns: c.life_turns,
                        tendon: ids.tendon(&clutch_name(&gear.body))?,
                        joint_dof: model.jnt_dofadr()[ids.joint_of(&gear.body)?] as usize,
                    }),
                    None => None,
                };
                let joint = match clutch {
                    Some(_) => ids.joint_of(&horn(&gear.body))?,
                    None => ids.joint_of(&gear.body)?,
                };
                self.wind(&gear, &netlist.parts[gear.motor].1);
                let range = model.jnt_range()[joint];
                let limited = range[0] < range[1];
                Some(Gear {
                    motor: gear.motor,
                    link: owner[body]?,
                    dof: model.jnt_dofadr()[joint] as usize,
                    qpos: model.jnt_qposadr()[joint] as usize,
                    limits: limited.then_some((range[0] as f32, range[1] as f32)),
                    rated_nm: gear.rated_nm,
                    breaking_nm: gear.breaking_nm,
                    full_speed: gear.full_speed,
                    life_s: f64::from(gear.life_h) * 3600.0,
                    teeth: Peaks::default(),
                    clutch,
                })
            })
            .collect();
        for (i, part) in self.parts.iter().enumerate() {
            links[part.link].carries.push(i);
        }
        self.links = links;
        self.owner = owner;
        self.weight_n = root.total_mass() * 9.81;
        self.root = ids.body(&root.name).unwrap_or(0);
        self.forces_known = forces_known;
        self.friction.clear();
        self.items = names
            .into_iter()
            .enumerate()
            .map(|(i, name)| {
                let part = self.parts.get(i);
                let old = before.get(&name);
                let damage = old.map(|o| o.damage);
                let damage = damage.or_else(|| self.start.0.get(&name).copied());
                Item {
                    temperature_c: old.map_or(ROOM_C, |o| o.temperature_c),
                    winding_c: part
                        .and_then(|p| p.motor.as_ref())
                        .map(|_| old.and_then(|o| o.winding_c).unwrap_or(ROOM_C)),
                    damage: damage.unwrap_or_default(),
                    load: old.map_or(0.0, |o| o.load),
                    harm: old.map_or(0.0, |o| o.harm),
                    name,
                }
            })
            .collect();
        for (i, item) in self.items.iter().enumerate() {
            match self.parts.get_mut(i) {
                Some(part) => {
                    part.lump.temperature_c = item.temperature_c;
                    if let (Some(motor), Some(winding)) = (&mut part.motor, item.winding_c) {
                        motor.winding.temperature_c = winding;
                    }
                }
                None => {
                    self.links[i - self.parts.len()].lump.temperature_c = item.temperature_c;
                }
            }
        }
    }

    /// Splits a motor into its winding and the rest. How well heat gets out of the winding follows from the
    /// current that it withstands for long.
    fn wind(&mut self, gear: &GearSpec, spec: &PartSpec) {
        let node = &mut self.parts[gear.motor];
        let case = to_air(node.area_m2, node.length_m, 0.0);
        let to_case = gear.continuous_a.map(|amps| {
            let hotter = node.max_c - ROOM_C;
            let loss =
                gear.phases * amps * amps * gear.resistance_ohm * (1.0 + COPPER_PER_K * hotter);
            let total = hotter / loss.max(1e-6);
            (total - 1.0 / case).max(0.2 * total).recip()
        });
        let copper_kg = COPPER_SHARE * spec.mass_kg;
        node.lump.capacity_j_per_k *= 1.0 - COPPER_SHARE;
        node.motor = Some(MotorNode {
            winding: Lump {
                capacity_j_per_k: copper_kg * 385.0,
                temperature_c: ROOM_C,
            },
            to_case_w_per_k: to_case.unwrap_or(2.0 * case),
            heat_j: 0.0,
        });
    }

    /// Loads of one physics step, from what MuJoCo worked out for it.
    pub(crate) fn feel(&mut self, data: &mut Data, dt: f32) {
        if !self.forces_known {
            data.rne_post_constraint();
        }
        self.feel_contacts(data, dt);
        self.feel_joints(data, dt);
        self.feel_shocks(data, dt);
    }

    fn feel_joints(&mut self, data: &Data, dt: f32) {
        let keep = (-dt / LOAD_SETTLES_S).exp();
        let vec = |v: &[f64]| Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32);
        let middle = vec(&data.subtree_com()[self.root]);
        let first_link = self.parts.len();
        for (i, link) in self.links.iter_mut().enumerate() {
            if link.parent.is_none() {
                continue;
            }
            let wrench = &data.cfrc_int()[link.body];
            let force = vec(&wrench[3..]);
            let at = vec(&data.xpos()[link.body]);
            let moment = vec(&wrench[..3]) + (middle - at).cross(force);
            link.force = force.lerp(link.force, keep);
            link.moment = moment.lerp(link.moment, keep);
            let (force, bending) = (link.force.length(), link.moment.length());
            let item = &mut self.items[first_link + i];
            let worst = link.sections.iter().map(|section| {
                let heat = section.material.heat.unwrap_or_default();
                let left = softened(item.temperature_c, heat.softens_c);
                (section.load(force, bending) / left, section)
            });
            let Some((load, section)) = worst.max_by(|a, b| a.0.total_cmp(&b.0)) else {
                continue;
            };
            item.feel(load);
            let strength = section.material.strength.unwrap_or_default();
            if load >= 1.0 {
                item.hurt(Cause::Load, 1.0);
            } else if let Some(peak) = link.strain.next(load) {
                item.hurt(Cause::Load, fatigue(peak, &strength));
            }
        }
        // Steel gears, whose teeth get their full load with every turn.
        let teeth = Strength {
            endurance: 0.4,
            fatigue_exponent: 8.0,
            ..default()
        };
        // SAFETY: the rows of the last step. There are none when MuJoCo's memory was full.
        let (efc_force, tendon_efc) = unsafe { (data.efc_force(), data.tendon_efcadr()) };
        for gear in &mut self.gears {
            let torque = match &gear.clutch {
                // The gears take what the clutch passes on; what it slips warms the motor and wears the clutch.
                Some(clutch) => {
                    let row = tendon_efc.get(clutch.tendon).copied();
                    let force = row.and_then(|row| efc_force.get(usize::try_from(row).ok()?));
                    let passed = force.map_or(0.0, |force| force.abs() as f32);
                    let slip = (data.qvel()[clutch.joint_dof] - data.qvel()[gear.dof]).abs() as f32;
                    if passed >= 0.9 * clutch.slip_nm {
                        self.parts[gear.motor].heat_j += passed * slip * dt;
                        let turns = f64::from(slip * dt) / std::f64::consts::TAU;
                        self.items[gear.motor]
                            .hurt(Cause::Wear, turns / f64::from(clutch.life_turns));
                    }
                    passed
                }
                None => {
                    let angle = data.qpos()[gear.qpos] as f32;
                    let free = gear.limits.is_none_or(|(l, h)| angle > l && angle < h);
                    let link = &self.links[gear.link];
                    let Some(joint) = link.hinge.filter(|_| free) else {
                        continue;
                    };
                    link.moment.dot(vec(&data.xaxis()[joint])).abs()
                }
            };
            let turned = f64::from(data.qvel()[gear.dof].abs() as f32 / gear.full_speed * dt);
            let item = &mut self.items[gear.motor];
            let load = torque / gear.breaking_nm;
            item.feel(load);
            if load >= 1.0 {
                item.hurt(Cause::Load, 1.0);
            } else if let Some(peak) = gear.teeth.next(load) {
                item.hurt(Cause::Load, fatigue(peak, &teeth));
            }
            let rated = f64::from(torque / gear.rated_nm);
            item.hurt(Cause::Wear, rated.powi(3) * turned / gear.life_s);
        }
    }

    /// The energy that goes into the robot where it touches something. Each of the two gets half.
    fn feel_contacts(&mut self, data: &Data, dt: f32) {
        let model = data.model();
        let bodies = model.geom_bodyid();
        let mut took = vec![0.0; self.links.len()];
        for roller in self.links.iter_mut().flat_map(|l| &mut l.rollers) {
            roller.pressed_n = 0.0;
        }
        // SAFETY: rows of a contact are within the constraints of the same step.
        let speeds = unsafe { data.efc_vel() };
        for (i, contact) in data.contact().iter().enumerate() {
            let touched = contact.geom.map(|g| bodies[g as usize] as usize);
            let links = touched.map(|b| self.owner[b]);
            // Without a row of its own a contact had no part in the step, as when MuJoCo's memory was full.
            let row = usize::try_from(contact.efc_address).ok();
            let Some(speed) = row.and_then(|row| speeds.get(row)) else {
                continue;
            };
            if links == [None, None] {
                continue;
            }
            let force = data.contact_force(i)[0] as f32;
            let closing = -speed as f32;
            for ((link, body), geom) in links.into_iter().zip(touched).zip(contact.geom) {
                let Some(link) = link else { continue };
                let cushions = &mut self.links[link].cushions;
                if let Some(c) = cushions
                    .iter_mut()
                    .find(|c| c.geoms.contains(&(geom as usize)))
                {
                    c.hit_j += 0.5 * force * closing * dt;
                    continue;
                }
                took[link] += 0.5 * force * closing * dt;
                let rollers = &mut self.links[link].rollers;
                if let Some(roller) = rollers.iter_mut().find(|r| r.body == body) {
                    roller.pressed_n += force;
                }
            }
        }
        for (i, (link, took)) in self.links.iter_mut().zip(took).enumerate() {
            let item = &mut self.items[self.parts.len() + i];
            for c in &mut link.cushions {
                if c.hit_j == 0.0 && c.hit_peak_j == 0.0 {
                    continue;
                }
                c.hit_j = c.hit_j.max(0.0);
                if c.hit_j > c.hit_peak_j {
                    c.hit_peak_j = c.hit_j;
                    c.hit_over_s = 0.0;
                    continue;
                }
                c.hit_over_s += dt;
                if c.hit_over_s < HIT_ENDS_S {
                    continue;
                }
                let load = (c.hit_peak_j / (c.strength.impact_kj_m2 * 1000.0 * c.face_m2)).sqrt();
                item.feel(load);
                item.hurt(Cause::Hit, fatigue(load, &c.strength));
                (c.hit_j, c.hit_peak_j, c.hit_over_s) = (0.0, 0.0, 0.0);
            }
            for roller in &link.rollers {
                let spin = data.qvel()[roller.dofs.clone()].iter().map(|v| v * v);
                let rolled = spin.sum::<f64>().sqrt() * f64::from(roller.radius_m * dt);
                let lost = WEAR_M3_PER_NM * f64::from(roller.pressed_n) * rolled;
                let enough = WORN_M * f64::from(roller.radius_m).powi(2);
                // A wheel with many rollers is worn out when they are on average.
                item.hurt(Cause::Wear, lost / enough / link.rollers.len() as f64);
            }
            if took == 0.0 && link.hit_peak_j == 0.0 {
                continue;
            }
            link.hit_j = (link.hit_j + took).max(0.0);
            if link.hit_j > link.hit_peak_j {
                link.hit_peak_j = link.hit_j;
                link.hit_over_s = 0.0;
                continue;
            }
            link.hit_over_s += dt;
            if link.hit_over_s < HIT_ENDS_S {
                continue;
            }
            // Cold or soft, it takes about the same energy, since what is softer gives more.
            let breaking_j = link.strength.impact_kj_m2 * 1000.0 * link.hit_area_m2;
            let load = (link.hit_peak_j / breaking_j).sqrt();
            item.feel(load);
            item.hurt(Cause::Hit, fatigue(load, &link.strength));
            (link.hit_j, link.hit_peak_j, link.hit_over_s) = (0.0, 0.0, 0.0);
        }
    }

    fn feel_shocks(&mut self, data: &Data, dt: f32) {
        use mujoco_rs::prelude::MjtObjBase;
        let keep = (-dt / SHOCK_S).exp();
        for link in self.links.iter_mut().filter(|l| !l.carries.is_empty()) {
            let v = data.object_velocity(MjtObjBase::mjOBJ_BODY, link.body, false);
            let speed = Vec3::new(v[3] as f32, v[4] as f32, v[5] as f32);
            let usual = link.usual_speed.unwrap_or(speed);
            let change = (speed - usual).length();
            link.usual_speed = Some(speed.lerp(usual, keep));
            let over = link.shock.next(change);
            for &i in &link.carries {
                let (part, item) = (&self.parts[i], &mut self.items[i]);
                item.feel(change / part.shock_mps);
                if let Some(peak) = over {
                    item.hurt(Cause::Shock, shocked(peak / part.shock_mps));
                }
            }
        }
    }

    /// Lets heat flow for `dt`. `losses_w` is what each part turns into heat beside its motor, `given_c` the
    /// temperature of parts that work out their own.
    pub(crate) fn settle(
        &mut self,
        losses_w: &[f32],
        given_c: impl Fn(usize) -> Option<f32>,
        ambient_c: f32,
        airflow_mps: f32,
        dt: f32,
    ) {
        if !std::mem::replace(&mut self.warm, true) {
            for part in &mut self.parts {
                part.lump.temperature_c = ambient_c;
                if let Some(motor) = &mut part.motor {
                    motor.winding.temperature_c = ambient_c;
                }
            }
            for link in &mut self.links {
                link.lump.temperature_c = ambient_c;
            }
        }
        let first_link = self.parts.len();
        let mut into_links: Vec<Vec<(f32, f32)>> = vec![Vec::new(); self.links.len()];
        for (i, part) in self.parts.iter_mut().enumerate() {
            let item = &mut self.items[i];
            let link_c = self
                .links
                .get(part.link)
                .map_or(ambient_c, |l| l.lump.temperature_c);
            let case_c = part.lump.temperature_c;
            let air = (to_air(part.area_m2, part.length_m, airflow_mps), ambient_c);
            let mut around = vec![air, (part.contact_w_per_k, link_c)];
            if let Some(motor) = &mut part.motor {
                let heat_w = std::mem::take(&mut motor.heat_j) / dt;
                let to_case = motor.to_case_w_per_k;
                motor.winding.settle(heat_w, &[(to_case, case_c)], dt);
                around.push((to_case, motor.winding.temperature_c));
                item.winding_c = Some(motor.winding.temperature_c);
            }
            let heat_w = std::mem::take(&mut part.heat_j) / dt + losses_w[i].max(0.0);
            part.lump.settle(heat_w, &around, dt);
            if let Some(known) = given_c(i) {
                part.lump.temperature_c = known;
            }
            item.temperature_c = part.lump.temperature_c;
            if let Some(into) = into_links.get_mut(part.link) {
                into.push((part.contact_w_per_k, part.lump.temperature_c));
            }
            let hottest = item.hottest_c();
            item.feel((hottest - ROOM_C) / (part.max_c - ROOM_C));
            item.hurt(Cause::Heat, ageing(hottest, part.max_c, dt));
            if hottest >= part.fails_c {
                item.hurt(Cause::Heat, 1.0);
            }
            if let Some(limit) = part.shuts_off_c {
                // A real one stays off until it is told to go on, for which a few kelvin stand in.
                let until = if part.shut_off { limit - 5.0 } else { limit };
                part.shut_off = item.temperature_c >= until;
            }
        }
        for (i, (link, mut around)) in self.links.iter_mut().zip(into_links).enumerate() {
            around.push((to_air(link.area_m2, link.length_m, airflow_mps), ambient_c));
            link.lump.settle(0.0, &around, dt);
            let item = &mut self.items[first_link + i];
            item.temperature_c = link.lump.temperature_c;
            item.hurt(Cause::Heat, ageing(item.temperature_c, link.heat.max_c, dt));
        }
    }

    /// What damage adds to the dry friction of joints, by degree of freedom, if that has changed. In steps of a
    /// tenth, since a change means a new model.
    pub(crate) fn new_friction(&mut self) -> Option<&BTreeMap<usize, f32>> {
        if !self.effects {
            return None;
        }
        let mut friction = BTreeMap::new();
        for gear in &self.gears {
            let item = &self.items[gear.motor];
            let worn = (item.total() * 10.0).floor() / 10.0;
            if worn > 0.0 && !item.broken() {
                friction.insert(gear.dof, worn * WORN_FRICTION * gear.rated_nm);
            }
        }
        for (link, item) in self.links.iter().zip(&self.items[self.parts.len()..]) {
            if !item.broken() {
                continue;
            }
            // Enough to slide instead of rolling.
            for roller in &link.rollers {
                let stuck = self.weight_n * roller.radius_m;
                friction.extend(roller.dofs.clone().map(|dof| (dof, stuck)));
            }
        }
        if friction == self.friction {
            return None;
        }
        self.friction = friction;
        Some(&self.friction)
    }
}

/// Calls `seen` with each body, what it returned for its parent, and whether the body only rolls along, for
/// which it has to return the link that the roller belongs to.
fn visit<'a>(
    def: &'a BodyDef,
    parent: Option<usize>,
    driven: &BTreeSet<String>,
    seen: &mut impl FnMut(&'a BodyDef, Option<usize>, bool) -> usize,
) {
    let turns = matches!(def.joint, JointDef::Hinge { .. } | JointDef::Ball { .. });
    let rolls = turns && parent.is_some() && !driven.contains(&def.name);
    let index = seen(def, parent, rolls);
    for child in &def.children {
        visit(child, Some(index), driven, seen);
    }
}
