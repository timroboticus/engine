//! Heat and damage, against physics that can be worked out by hand.

use bevy::prelude::*;
use engine::catalog::Model;
use engine::prelude::*;

const PACK: &str = r#"(id: "pack", name: "pack", manufacturer: "test", datasheet: "-", mass_kg: 0.1,
    size_m: (0.07, 0.02, 0.04), material: "pla", pins: { "+": PowerOut(Battery) },
    model: Battery(series: 1, parallel: 1, cell_capacity_ah: 100.0, cell_internal_resistance_ohm: 0.0,
        cell_cutoff_v: 3.0, max_discharge_a: 50.0, cell_ocv_curve: [(0.0, 6.0), (1.0, 6.0)]))"#;
const MCU: &str = r#"(id: "mcu", name: "mcu", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
    size_m: (0.05, 0.01, 0.03), material: "pla",
    pins: { "VIN": PowerIn,
        "3V3": PowerOut(Regulated(from: "VIN", output_v: 3.3, dropout_v: 1.0, max_current_a: 0.8,
            quiescent_a: 0.0, efficiency: None)),
        "D1": Signal(dir: InOut, level: Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.5), pwm: true),
        "D2": Signal(dir: InOut, level: Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.5), pwm: true),
        "I2C": I2c(address: None, level: Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.5)) },
    power: [(pin: "VIN", min_v: 4.4, max_v: 8.0, current_a: 0.05)],
    model: Microcontroller(loop_rate_hz: 1000.0, pwm_channels: 16))"#;
const TOF: &str = r#"(id: "tof", name: "range sensor", manufacturer: "test", datasheet: "-", mass_kg: 0.001,
    size_m: (0.01, 0.01, 0.01), material: "pla",
    pins: { "VIN": PowerIn, "I2C": I2c(address: Some(0x29), level: Rail("VIN")) },
    power: [(pin: "VIN", min_v: 2.6, max_v: 5.5, current_a: 0.02)],
    model: RangeSensor(interface: ["I2C"], min_range_m: 0.03, max_range_m: 2.0, fov_deg: 25.0,
        rate_hz: 30.0, noise_fraction: 0.0, resolution_m: 0.001, optical: true))"#;
const DRIVER: &str = r#"(id: "driver", name: "H-bridge", manufacturer: "test", datasheet: "-", mass_kg: 0.002,
    size_m: (0.02, 0.005, 0.02), material: "pla",
    pins: { "VM": PowerIn, "IN1": Signal(dir: In, level: Rail("VCC")), "VCC": PowerIn,
        "IN2": Signal(dir: In, level: Rail("VCC")), "PWM": Signal(dir: In, level: Rail("VCC")), "OUT": Motor },
    power: [(pin: "VM", min_v: 2.5, max_v: 13.5, current_a: 0.0), (pin: "VCC", min_v: 2.7, max_v: 5.5, current_a: 0.0)],
    model: MotorDriver(motor_supply: "VM", standby: None, continuous_current_a: 1.2, peak_current_a: 3.2,
        channels: [(in1: "IN1", in2: "IN2", pwm: "PWM", out: "OUT")]))"#;
const MOTOR: &str = r#"(id: "motor", name: "gearmotor", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
    size_m: (0.012, 0.01, 0.03), material: "steel", pins: { "M": Motor },
    model: DcMotor(rated_v: 6.0, free_speed_rpm: 310.0, free_current_a: 0.1, stall_torque_nm: 0.167,
        stall_current_a: 1.6, gear_ratio: 100.0, rotor_inertia_kg_m2: 1e-8))"#;

const MATERIALS: &str = r#"[
    (id: "pla", density_kg_m3: 1240.0, friction: 0.4,
     heat: Some((specific_heat_j_per_kg_k: 1800.0, conductivity_w_per_m_k: 0.13, softens_c: 52.0, max_c: 50.0)),
     strength: Some((tensile_mpa: 36.0, impact_kj_m2: 13.0, endurance: 0.1, fatigue_exponent: 5.5))),
    (id: "steel", density_kg_m3: 7850.0, friction: 0.6,
     heat: Some((specific_heat_j_per_kg_k: 490.0, conductivity_w_per_m_k: 50.0, softens_c: 800.0, max_c: 400.0)),
     strength: Some((tensile_mpa: 400.0, impact_kj_m2: 300.0, endurance: 0.4, fatigue_exponent: 10.0))),
    (id: "tpu", density_kg_m3: 1210.0, friction: 0.6,
     strength: Some((tensile_mpa: 25.0, impact_kj_m2: 100.0, endurance: 0.2, fatigue_exponent: 5.0))),
    (id: "oak", density_kg_m3: 700.0, friction: 0.5),
]"#;

fn catalog() -> PartCatalog {
    let mut catalog = PartCatalog::default();
    for text in [PACK, MCU, TOF, DRIVER, MOTOR] {
        catalog.add_part_ron("part", text).unwrap();
    }
    catalog.add_materials_ron("materials", MATERIALS).unwrap();
    catalog
}

fn material(id: &str) -> MaterialSpec {
    catalog().materials[id].clone()
}

struct Full;

impl Controller for Full {
    fn tick(&mut self, io: &mut McuIo) {
        io.pwm_write("D1", 1.0);
    }
}

struct Rig {
    app: App,
    robot: Entity,
}

impl Rig {
    /// A trunk at `height_m` that can fall if `free`, with a motor that presses an arm of `length_m` and
    /// `arm_kg` against its stop.
    fn new(height_m: f32, free: bool, arm_kg: f32, length_m: f32, made_of: &str) -> Self {
        let joint = if free {
            JointDef::Free
        } else {
            JointDef::Fixed
        };
        let mut trunk = BodyDef::new("trunk", joint).at(Transform::from_xyz(0.0, height_m, 0.0));
        let block = Shape::Box(Vec3::new(0.1, 0.02, 0.1));
        trunk
            .geoms
            .push(GeomDef::solid("block", block, material("steel")));
        Self::with_trunk(trunk, arm_kg, length_m, made_of)
    }

    fn with_trunk(mut trunk: BodyDef, arm_kg: f32, length_m: f32, made_of: &str) -> Self {
        let catalog = catalog();
        let part = |name: &str| PartInstance {
            name: name.into(),
            part: name.into(),
        };
        let wires = [
            ("pack.+", "mcu.VIN"),
            ("pack.+", "driver.VM"),
            ("mcu.3V3", "driver.VCC"),
            ("mcu.3V3", "driver.IN1"),
            ("mcu.D1", "driver.PWM"),
            ("mcu.D2", "driver.IN2"),
            ("driver.OUT", "motor.M"),
            ("mcu.3V3", "tof.VIN"),
            ("mcu.I2C", "tof.I2C"),
        ];
        let assembly = Assembly {
            parts: ["pack", "mcu", "tof", "driver", "motor"].map(part).into(),
            wires: wires.map(|(a, b)| (a.into(), b.into())).into(),
            ..default()
        };
        let (netlist, report) = Netlist::build(&assembly, &catalog);
        let netlist = netlist.unwrap_or_else(|| panic!("{report}"));

        let mut hinge = JointDef::hinge(Vec3::X);
        if let JointDef::Hinge { limits_rad, .. } = &mut hinge {
            *limits_rad = Some((-0.01, 0.01));
        }
        let mut arm = BodyDef::new("arm", hinge).at(Transform::from_xyz(0.08, 0.0, 0.0));
        let bar = Shape::Box(Vec3::new(0.01, 0.01, length_m));
        arm.geoms.push(
            GeomDef::new("bar", bar, arm_kg, material(made_of)).at(Transform::from_xyz(
                0.0,
                0.0,
                -length_m / 2.0,
            )),
        );
        trunk.children.push(arm);

        let mut circuit = Circuit::new(netlist, Full);
        circuit.mount_motor("motor", "arm").unwrap();
        circuit.mount("tof", "trunk", Transform::IDENTITY).unwrap();
        let mut app = headless_app(0);
        app.world_mut().spawn((
            StaticGeom(GeomDef::new(
                "floor",
                Shape::Box(Vec3::new(4.0, 0.1, 4.0)),
                0.0,
                material(if trunk.name == "knee" { "oak" } else { "steel" }),
            )),
            Transform::from_xyz(0.0, -0.05, 0.0),
        ));
        let robot = app.world_mut().spawn((BodyTree(trunk), circuit)).id();
        app.finish();
        app.cleanup();
        Self { app, robot }
    }

    fn with_effects(mut self) -> Self {
        self.app.insert_resource(DamageEffects(true));
        self
    }

    fn run(&mut self, seconds: f32) -> &Circuit {
        for _ in 0..(seconds * TIMESTEP_HZ as f32) as usize {
            self.app.update();
        }
        self.app.world().get::<Circuit>(self.robot).unwrap()
    }

    fn circuit(&mut self) -> Mut<'_, Circuit> {
        self.app.world_mut().get_mut(self.robot).unwrap()
    }
}

fn motor(circuit: &Circuit) -> MotorState {
    *circuit.state.motors.values().next().unwrap()
}

#[test]
fn a_stalled_motor_burns_out() {
    let mut rig = Rig::new(0.5, false, 0.01, 0.05, "steel").with_effects();
    let start = motor(rig.run(0.1));
    // 1.6 A through 3.75 ohm into 1.5 g of copper: 16 K per second at first.
    let heated = rig.run(1.0).health.item("motor").unwrap().hottest_c();
    assert!((heated - 25.0 - 17.0).abs() < 3.0, "{heated}");
    let later = motor(rig.run(4.0));
    assert!(later.torque_nm < 0.9 * start.torque_nm, "{later:?}");
    let circuit = rig.run(120.0);
    assert!(circuit.health.item("motor").unwrap().broken());
    assert_eq!(motor(circuit).torque_nm, 0.0);
}

#[test]
fn without_effects_damage_is_only_counted() {
    let mut rig = Rig::new(0.5, false, 0.01, 0.05, "steel");
    let start = motor(rig.run(0.1));
    let circuit = rig.run(120.0);
    assert!(circuit.health.item("motor").unwrap().broken());
    assert!((motor(circuit).torque_nm / start.torque_nm - 1.0).abs() < 0.01);
}

#[test]
fn a_higher_fall_hurts_more() {
    let [low, high] = [0.05, 1.0].map(|height| {
        let mut rig = Rig::new(height, true, 0.01, 0.05, "steel");
        rig.run(1.0).health.item("mcu").unwrap().clone()
    });
    // From 1 m it lands at 4.2 m/s, where tests for electronics have 4.7.
    assert!((0.6..1.1).contains(&high.load), "{high:?}");
    assert!(low.load < 0.4 * high.load, "{low:?}");
    assert!(high.total() > 0.0 && !high.broken(), "{high:?}");
}

#[test]
fn plastic_breaks_where_steel_holds() {
    // 8 N·m at the joint bend a bar of 1 cm by 1 cm with 49 MPa.
    let broken = |made_of: &str| {
        let mut rig = Rig::new(1.0, false, 4.0, 0.4, made_of);
        let circuit = rig.run(0.5);
        let gone = |name: &str| circuit.health.item(name).unwrap().broken();
        (gone("link:arm"), gone("motor"))
    };
    assert!(broken("pla").0);
    assert!(!broken("steel").0);
}

#[test]
fn plastic_is_weaker_when_warm() {
    let load = |ambient_c: f32| {
        let mut rig = Rig::new(1.0, false, 0.2, 0.2, "pla");
        rig.app.insert_resource(AmbientTemperature(ambient_c));
        rig.run(0.5);
        rig.circuit().health.forget_loads();
        rig.run(0.2).health.item("link:arm").unwrap().load
    };
    assert!(load(55.0) > 5.0 * load(23.0));
}

#[test]
fn what_is_broken_stops_working() {
    let mut rig = Rig::new(0.1, false, 0.01, 0.05, "steel").with_effects();
    let tof = rig.circuit().netlist.part("tof").unwrap().0;
    assert!(rig.run(0.2).state.powered[tof]);
    let wear = Wear([("tof".to_string(), [0.0, 0.0, 1.0, 0.0, 0.0])].into());
    rig.circuit().health.set_wear(wear);
    let circuit = rig.run(0.2);
    assert!(!circuit.state.powered[tof]);
    assert_eq!(circuit.health.wear().0["tof"][2], 1.0);
    assert!(matches!(
        circuit.netlist.parts[tof].1.model,
        Model::RangeSensor { .. }
    ));
}

#[test]
fn worn_gears_turn_harder() {
    let speed = |wear: f64| {
        let mut rig = Rig::new(0.5, false, 0.01, 0.05, "steel").with_effects();
        let mut body = rig.app.world_mut().get_mut::<BodyTree>(rig.robot).unwrap();
        body.0.children[0].joint = JointDef::hinge(Vec3::X);
        body.0.children[0].geoms[0].pose = Transform::IDENTITY;
        let worn = [("motor".to_string(), [0.0, 0.0, 0.0, wear, 0.0])];
        rig.circuit().health.set_wear(Wear(worn.into()));
        motor(rig.run(2.0)).speed_rad_s
    };
    let (new, worn) = (speed(0.0), speed(0.85));
    assert!(worn > 0.5 * new && worn < 0.95 * new, "{new} {worn}");
}

#[test]
fn casters_wear_with_load_and_distance() {
    const RADIUS_M: f32 = 0.01;
    let tilt = Quat::from_rotation_x(0.1);
    let mut rig = Rig::new(0.0, true, 0.01, 0.05, "steel");
    let world = rig.app.world_mut();
    let mut floor = world.query_filtered::<&mut Transform, With<StaticGeom>>();
    let mut floor = floor.single_mut(world).unwrap();
    *floor = Transform::from_rotation(tilt) * *floor;
    let mut body = world.get_mut::<BodyTree>(rig.robot).unwrap();
    body.0.pose = Transform::from_rotation(tilt) * Transform::from_xyz(0.0, 0.033, 0.0);
    let steel = body.0.geoms[0].material.clone();
    for (name, z) in [("front", -0.04), ("back", 0.04)] {
        let mut axle =
            BodyDef::new(name, JointDef::hinge(Vec3::X)).at(Transform::from_xyz(0.0, -0.022, z));
        let shape = Shape::Cylinder {
            radius: RADIUS_M,
            length: 0.08,
        };
        let across = Transform::from_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2));
        axle.geoms
            .push(GeomDef::solid("roller", shape, steel.clone()).at(across));
        body.0.children.push(axle);
    }
    let pressed_n = body.0.total_mass() * 9.81 * 0.1f32.cos();
    let at = |rig: &Rig| {
        rig.app
            .world()
            .get::<Transform>(rig.robot)
            .unwrap()
            .translation
    };
    rig.run(0.1);
    let start = at(&rig);
    let before = rig.circuit().health.item("link:trunk").unwrap().damage[Cause::Wear as usize];
    rig.run(1.0);
    let after = rig.circuit().health.item("link:trunk").unwrap().damage[Cause::Wear as usize];
    let rolled_m = at(&rig).distance(start);
    assert!(rolled_m > 0.2, "{rolled_m}");
    // Each of the two carries half, and the link's wear is their average.
    let lost_mm3 = f64::from(pressed_n / 2.0 * rolled_m) * 1e-5;
    let expected = lost_mm3 / f64::from(RADIUS_M * 1000.0).powi(2);
    let ratio = (after - before) / expected;
    assert!((ratio - 1.0).abs() < 0.1, "{ratio}");
}

#[test]
fn a_padded_knee_takes_its_blows_on_the_pad() {
    // A shin of PLA kneels onto oak at 0.2 m/s, bare or with 5 mm of TPU below it.
    let blow = |pad: bool| {
        let below = if pad { 0.025 } else { 0.02 };
        let fall = 0.2f32.powi(2) / (2.0 * 9.81);
        let mut knee =
            BodyDef::new("knee", JointDef::Free).at(Transform::from_xyz(0.0, below + fall, 0.0));
        let shin = Shape::Box(Vec3::new(0.08, 0.04, 0.15));
        knee.geoms
            .push(GeomDef::solid("shin", shin, material("pla")));
        if pad {
            let sheet = Shape::Box(Vec3::new(0.06, 0.005, 0.06));
            let at = Transform::from_xyz(0.0, -0.0225, 0.0);
            knee.geoms
                .push(GeomDef::solid("pad", sheet, material("tpu")).at(at));
        }
        let mut rig = Rig::with_trunk(knee, 0.01, 0.05, "steel");
        rig.run(0.5).health.item("link:knee").unwrap().clone()
    };
    let (bare, padded) = (blow(false), blow(true));
    let hit = |item: &engine::health::Item| item.damage[Cause::Hit as usize];
    assert!(bare.load > 0.0, "{bare:?}");
    assert!(padded.load < 0.5 * bare.load, "{padded:?} {bare:?}");
    assert!(hit(&padded) < 0.01 * hit(&bare), "{padded:?} {bare:?}");
}
