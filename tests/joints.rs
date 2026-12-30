//! A joint on a drive that a computer commands over CAN.

use std::sync::{Arc, Mutex};

use bevy::prelude::*;
use engine::prelude::*;

const PARTS: [&str; 7] = [
    r#"(id: "pack", name: "6S pack", manufacturer: "test", datasheet: "-", mass_kg: 0.5,
    size_m: (0.1, 0.04, 0.04), material: "abs", pins: { "+": PowerOut(Battery) },
    model: Battery(series: 6, parallel: 1, cell_capacity_ah: 4.0, cell_internal_resistance_ohm: 0.001,
        cell_cutoff_v: 3.0, max_discharge_a: 100.0,
        cell_ocv_curve: [(0.0, 3.0), (0.5, 3.7), (1.0, 4.2)]))"#,
    r#"(id: "pc", name: "computer", manufacturer: "test", datasheet: "-", mass_kg: 0.3,
    size_m: (0.1, 0.04, 0.1), material: "abs",
    pins: { "IN": PowerIn, "USB1": Usb, "USB2": Usb },
    power: [(pin: "IN", min_v: 10.0, max_v: 30.0, current_a: 0.5)],
    model: Computer(interface: [], supply: "IN", full_load_extra_a: 0.5, gflops: 40.0,
        inference_efficiency: 0.25, overhead_s: 0.0005,
        thermal: (resistance_k_per_w: 2.0, heat_capacity_j_per_k: 200.0, throttle_start_c: 90.0,
            throttle_full_c: 100.0, throttled_speed: 0.5, shutdown_c: 110.0)))"#,
    r#"(id: "can", name: "USB-CAN", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
    size_m: (0.05, 0.01, 0.02), material: "abs", pins: { "USB": Usb, "CAN": Can },
    model: CanAdapter(usb: "USB", can: "CAN"))"#,
    r#"(id: "drive", name: "drive", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
    size_m: (0.04, 0.01, 0.03), material: "abs",
    pins: { "VIN": PowerIn, "M": Motor, "CAN": Can,
        "3V3": PowerOut(Regulated(from: "VIN", output_v: 3.3, dropout_v: 1.0, max_current_a: 0.1,
            quiescent_a: 0.0, efficiency: None)),
        "I2C": I2c(address: None, level: Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.0)) },
    power: [(pin: "VIN", min_v: 8.0, max_v: 26.0, current_a: 0.02)],
    model: JointDrive(motor_supply: "VIN", motor: "M", bus: "CAN", encoder: "I2C",
        peak_current_a: 40.0))"#,
    r#"(id: "motor", name: "motor", manufacturer: "test", datasheet: "-", mass_kg: 0.2,
    size_m: (0.07, 0.03, 0.07), material: "steel", pins: { "M": Motor },
    model: BrushlessMotor(torque_constant_nm_per_a: 0.09, kv_rpm_per_v: 150.0,
        phase_resistance_ohm: 0.05, no_load: (20.0, 0.6), rotor_inertia_kg_m2: 5e-5))"#,
    r#"(id: "encoder", name: "encoder", manufacturer: "test", datasheet: "-", mass_kg: 0.002,
    size_m: (0.02, 0.003, 0.02), material: "abs",
    pins: { "VCC": PowerIn,
        "I2C": I2c(address: Some(0x36), level: Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.0)) },
    power: [(pin: "VCC", min_v: 3.0, max_v: 3.6, current_a: 0.006)],
    model: Encoder(interface: ["I2C"], counts_per_motor_rev: 4096.0))"#,
    r#"(id: "imu", name: "USB IMU", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
    size_m: (0.02, 0.01, 0.02), material: "abs", pins: { "USB": Usb },
    model: Imu(interface: ["USB"], rate_hz: 200.0, accel_range_g: 16.0, gyro_range_dps: 2000.0,
        accel_noise_g_per_sqrt_hz: 0.0, gyro_noise_dps_per_sqrt_hz: 0.0, tilt_error_deg: Some(0.0)))"#,
];

const WIRES: [(&str, &str); 8] = [
    ("pack.+", "pc.IN"),
    ("pack.+", "drive.VIN"),
    ("pc.USB1", "can.USB"),
    ("imu.USB", "pc.USB2"),
    ("can.CAN", "drive.CAN"),
    ("drive.M", "motor.M"),
    ("drive.3V3", "encoder.VCC"),
    ("drive.I2C", "encoder.I2C"),
];

fn build(wires: &[(&str, &str)], names: &[&str]) -> (Option<Netlist>, String) {
    let mut catalog = PartCatalog::default();
    for text in PARTS {
        catalog.add_part_ron("part", text).unwrap();
    }
    let part = |name: &&str| PartInstance {
        name: name.to_string(),
        part: name.trim_end_matches('2').into(),
    };
    let assembly = Assembly {
        parts: names.iter().map(part).collect(),
        wires: wires.iter().map(|w| (w.0.into(), w.1.into())).collect(),
        can_ids: [("drive".into(), 1), ("drive2".into(), 1)].into(),
        ..Default::default()
    };
    let (net, report) = Netlist::build(&assembly, &catalog);
    (net, report.to_string())
}

const NAMES: [&str; 7] = ["pack", "pc", "can", "drive", "motor", "encoder", "imu"];

type Seen = Arc<Mutex<Vec<(f32, Option<Vec3>)>>>;

/// Tells the joint to go to `target` and remembers what it saw.
struct Hold {
    target: f32,
    peak: bool,
    seen: Seen,
}

impl Program for Hold {
    fn rate_hz(&self) -> f32 {
        25.0
    }

    fn tick(&mut self, io: &ProgramIo) -> PolicyCommand {
        let up = io.imu("imu").and_then(|i| i.up);
        self.seen.lock().unwrap().push((io.time_s, up));
        let mut command = PolicyCommand::default();
        command[3] = self.target;
        command[4] = f32::from(self.peak);
        command
    }
}

/// An arm of 1 kg at 0.1 m, level at 0 and starting at 0.2 rad, for `seconds`.
fn run(
    target: f32,
    torque_limit_nm: f32,
    peak: bool,
    seconds: usize,
) -> (CircuitState, Netlist, Seen) {
    let (state, net, seen, _) = varied(target, torque_limit_nm, peak, seconds, None);
    (state, net, seen)
}

/// The same, built as one of many, and where the joint is.
fn varied(
    target: f32,
    torque_limit_nm: f32,
    peak: bool,
    seconds: usize,
    vary: Option<(f32, u64)>,
) -> (CircuitState, Netlist, Seen, f32) {
    let (net, report) = build(&WIRES, &NAMES);
    let net = net.unwrap_or_else(|| panic!("{report}"));
    let up = Transform::from_xyz(0.0, 1.0, 0.0);
    let mut base = BodyDef::new("base", JointDef::Fixed).at(up);
    let mut joint = JointDef::hinge(Vec3::X);
    if let JointDef::Hinge { start_rad, .. } = &mut joint {
        *start_rad = 0.2;
    }
    let mut arm = BodyDef::new("arm", joint);
    arm.inertial = Some(Inertial {
        mass_kg: 1.0,
        center: Vec3::new(0.0, 0.0, -0.1),
        inertia_kg_m2: Mat3::from_diagonal(Vec3::splat(1e-3)),
    });
    let steel = MaterialSpec {
        id: "steel".into(),
        density_kg_m3: 7800.0,
        friction: 0.5,
        restitution: 0.0,
        roughness: None,
        source: String::new(),
        ..default()
    };
    // Its weight doesn't count, since the arm's is given.
    arm.geoms
        .push(GeomDef::new("arm", Shape::Sphere(0.02), 9.0, steel));
    base.children.push(arm);

    let seen = Seen::default();
    let mut circuit = Circuit::new(net.clone(), ());
    let control = JointControl {
        gear_ratio: 15.0,
        gear_efficiency: 0.9,
        stiffness_nm_per_rad: 20.0,
        damping_nm_s_per_rad: if target > 100.0 { 0.0 } else { 2.0 },
        torque_limit_nm,
        peak_torque_nm: 8.0,
        peak_channel: Some(4),
        channel: 3,
        by_speed: false,
        clutch: None,
    };
    circuit.mount_joint("drive", "arm", control).unwrap();
    let on_its_side = Transform::from_rotation(Quat::from_rotation_z(0.5));
    circuit.mount("imu", "base", on_its_side).unwrap();
    let program = Hold {
        target,
        peak,
        seen: seen.clone(),
    };
    circuit.set_program("pc", program).unwrap();
    if let Some((amount, seed)) = vary {
        circuit.vary(amount, seed);
    }

    let mut app = headless_app(0);
    let robot = app.world_mut().spawn((BodyTree(base), circuit)).id();
    app.finish();
    app.cleanup();
    for _ in 0..60 * seconds {
        app.update();
    }
    let state = app.world().get::<Circuit>(robot).unwrap().state.clone();
    let (angle, _) = app
        .world()
        .resource::<Physics>()
        .hinge(robot, "arm")
        .unwrap();
    (state, net, seen, angle)
}

#[test]
fn a_drive_built_one_of_many_is_off_by_its_zero() {
    let reading =
        |state: &CircuitState, net: &Netlist| state.joints[&net.part("drive").unwrap().0].angle_rad;
    let (plain, net, _, at) = varied(0.0, 6.0, false, 2, None);
    let (zero, _, _, zero_at) = varied(0.0, 6.0, false, 2, Some((0.0, 3)));
    assert_eq!(
        reading(&plain, &net).to_bits(),
        reading(&zero, &net).to_bits()
    );
    assert_eq!(at.to_bits(), zero_at.to_bits());
    assert_eq!(
        plain.battery_voltage_v[&0].to_bits(),
        zero.battery_voltage_v[&0].to_bits()
    );

    let (one, _, _, one_at) = varied(0.0, 6.0, false, 2, Some((1.0, 3)));
    let parts = engine::spread::draw(&net.parts, 1.0, 3);
    let zero_rad = parts[net.part("drive").unwrap().0].zero_offset_rad;
    assert!(zero_rad != 0.0);
    // It reads its angle less its zero, and holds what it reads about where it held before.
    let off = (one_at - reading(&one, &net)) - zero_rad;
    assert!(off.abs() < 1e-3, "{off}");
    assert!(
        (one_at - at - zero_rad).abs() < 0.02,
        "{one_at} {at} {zero_rad}"
    );
}

#[test]
fn a_drive_holds_a_load_as_stiffly_as_set() {
    let (state, net, seen) = run(0.0, 6.0, false, 3);
    let drive = net.part("drive").unwrap().0;
    let sag = -state.joints[&drive].angle_rad;
    let expected = 1.0 * 9.81 * 0.1 / (20.0 * 0.9);
    assert!((sag - expected).abs() < 0.03 * expected, "{sag} rad");
    assert!(state.battery_current_a[&0] > 0.5, "holding costs current");

    let seen = seen.lock().unwrap();
    assert!(
        (74..=76).contains(&seen.len()),
        "{} ticks in 3 s",
        seen.len()
    );
    let up = seen.last().unwrap().1.expect("the IMU knows up");
    let expected = Quat::from_rotation_z(-0.5) * Vec3::Y;
    assert!(up.abs_diff_eq(expected, 1e-3), "{up}");
}

#[test]
fn a_program_can_ask_for_the_peak_torque() {
    // Holding the arm level takes 0.98 N·m.
    let angle = |peak| {
        let (state, net, _) = run(0.0, 0.5, peak, 2);
        state.joints[&net.part("drive").unwrap().0].angle_rad
    };
    // It swings about the angle at which 0.5 N·m would do.
    assert!(angle(false) < -0.5, "too weak: {}", angle(false));
    assert!(angle(true).abs() < 0.1, "strong enough");
}

#[test]
fn a_motor_runs_out_of_voltage_at_its_top_speed() {
    let (state, net, _) = run(1e6, 100.0, false, 4);
    let speed = state.motors[&net.part("motor").unwrap().0].speed_rad_s;
    let volts = state.battery_voltage_v[&0];
    let expected = volts / 3f32.sqrt() / (0.09 / 1.5) / 15.0;
    assert!(
        (speed / expected - 1.0).abs() < 0.05,
        "{speed} of {expected}"
    );
}

#[test]
fn wrong_bus_wiring_is_reported() {
    let without = |pin: &str| -> Vec<(&str, &str)> {
        let kept = WIRES.iter().filter(|w| w.0 != pin && w.1 != pin);
        kept.copied().collect()
    };
    let (net, report) = build(&without("can.USB"), &NAMES);
    assert!(
        net.is_none() && report.contains("drive isn't connected to a computer"),
        "{report}"
    );
    let (net, report) = build(&without("imu.USB"), &NAMES);
    assert!(
        net.is_none() && report.contains("imu.USB is not connected"),
        "{report}"
    );

    let mut wires = WIRES.to_vec();
    wires.extend([
        ("pack.+", "drive2.VIN"),
        ("can.CAN", "drive2.CAN"),
        ("drive2.M", "motor2.M"),
        ("drive2.3V3", "encoder2.VCC"),
        ("drive2.I2C", "encoder2.I2C"),
    ]);
    let names = [&NAMES[..], &["drive2", "motor2", "encoder2"]].concat();
    let (net, report) = build(&wires, &names);
    assert!(
        net.is_none() && report.contains("both number 1"),
        "{report}"
    );
}

fn plastic() -> MaterialSpec {
    MaterialSpec {
        id: "abs".into(),
        density_kg_m3: 1000.0,
        friction: 0.4,
        restitution: 0.0,
        roughness: None,
        source: String::new(),
        ..default()
    }
}

#[test]
fn a_servo_holds_a_load_until_it_is_too_heavy() {
    let servo = r#"(id: "servo", name: "servo", manufacturer: "test", datasheet: "-", mass_kg: 0.02,
        size_m: (0.02, 0.03, 0.02), material: "abs", pins: { "VIN": PowerIn, "BUS": ServoBus },
        power: [(pin: "VIN", min_v: 10.0, max_v: 30.0, current_a: 0.02)],
        model: Servo(supply: "VIN", bus: "BUS", rated_v: 22.2, free_speed_rpm: 80.0,
            stall_torque_nm: 1.5, stall_current_a: 2.0, free_current_a: 0.1, counts_per_rev: 4096.0,
            inertia_kg_m2: 0.001))"#;
    let adapter = r#"(id: "bus", name: "adapter", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
        size_m: (0.05, 0.02, 0.02), material: "abs", pins: { "USB": Usb, "BUS": ServoBus },
        model: ServoAdapter(usb: "USB", bus: "BUS"))"#;
    let mut catalog = PartCatalog::default();
    for text in PARTS.iter().chain(&[servo, adapter]) {
        catalog.add_part_ron("part", text).unwrap();
    }
    let part = |name: &str| PartInstance {
        name: name.into(),
        part: name.into(),
    };
    let wires = [
        ("pack.+", "pc.IN"),
        ("pack.+", "servo.VIN"),
        ("pc.USB1", "bus.USB"),
        ("bus.BUS", "servo.BUS"),
    ];
    let assembly = Assembly {
        parts: ["pack", "pc", "bus", "servo"].map(part).into(),
        wires: wires.map(|w| (w.0.into(), w.1.into())).into(),
        can_ids: [("servo".into(), 1)].into(),
        ..Default::default()
    };
    let (net, report) = Netlist::build(&assembly, &catalog);
    let net = net.unwrap_or_else(|| panic!("{report}"));
    let servo = net.part("servo").unwrap().0;

    let in_a_heap =
        |boxes: usize, mass_kg: f32, target: f32, by_speed: bool, clutch: Option<Clutch>| {
            let up = Transform::from_xyz(0.0, 1.0, 0.0);
            let mut base = BodyDef::new("base", JointDef::Fixed).at(up);
            let mut arm = BodyDef::new("arm", JointDef::hinge(Vec3::X));
            arm.inertial = Some(Inertial {
                mass_kg,
                center: Vec3::new(0.0, 0.0, -0.1),
                inertia_kg_m2: Mat3::from_diagonal(Vec3::splat(1e-3)),
            });
            base.children.push(arm);
            let mut circuit = Circuit::new(net.clone(), ());
            let control = JointControl {
                gear_ratio: 1.0,
                gear_efficiency: 1.0,
                stiffness_nm_per_rad: 10.0,
                damping_nm_s_per_rad: 0.2,
                torque_limit_nm: 10.0,
                peak_torque_nm: 10.0,
                peak_channel: None,
                channel: 3,
                by_speed,
                clutch,
            };
            circuit.mount_joint("servo", "arm", control).unwrap();
            let program = Hold {
                target,
                peak: false,
                seen: Seen::default(),
            };
            circuit.set_program("pc", program).unwrap();
            let mut app = headless_app(0);
            let robot = app.world_mut().spawn((BodyTree(base), circuit)).id();
            for _ in 0..boxes {
                let mut lies = BodyDef::new("box", JointDef::Free);
                let cube = Shape::Box(Vec3::splat(0.1));
                lies.geoms.push(GeomDef::solid("box", cube, plastic()));
                app.world_mut().spawn(BodyTree(lies));
            }
            app.finish();
            app.cleanup();
            for _ in 0..if boxes > 0 { 2 } else { 180 } {
                app.update();
            }
            let circuit = app.world().get::<Circuit>(robot).unwrap();
            let arm = app
                .world()
                .resource::<Physics>()
                .hinge(robot, "arm")
                .unwrap()
                .0;
            let item = circuit.health.item("servo").unwrap().clone();
            let state = &circuit.state;
            (
                state.joints[&servo].angle_rad,
                state.motors[&servo],
                arm,
                item,
            )
        };
    let hold_clutched =
        |mass_kg, target, by_speed, clutch| in_a_heap(0, mass_kg, target, by_speed, clutch);
    let hold = |mass_kg: f32, target: f32, by_speed: bool| {
        let (angle, motor, ..) = hold_clutched(mass_kg, target, by_speed, None);
        (angle, motor)
    };
    let (sag, motor) = hold(0.5, 0.0, false);
    assert!((-0.07..-0.02).contains(&sag), "{sag} rad");
    assert!(motor.supply_current_a > 0.05, "holding costs current");
    let (sag, _) = hold(3.0, 0.0, false);
    assert!(sag < -0.5, "2.9 N·m are too much: {sag} rad");
    let (angle, motor) = hold(0.01, 3.0, true);
    assert!(
        (motor.speed_rad_s - 3.0).abs() < 0.05 && (angle - 9.0).abs() < 0.2,
        "{} rad/s, {angle} rad",
        motor.speed_rad_s
    );

    // 0.49 N·m on the joint: a clutch of 1 N·m holds it as the gears would, one of 0.2 N·m lets it fall while the
    // servo holds its horn, and its gears take no more than the clutch passes on.
    let clutch = |slip_nm| {
        Some(Clutch {
            slip_nm,
            life_turns: 1e4,
        })
    };
    let (angle, _, arm, servo_item) = hold_clutched(0.5, 0.0, false, clutch(1.0));
    assert!(
        (-0.07..-0.02).contains(&angle) && (arm - angle).abs() < 0.01,
        "{angle}, {arm} rad"
    );
    assert!(servo_item.damage[Cause::Wear as usize] < 1e-7);
    let (angle, _, arm, servo_item) = hold_clutched(0.5, 0.0, false, clutch(0.2));
    assert!(
        angle.abs() < 0.05 && arm < -1.0,
        "servo at {angle} rad, arm at {arm} rad"
    );
    assert!(servo_item.load < 0.2 / 3.0 * 1.1, "{}", servo_item.load);
    assert!(servo_item.damage[Cause::Wear as usize] > 1e-5);

    // So many boxes in one place fill MuJoCo's memory, and it gives no forces at all.
    in_a_heap(300, 0.5, 0.0, false, clutch(1.0));
}

#[test]
fn a_bolted_base_leaves_room_for_its_first_link() {
    let mut base = BodyDef::new("base", JointDef::Fixed).at(Transform::from_xyz(0.0, 1.0, 0.0));
    let mut plate = BodyDef::new("plate", JointDef::Fixed);
    let mut link = BodyDef::new("link", JointDef::hinge(Vec3::Y));
    let cube = |name: &str, x: f32| {
        let shape = Shape::Box(Vec3::splat(0.1));
        GeomDef::solid(name, shape, plastic()).at(Transform::from_xyz(x, 0.0, 0.0))
    };
    base.geoms.push(cube("base", 0.0));
    plate.geoms.push(cube("plate", 0.03));
    link.geoms
        .push(cube("link", 0.0).at(Transform::from_xyz(0.05, 0.0, 0.03)));
    base.children.extend([plate, link]);
    let mut app = headless_app(0);
    let tree = app.world_mut().spawn(BodyTree(base)).id();
    app.finish();
    app.cleanup();
    for _ in 0..30 {
        app.update();
    }
    let physics = app.world().resource::<Physics>();
    assert_eq!(physics.hinge(tree, "link").unwrap().0, 0.0);
    assert_eq!(physics.touching_itself(tree).count(), 0);
}

#[test]
fn a_computer_reads_the_sensors_on_its_own_pins() {
    let level = "Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.0)";
    let pi = format!(
        r#"(id: "pi", name: "computer", manufacturer: "test", datasheet: "-", mass_kg: 0.3,
        size_m: (0.1, 0.04, 0.1), material: "abs", pins: {{ "IN": PowerIn,
            "I2C": I2c(address: None, level: {level}), "GPIO": Signal(dir: In, level: {level}) }},
        power: [(pin: "IN", min_v: 10.0, max_v: 30.0, current_a: 0.5)],
        model: Computer(interface: [], supply: "IN", full_load_extra_a: 0.5, gflops: 40.0,
            inference_efficiency: 0.25, overhead_s: 0.0005,
            thermal: (resistance_k_per_w: 2.0, heat_capacity_j_per_k: 200.0, throttle_start_c: 90.0,
                throttle_full_c: 100.0, throttled_speed: 0.5, shutdown_c: 110.0)))"#
    );
    let gyro = format!(
        r#"(id: "gyro", name: "I2C IMU", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
        size_m: (0.02, 0.01, 0.02), material: "abs",
        pins: {{ "I2C": I2c(address: Some(0x28), level: {level}) }},
        model: Imu(interface: ["I2C"], rate_hz: 100.0, accel_range_g: 4.0, gyro_range_dps: 2000.0,
            accel_noise_g_per_sqrt_hz: 0.0, gyro_noise_dps_per_sqrt_hz: 0.0, tilt_error_deg: Some(0.0)))"#
    );
    let switch = format!(
        r#"(id: "switch", name: "switch", manufacturer: "test", datasheet: "-", mass_kg: 0.001,
        size_m: (0.02, 0.01, 0.01), material: "abs",
        pins: {{ "OUT": Signal(dir: Out, level: {level}) }},
        model: Switch(interface: ["OUT"], operating_force_n: 1.5, releasing_force_n: 0.3))"#
    );
    let mut catalog = PartCatalog::default();
    for text in [PARTS[0], &pi, &gyro, &switch] {
        catalog.add_part_ron("part", text).unwrap();
    }
    let part = |name: &str| PartInstance {
        name: name.into(),
        part: name.into(),
    };
    let build = |wires: &[(&str, &str)]| {
        let assembly = Assembly {
            parts: ["pack", "pi", "gyro", "switch"].map(part).into(),
            wires: wires.iter().map(|w| (w.0.into(), w.1.into())).collect(),
            ..Default::default()
        };
        Netlist::build(&assembly, &catalog)
    };
    let wires = [
        ("pack.+", "pi.IN"),
        ("pi.I2C", "gyro.I2C"),
        ("pi.GPIO", "switch.OUT"),
    ];
    assert!(build(&wires[..2]).1.to_string().contains("switch.OUT"));
    let net = build(&wires).0.unwrap();

    struct Feel(Arc<Mutex<Vec<bool>>>);
    impl Program for Feel {
        fn rate_hz(&self) -> f32 {
            50.0
        }
        fn tick(&mut self, io: &ProgramIo) -> PolicyCommand {
            if io.imu("gyro").is_some() {
                self.0.lock().unwrap().extend(io.switch("switch"));
            }
            PolicyCommand::default()
        }
    }
    let felt = |mass_kg: f32| {
        let plastic = MaterialSpec {
            id: "abs".into(),
            density_kg_m3: 1000.0,
            friction: 0.4,
            restitution: 0.0,
            roughness: None,
            source: String::new(),
            ..default()
        };
        let cube = |name: &str, mass_kg| {
            GeomDef::new(name, Shape::Box(Vec3::splat(0.1)), mass_kg, plastic.clone())
        };
        let mut foot = BodyDef::new("foot", JointDef::Free).at(Transform::from_xyz(0.0, 0.3, 0.0));
        foot.geoms.push(cube("foot", mass_kg));
        let mut circuit = Circuit::new(net.clone(), ());
        circuit.mount("gyro", "foot", Transform::IDENTITY).unwrap();
        circuit
            .mount("switch", "foot", Transform::IDENTITY)
            .unwrap();
        let closed = Arc::new(Mutex::new(Vec::new()));
        circuit.set_program("pi", Feel(closed.clone())).unwrap();
        let mut app = headless_app(0);
        app.world_mut().spawn((BodyTree(foot), circuit));
        app.world_mut().spawn((
            StaticGeom(cube("floor", 0.0)),
            Transform::from_xyz(0.0, 0.0, 0.0),
        ));
        app.finish();
        app.cleanup();
        for _ in 0..90 {
            app.update();
        }
        let closed = closed.lock().unwrap();
        (closed[0], *closed.last().unwrap())
    };
    assert_eq!(felt(1.0), (false, true), "10 N in the end");
    assert_eq!(felt(0.02), (false, false), "0.2 N in the end");
}

/// `n` servos on one bus, each turning a light arm: named servo1, servo2 and on.
fn servo_chain(
    n: usize,
    imperfections: Imperfections,
    wear: f64,
    mass_kg: f32,
) -> (Vec<CircuitState>, Netlist, f32) {
    let servo = r#"(id: "servo", name: "servo", manufacturer: "test", datasheet: "-", mass_kg: 0.02,
        size_m: (0.02, 0.03, 0.02), material: "abs", pins: { "VIN": PowerIn, "BUS": ServoBus },
        power: [(pin: "VIN", min_v: 10.0, max_v: 30.0, current_a: 0.02)],
        model: Servo(supply: "VIN", bus: "BUS", rated_v: 22.2, free_speed_rpm: 80.0,
            stall_torque_nm: 1.5, stall_current_a: 2.0, free_current_a: 0.1, counts_per_rev: 4096.0,
            inertia_kg_m2: 0.001, baud: Some(57600.0), bus_bytes: Some((13.0, 16.0)), backlash_deg: Some(2.0)))"#;
    let adapter = r#"(id: "bus", name: "adapter", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
        size_m: (0.05, 0.02, 0.02), material: "abs", pins: { "USB": Usb, "BUS": ServoBus },
        model: ServoAdapter(usb: "USB", bus: "BUS"))"#;
    let mut catalog = PartCatalog::default();
    for text in PARTS.iter().chain(&[servo, adapter]) {
        catalog.add_part_ron("part", text).unwrap();
    }
    let names: Vec<String> = (1..=n).map(|i| format!("servo{i}")).collect();
    let part = |name: &str, part: &str| PartInstance {
        name: name.into(),
        part: part.into(),
    };
    let mut parts = vec![part("pack", "pack"), part("pc", "pc"), part("bus", "bus")];
    let mut wires = vec![
        ("pack.+".to_string(), "pc.IN".to_string()),
        ("pc.USB1".into(), "bus.USB".into()),
    ];
    for name in &names {
        parts.push(part(name, "servo"));
        wires.push(("pack.+".into(), format!("{name}.VIN")));
        wires.push(("bus.BUS".into(), format!("{name}.BUS")));
    }
    let assembly = Assembly {
        parts,
        wires,
        can_ids: names.iter().zip(1..).map(|(n, i)| (n.clone(), i)).collect(),
        ..Default::default()
    };
    let (net, report) = Netlist::build(&assembly, &catalog);
    let net = net.unwrap_or_else(|| panic!("{report}"));

    let mut base = BodyDef::new("base", JointDef::Fixed).at(Transform::from_xyz(0.0, 1.0, 0.0));
    let mut circuit = Circuit::new(net.clone(), ());
    for (i, name) in names.iter().enumerate() {
        let mut arm = BodyDef::new(format!("arm{i}"), JointDef::hinge(Vec3::X))
            .at(Transform::from_xyz(0.3 * i as f32, 0.0, 0.0));
        arm.inertial = Some(Inertial {
            mass_kg,
            center: Vec3::new(0.0, 0.0, -0.1),
            inertia_kg_m2: Mat3::from_diagonal(Vec3::splat(1e-4)),
        });
        base.children.push(arm);
        let control = JointControl {
            gear_ratio: 1.0,
            gear_efficiency: 1.0,
            stiffness_nm_per_rad: 10.0,
            damping_nm_s_per_rad: 0.2,
            torque_limit_nm: 10.0,
            peak_torque_nm: 10.0,
            peak_channel: None,
            channel: 3,
            by_speed: false,
            clutch: None,
        };
        circuit
            .mount_joint(name, &format!("arm{i}"), control)
            .unwrap();
        let mut damage = Damage::default();
        damage[Cause::Wear as usize] = wear;
        let worn = (name.clone(), damage);
        let mut all = circuit.health.wear();
        all.0.insert(worn.0, worn.1);
        circuit.health.set_wear(all);
    }
    let program = Hold {
        target: 0.0,
        peak: false,
        seen: Seen::default(),
    };
    circuit.set_program("pc", program).unwrap();
    let mut app = headless_app(0);
    app.insert_resource(imperfections);
    let robot = app.world_mut().spawn((BodyTree(base), circuit)).id();
    app.finish();
    app.cleanup();
    let mut states = Vec::new();
    for _ in 0..60 {
        app.update();
        states.push(app.world().get::<Circuit>(robot).unwrap().state.clone());
    }
    let arm = app
        .world()
        .resource::<Physics>()
        .hinge(robot, "arm0")
        .unwrap()
        .0;
    (states, net, arm)
}

#[test]
fn commands_queue_on_a_slow_bus() {
    let bus = Imperfections {
        bus: Some(0.0),
        ..default()
    };
    let (states, net, _) = servo_chain(6, bus, 0.0, 0.05);
    let last = net.part("servo6").unwrap().0;
    let first = net.part("servo1").unwrap().0;
    let state = states.last().unwrap();
    // 13 bytes of 10 bits each at 57 600 baud, after each other: 2.3 ms for the first, 13.5 ms for the last, within
    // a step of the physics.
    let (first, last) = (state.command_age_s[&first], state.command_age_s[&last]);
    let step = 1.0 / PHYSICS_HZ as f32;
    assert!((first - 0.00226).abs() < step, "{first} s");
    assert!((last - 0.01354).abs() < step, "{last} s");

    let (states, ..) = servo_chain(6, Imperfections::default(), 0.0, 0.05);
    assert!(states.last().unwrap().command_age_s.is_empty());
}

#[test]
fn a_lossy_bus_keeps_the_last_reading() {
    let lossy = Imperfections {
        bus: Some(0.5),
        ..default()
    };
    let (states, net, _) = servo_chain(2, lossy, 0.0, 0.05);
    let servo = net.part("servo1").unwrap().0;
    let readings: Vec<_> = states.iter().filter_map(|s| s.joints.get(&servo)).collect();
    assert!(readings.len() > 50, "{} readings", readings.len());
}

#[test]
fn worn_gears_have_more_play() {
    let play = Imperfections {
        gear_play: true,
        ..default()
    };
    // The arm hangs on one flank of the teeth, half of the play further down than the servo reads.
    let gap = |imperfections, wear| {
        let (states, net, arm) = servo_chain(1, imperfections, wear, 0.3);
        let servo = net.part("servo1").unwrap().0;
        states.last().unwrap().joints[&servo].angle_rad - arm
    };
    let tight = gap(Imperfections::default(), 0.0);
    assert!(tight.abs() < 0.002, "{tight} rad without play");
    let half = 1f32.to_radians();
    let new = gap(play, 0.0);
    assert!((new / half - 1.0).abs() < 0.1, "{new} rad, {half} expected");
    let worn = gap(play, 0.5);
    assert!((worn / new - 2.5).abs() < 0.2, "{worn} rad worn, {new} new");
}
