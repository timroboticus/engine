use bevy::prelude::*;
use engine::prelude::*;

const BATTERY: &str = r#"(
    id: "pack", name: "2S pack", manufacturer: "test", datasheet: "-", mass_kg: 0.1,
    size_m: (0.07, 0.02, 0.04), material: "abs",
    pins: { "+": PowerOut(Battery) },
    model: Battery(series: 2, parallel: 1, cell_capacity_ah: 0.01, cell_internal_resistance_ohm: 0.03,
        cell_cutoff_v: 3.0, max_discharge_a: 10.0,
        cell_ocv_curve: [(0.0, 3.0), (0.5, 3.7), (1.0, 4.2)]),
)"#;

const BUCK: &str = r#"(
    id: "buck5", name: "5 V buck", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
    size_m: (0.04, 0.01, 0.02), material: "abs",
    pins: { "VIN": PowerIn, "OUT": PowerOut(Regulated(from: "VIN", output_v: 5.0, dropout_v: 1.0,
        max_current_a: 2.0, quiescent_a: 0.005, efficiency: Some(0.8))) },
    power: [(pin: "VIN", min_v: 4.5, max_v: 40.0, current_a: 0.0)],
    model: Passive,
)"#;

const MCU: &str = r#"(
    id: "mcu", name: "3.3 V MCU board", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
    size_m: (0.05, 0.01, 0.03), material: "abs",
    pins: {
        "5V": PowerIn,
        "3V3": PowerOut(Regulated(from: "5V", output_v: 3.3, dropout_v: 1.1, max_current_a: 0.8,
            quiescent_a: 0.005, efficiency: None)),
        "D1": Signal(dir: InOut, level: Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.5), pwm: true),
        "D2": Signal(dir: InOut, level: Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.5), pwm: true),
        "D3": Signal(dir: InOut, level: Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.5), pwm: true),
        "RX": Signal(dir: In, level: Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.5)),
        "I2C": I2c(address: None, level: Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.5)),
    },
    power: [(pin: "5V", min_v: 4.4, max_v: 6.0, current_a: 0.0),
            (pin: "3V3", min_v: 3.0, max_v: 3.6, current_a: 0.05)],
    model: Microcontroller(loop_rate_hz: 1000.0, pwm_channels: 16),
)"#;

const COMPUTER: &str = r#"(
    id: "computer", name: "onboard computer", manufacturer: "test", datasheet: "-", mass_kg: 0.05,
    size_m: (0.05, 0.02, 0.05), material: "abs",
    pins: {
        "5V": PowerIn,
        "TX": Signal(dir: Out, level: Fixed(high_v: 3.3, max_in_v: 3.6, min_high_v: 2.0)),
    },
    power: [(pin: "5V", min_v: 4.6, max_v: 5.5, current_a: 0.56)],
    model: Computer(interface: ["TX"], supply: "5V", full_load_extra_a: 1.38, gflops: 40.0,
        inference_efficiency: 0.25, overhead_s: 0.0005,
        thermal: (resistance_k_per_w: 7.0, heat_capacity_j_per_k: 22.0,
            throttle_start_c: 80.0, throttle_full_c: 85.0, throttled_speed: 0.6, shutdown_c: 110.0,
            fan: Some((on_c: 60.0, off_c: 55.0, resistance_k_per_w: 3.8)))),
)"#;

const LAMP: &str = r#"(
    id: "LAMP", name: "lamp", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
    size_m: (0.01, 0.01, 0.01), material: "abs",
    pins: {"5V": PowerIn},
    power: [(pin: "5V", min_v: 4.5, max_v: 5.5, current_a: AMPS)],
    model: Passive,
)"#;
const TOF: &str = r#"(
    id: "tof", name: "I2C range sensor", manufacturer: "test", datasheet: "-", mass_kg: 0.001,
    size_m: (0.01, 0.01, 0.01), material: "abs",
    pins: { "VIN": PowerIn, "I2C": I2c(address: Some(0x29), level: Rail("VIN")) },
    power: [(pin: "VIN", min_v: 2.6, max_v: 5.5, current_a: 0.02)],
    model: RangeSensor(interface: ["I2C"], min_range_m: 0.03, max_range_m: 2.0, fov_deg: 25.0,
        rate_hz: 30.0, noise_fraction: 0.0, resolution_m: 0.001, optical: true),
)"#;

const SONAR: &str = r#"(
    id: "sonar", name: "5 V echo sensor", manufacturer: "test", datasheet: "-", mass_kg: 0.008,
    size_m: (0.045, 0.02, 0.015), material: "abs",
    pins: { "VCC": PowerIn,
        "TRIG": Signal(dir: In, level: Fixed(high_v: 5.0, max_in_v: 5.5, min_high_v: 2.5)),
        "ECHO": Signal(dir: Out, level: Fixed(high_v: 5.0, max_in_v: 5.5, min_high_v: 2.5)) },
    power: [(pin: "VCC", min_v: 4.5, max_v: 5.5, current_a: 0.015)],
    model: RangeSensor(interface: ["TRIG", "ECHO"], min_range_m: 0.02, max_range_m: 4.0, fov_deg: 15.0,
        rate_hz: 16.0, noise_fraction: 0.0, resolution_m: 0.003),
)"#;

const DRIVER: &str = r#"(
    id: "hbridge", name: "dual H-bridge", manufacturer: "test", datasheet: "-", mass_kg: 0.002,
    size_m: (0.02, 0.005, 0.02), material: "abs",
    pins: { "VM": PowerIn, "VCC": PowerIn,
        "AIN1": Signal(dir: In, level: Rail("VCC")), "AIN2": Signal(dir: In, level: Rail("VCC")),
        "PWMA": Signal(dir: In, level: Rail("VCC")), "STBY": Signal(dir: In, level: Rail("VCC")),
        "AOUT": Motor },
    power: [(pin: "VM", min_v: 2.5, max_v: 13.5, current_a: 0.0),
            (pin: "VCC", min_v: 2.7, max_v: 5.5, current_a: 0.002)],
    model: MotorDriver(motor_supply: "VM", standby: Some("STBY"), continuous_current_a: 1.2,
        peak_current_a: 3.2, channels: [(in1: "AIN1", in2: "AIN2", pwm: "PWMA", out: "AOUT")]),
)"#;

const MOTOR: &str = r#"(
    id: "gearmotor", name: "6 V gearmotor", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
    size_m: (0.012, 0.01, 0.03), material: "steel",
    pins: { "M": Motor },
    model: DcMotor(rated_v: 6.0, free_speed_rpm: 310.0, free_current_a: 0.1, stall_torque_nm: 0.167,
        stall_current_a: 1.6, gear_ratio: 100.0, rotor_inertia_kg_m2: 1e-8),
)"#;

fn material(id: &str, density_kg_m3: f32, friction: f32) -> MaterialSpec {
    MaterialSpec {
        id: id.into(),
        density_kg_m3,
        friction,
        restitution: 0.0,
        roughness: None,
        source: String::new(),
        ..default()
    }
}

fn catalog() -> PartCatalog {
    let mut catalog = PartCatalog::default();
    for (name, text) in [
        ("battery", BATTERY),
        ("buck", BUCK),
        ("mcu", MCU),
        ("computer", COMPUTER),
        ("tof", TOF),
        ("sonar", SONAR),
        ("driver", DRIVER),
        ("motor", MOTOR),
    ] {
        catalog.add_part_ron(name, text).unwrap();
    }
    // Different currents, so that the order they are added in shows in the last bit.
    for (id, amps) in [("lamp1", "0.1"), ("lamp2", "0.2"), ("lamp3", "0.3")] {
        let text = LAMP.replace("LAMP", id).replace("AMPS", amps);
        catalog.add_part_ron(id, &text).unwrap();
    }
    catalog
}

fn assembly(extra_wires: &[(&str, &str)], skip: &[&str]) -> Assembly {
    let parts = [
        ("battery", "pack"),
        ("buck", "buck5"),
        ("mcu", "mcu"),
        ("tof", "tof"),
        ("driver", "hbridge"),
        ("motor", "gearmotor"),
    ];
    let wires = [
        ("battery.+", "buck.VIN"),
        ("buck.OUT", "mcu.5V"),
        ("mcu.3V3", "tof.VIN"),
        ("mcu.I2C", "tof.I2C"),
        ("battery.+", "driver.VM"),
        ("mcu.3V3", "driver.VCC"),
        ("mcu.D1", "driver.AIN1"),
        ("mcu.D2", "driver.AIN2"),
        ("mcu.D3", "driver.PWMA"),
        ("mcu.3V3", "driver.STBY"),
        ("driver.AOUT", "motor.M"),
    ];
    Assembly {
        parts: parts
            .iter()
            .map(|(name, part)| PartInstance {
                name: name.to_string(),
                part: part.to_string(),
            })
            .collect(),
        wires: wires
            .iter()
            .chain(extra_wires)
            .filter(|(a, b)| !skip.contains(a) && !skip.contains(b))
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect(),
        max_duty: None,
        can_ids: Default::default(),
    }
}

fn errors(assembly: &Assembly) -> Vec<String> {
    let (_, report) = Netlist::build(assembly, &catalog());
    report
        .issues
        .into_iter()
        .filter(|i| i.severity == IssueSeverity::Error)
        .map(|i| i.message)
        .collect()
}

#[test]
fn valid_assembly_has_no_errors() {
    let (net, report) = Netlist::build(&assembly(&[], &[]), &catalog());
    assert!(net.is_some(), "{report}");
    // A 6 V motor on a 2S pack is allowed, with a warning.
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.message.contains("keep PWM below"))
    );
}

#[test]
fn supplies_count_the_stalled_motor_at_peak() {
    let (net, _) = Netlist::build(&assembly(&[], &[]), &catalog());
    let supplies = net.unwrap().supplies();
    let names: Vec<_> = supplies.iter().map(|s| s.output.as_str()).collect();
    assert_eq!(names, ["battery.+", "buck.OUT", "mcu.3V3"]);
    let pack = &supplies[0];
    assert!(
        pack.battery && pack.peak_a > pack.typical_a + 1.0,
        "{pack:?}"
    );
}

#[test]
fn five_volt_echo_into_three_volt_pin_is_an_error() {
    let mut a = assembly(&[], &[]);
    a.parts.push(PartInstance {
        name: "sonar".into(),
        part: "sonar".into(),
    });
    a.wires.extend(
        [
            ("buck.OUT", "sonar.VCC"),
            ("mcu.D1", "sonar.TRIG"),
            ("mcu.D2", "sonar.ECHO"),
        ]
        .map(|(x, y)| (x.to_string(), y.to_string())),
    );
    let errors = errors(&a);
    assert!(
        errors.iter().any(|e| e.contains("sonar.ECHO drives 5.0 V")),
        "{errors:?}"
    );
}

#[test]
fn unpowered_and_unwired_parts_are_errors() {
    let errors = errors(&assembly(&[], &["mcu.I2C", "driver.VM", "driver.AOUT"]));
    let expect = [
        "tof.I2C is not connected",
        "driver.VM is not powered",
        "motor motor is not connected to a motor driver",
    ];
    for e in expect {
        assert!(
            errors.iter().any(|m| m.contains(e)),
            "missing `{e}` in {errors:?}"
        );
    }
}

#[test]
fn an_input_only_pin_cannot_drive_a_motor_driver() {
    let errors = errors(&assembly(&[("mcu.RX", "driver.AIN1")], &["mcu.D1"]));
    assert!(
        errors.iter().any(|e| e.contains("input-only")),
        "{errors:?}"
    );
}

#[test]
fn a_motor_on_a_signal_pin_needs_a_driver() {
    let errors = errors(&assembly(&[("mcu.D1", "motor.M")], &["driver.AOUT"]));
    assert!(
        errors.iter().any(|e| e.contains("needs a motor driver")),
        "{errors:?}"
    );
}

#[test]
fn i2c_address_conflict_is_an_error() {
    let mut a = assembly(&[("mcu.3V3", "tof2.VIN"), ("mcu.I2C", "tof2.I2C")], &[]);
    a.parts.push(PartInstance {
        name: "tof2".into(),
        part: "tof".into(),
    });
    let errors = errors(&a);
    assert!(errors.iter().any(|e| e.contains("0x29")), "{errors:?}");
}

struct Forward;

impl Controller for Forward {
    fn tick(&mut self, io: &mut McuIo) {
        io.digital_write("D1", true);
        io.digital_write("D2", false);
        io.pwm_write("D3", 0.8);
    }
}

/// A wheel on an axle welded to the world, driven by the motor; returns (wheel speed, battery
/// soc).
fn spin(soc: f32) -> (f32, f64) {
    let mut app = headless_app(0);
    let (net, report) = Netlist::build(&assembly(&[], &[]), &catalog());
    let net = net.unwrap_or_else(|| panic!("{report}"));
    let rubber = material("rubber", 1100.0, 0.9);
    let mut axle = BodyDef::new("axle", JointDef::Fixed).at(Transform::from_xyz(0.0, 1.0, 0.0));
    let mut wheel = BodyDef::new("wheel", JointDef::hinge(Vec3::X));
    wheel
        .geoms
        .push(GeomDef::new("tire", Shape::Sphere(0.03), 0.05, rubber));
    axle.children.push(wheel);
    let mut circuit = Circuit::new(net, Forward);
    circuit.mount_motor("motor", "wheel").unwrap();
    circuit.set_battery_soc("battery", soc);
    let robot = app.world_mut().spawn((BodyTree(axle), circuit)).id();
    app.finish();
    app.cleanup();
    for _ in 0..120 {
        app.update();
    }
    let state = &app.world().get::<Circuit>(robot).unwrap().state;
    let speed = state.motors.values().next().map_or(0.0, |m| m.speed_rad_s);
    (speed, state.battery_soc[&0])
}

#[test]
fn motor_spins_and_drains_battery() {
    let (speed, soc) = spin(1.0);
    // 80% of a full 8.4 V pack into a 6 V / 310 rpm motor: ~1.1 × free speed, less friction.
    assert!(speed > 25.0 && speed < 45.0, "speed {speed} rad/s");
    assert!(soc < 1.0, "battery should drain");
}

/// Brakes, and drives off after two seconds.
struct Wait;

impl Controller for Wait {
    fn tick(&mut self, io: &mut McuIo) {
        let go = io.time_s > 2.0;
        io.digital_write("D1", true);
        io.digital_write("D2", !go);
        io.pwm_write("D3", 0.8);
    }
}

#[test]
fn robots_stay_awake_and_wake_what_they_drive_into() {
    let mut app = headless_app(0);
    app.add_plugins(ArenaPlugin::default());
    let (net, _) = Netlist::build(&assembly(&[], &[]), &catalog());
    let mut circuit = Circuit::new(net.unwrap(), Wait);
    circuit.mount_motor("motor", "wheels").unwrap();

    let ball = |x: f32, y: f32, z: f32, friction: f32| {
        GeomDef::new(
            format!("ball {x}"),
            Shape::Sphere(0.03),
            0.05,
            material("ball", 1100.0, friction),
        )
        .at(Transform::from_xyz(x, y, z))
    };
    let solid = |name: &str, size: Vec3, kg: f32| {
        GeomDef::new(name, Shape::Box(size), kg, material("pine", 500.0, 0.2))
    };
    let mut wheels =
        BodyDef::new("wheels", JointDef::hinge(Vec3::X)).at(Transform::from_xyz(0.0, -0.02, -0.03));
    wheels.geoms = vec![ball(-0.06, 0.0, 0.0, 0.9), ball(0.06, 0.0, 0.0, 0.9)];
    let mut chassis =
        BodyDef::new("chassis", JointDef::Free).at(Transform::from_xyz(0.0, 0.05, 0.0));
    chassis.geoms = vec![
        solid("deck", Vec3::new(0.08, 0.02, 0.2), 0.3),
        ball(0.0, -0.02, 0.08, 0.0),
    ];
    chassis.children.push(wheels);
    let mut thing = BodyDef::new("thing", JointDef::Free).at(Transform::from_xyz(0.0, 0.05, 0.3));
    thing.geoms = vec![solid("thing", Vec3::splat(0.1), 0.1)];

    let robot = app.world_mut().spawn((BodyTree(chassis), circuit)).id();
    let thing = app.world_mut().spawn(BodyTree(thing)).id();
    let mut still = BodyDef::new("still", JointDef::Free).at(Transform::from_xyz(0.5, 0.05, 0.0));
    still.geoms = vec![solid("still", Vec3::splat(0.1), 0.1)];
    let (net, _) = Netlist::build(&assembly(&[], &[]), &catalog());
    let circuit = Circuit::new(net.unwrap(), Wait);
    let without_motors = app.world_mut().spawn((BodyTree(still), circuit)).id();
    app.finish();
    app.cleanup();
    let mut slept = false;
    let mut woke = false;
    for update in 0..240 {
        app.update();
        let physics = app.world().resource::<Physics>();
        for robot in [robot, without_motors] {
            assert!(!physics.asleep(robot), "after {update} updates");
        }
        slept |= physics.asleep(thing);
        woke |= slept && !physics.asleep(thing);
    }
    let at = app.world().get::<Transform>(thing).unwrap().translation;
    assert!(slept && woke && at.z > 0.32, "{slept} {woke} {at}");
}

#[test]
fn empty_battery_runs_nothing() {
    let (speed, _) = spin(0.0);
    assert!(speed.abs() < 0.1, "speed {speed} rad/s");
}

/// What the optical sensor measures, and one without light beside it, with a wall ahead.
fn ranges(wall_m: f32, visibility_m: Option<f32>) -> [Option<f32>; 2] {
    let mut app = headless_app(0);
    app.insert_resource(Weather {
        visibility_m,
        ..default()
    });
    let sonar = TOF
        .replace("\"tof\"", "\"ping\"")
        .replace("0x29", "0x30")
        .replace("optical: true", "optical: false");
    let mut catalog = catalog();
    catalog.add_part_ron("ping", &sonar).unwrap();
    let mut assembly = assembly(&[("mcu.3V3", "ping.VIN"), ("mcu.I2C", "ping.I2C")], &[]);
    assembly.parts.push(PartInstance {
        name: "ping".into(),
        part: "ping".into(),
    });
    let (net, report) = Netlist::build(&assembly, &catalog);
    let net = net.unwrap_or_else(|| panic!("{report}"));
    let abs = material("abs", 1050.0, 0.4);
    let mut mount = BodyDef::new("mount", JointDef::Fixed).at(Transform::from_xyz(0.0, 0.5, 0.0));
    mount.geoms.push(GeomDef::new(
        "board",
        Shape::Box(Vec3::splat(0.02)),
        0.01,
        abs.clone(),
    ));
    let mut circuit = Circuit::new(net, Forward);
    for sensor in ["tof", "ping"] {
        circuit
            .mount(sensor, "mount", Transform::from_xyz(0.0, 0.0, -0.005))
            .unwrap();
    }
    let robot = app.world_mut().spawn((BodyTree(mount), circuit)).id();
    app.world_mut().spawn((
        StaticGeom(GeomDef::new(
            "wall",
            Shape::Box(Vec3::new(2.0, 2.0, 0.1)),
            0.0,
            abs,
        )),
        Transform::from_xyz(0.0, 0.5, -0.01 - wall_m - 0.05),
    ));
    app.finish();
    app.cleanup();
    for _ in 0..30 {
        app.update();
    }
    let circuit = app.world().get::<Circuit>(robot).unwrap();
    ["tof", "ping"].map(|name| {
        let (part, _) = circuit.netlist.part(name).unwrap();
        circuit.state.ranges_m[&part]
    })
}

#[test]
fn range_sensor_sees_a_wall() {
    let range = ranges(0.6, None)[0].expect("the wall is in range");
    assert!((range - 0.6).abs() < 0.05, "range {range} m");
}

#[test]
fn dust_hides_a_wall_from_light_but_not_from_sound() {
    let [near, far] = [0.9, 1.0].map(|wall_m| ranges(wall_m, Some(5.0)));
    assert!(near.iter().all(Option::is_some), "{near:?}");
    assert!(far[0].is_none() && far[1].is_some(), "{far:?}");
}

/// Drives a pin with the first channel of the computer's commands.
struct Obey;

impl Controller for Obey {
    fn tick(&mut self, io: &mut McuIo) {
        let duty = io.command("pi").map_or(0.0, |(c, _)| c[0]);
        io.pwm_write("D3", duty);
    }
}

/// Runs the computer with an inference of `macs` requested 20 times per second.
fn compute(macs: f64, ambient_c: f32, seconds: f32) -> Circuit {
    compute_in(Weather::default(), macs, None, ambient_c, seconds)
}

/// Also hands it a numbered picture, 30 times per second.
fn compute_in(
    weather: Weather,
    macs: f64,
    vision: Option<Vision>,
    ambient_c: f32,
    seconds: f32,
) -> Circuit {
    let mut app = headless_app(0);
    app.insert_resource(weather);
    let wires = [
        ("buck.OUT", "pi.5V"),
        ("pi.TX", "mcu.RX"),
        ("buck.OUT", "lamp1.5V"),
        ("buck.OUT", "lamp2.5V"),
        ("buck.OUT", "lamp3.5V"),
    ];
    let mut assembly = assembly(&wires, &[]);
    for (name, part) in [
        ("pi", "computer"),
        ("lamp1", "lamp1"),
        ("lamp2", "lamp2"),
        ("lamp3", "lamp3"),
    ] {
        assembly.parts.push(PartInstance {
            name: name.into(),
            part: part.into(),
        });
    }
    let mut catalog = catalog();
    let battery = catalog.parts.get_mut("pack").unwrap();
    if let engine::catalog::Model::Battery {
        cell_capacity_ah, ..
    } = &mut battery.model
    {
        *cell_capacity_ah = 10.0;
    }
    let (net, report) = Netlist::build(&assembly, &catalog);
    let mut circuit = Circuit::new(net.unwrap_or_else(|| panic!("{report}")), Obey);
    circuit.set_workload(Workload::macs(macs));
    circuit.set_vision(vision);
    app.insert_resource(AmbientTemperature(ambient_c));
    circuit.expose(&weather);
    circuit.warm_up(20.0, AmbientTemperature(ambient_c));
    let body = BodyTree(BodyDef::new("board", JointDef::Fixed));
    let robot = app.world_mut().spawn((body, circuit)).id();
    app.finish();
    app.cleanup();
    for i in 0..(seconds * TIMESTEP_HZ as f32) as usize {
        if i % 3 == 1 {
            let mut circuit = app.world_mut().get_mut::<Circuit>(robot).unwrap();
            circuit.send_command([0.5; COMMAND_CHANNELS]);
        }
        if i % 2 == 0 {
            let mut circuit = app.world_mut().get_mut::<Circuit>(robot).unwrap();
            circuit.look_at(i as u64 / 2);
        }
        app.update();
    }
    app.world_mut().entity_mut(robot).take::<Circuit>().unwrap()
}

fn pi(circuit: &Circuit) -> &ComputerState {
    circuit.state.computers.values().next().unwrap()
}

#[test]
fn computer_heats_with_the_size_of_its_model() {
    let small = compute(1e4, 25.0, 2.0);
    let large = compute(1e9, 25.0, 2.0);
    assert!(
        (pi(&small).temperature_c - 45.0).abs() < 1.5,
        "{:?}",
        pi(&small)
    );
    assert!(
        (pi(&large).temperature_c - 62.0).abs() < 2.0,
        "{:?}",
        pi(&large)
    );
    assert_eq!(small.outputs["D3"], 0.5);
    let current = |c: &Circuit| c.state.battery_current_a[&0];
    assert!(
        current(&large) > current(&small) + 0.5,
        "the battery feels the load"
    );
}

#[test]
fn wind_cools_a_computer() {
    let wind = Weather {
        wind_mps: Vec3::X * 5.0,
        ..default()
    };
    let computer = compute_in(wind, 1e4, None, 25.0, 2.0);
    // 2.8 W at 4.59 K/W.
    let temperature_c = pi(&computer).temperature_c;
    assert!((temperature_c - 37.9).abs() < 1.0, "{temperature_c}");
}

#[test]
fn hot_computer_throttles_then_shuts_down() {
    let warm = compute(1e8, 25.0, 2.0);
    let hot = compute(1e8, 60.0, 2.0);
    assert!(pi(&hot).speed < 1.0, "{:?}", pi(&hot));
    assert!(pi(&hot).latency_s > pi(&warm).latency_s);

    let oven = compute(1e8, 100.0, 2.0);
    assert!(pi(&oven).shut_down);
    assert_eq!(pi(&oven).command, None);
    assert_eq!(oven.outputs["D3"], 0.0);
}

#[test]
fn vision_lags_behind_and_heats_the_computer() {
    let vision = Vision {
        workload: Workload::measured(0.1),
        rate_hz: 30.0,
    };
    let blind = compute(1e4, 25.0, 2.0);
    let seeing = compute_in(Weather::default(), 1e4, Some(vision), 25.0, 2.0);
    let (picture, done_s) = pi(&seeing).seen.unwrap();
    let lag = done_s - picture as f32 / 30.0;
    // It starts on the newest picture, which is up to a frame old.
    assert!((0.1..0.16).contains(&lag), "{lag} s");
    assert!(pi(&seeing).temperature_c > pi(&blind).temperature_c + 5.0);
    assert_eq!(seeing.outputs["D3"], 0.5, "decisions go on meanwhile");
}

#[test]
fn circuits_are_deterministic_to_the_last_bit() {
    let run = || compute(1e8, 25.0, 0.1).state.battery_current_a[&0].to_bits();
    let first = run();
    for _ in 0..20 {
        assert_eq!(run(), first);
    }
}

#[test]
fn a_wall_adapter_feeds_the_robot() {
    let mut catalog = catalog();
    let adapter = BATTERY
        .split("pins:")
        .next()
        .unwrap()
        .replace("pack", "adapter")
        + r#"pins: { "+": PowerOut(Mains(output_v: 7.4, max_current_a: 0.01)) }, model: Passive)"#;
    catalog.add_part_ron("adapter", &adapter).unwrap();
    let mut assembly = assembly(&[], &[]);
    assembly.parts[0].part = "adapter".into();
    let (net, report) = Netlist::build(&assembly, &catalog);
    let warning = report.to_string();
    assert!(warning.contains("above its 0.01 A rated"), "{warning}");

    let mut app = headless_app(0);
    let mut body = BodyDef::new("board", JointDef::Fixed);
    let abs = material("abs", 1050.0, 0.4);
    let shape = Shape::Box(Vec3::splat(0.02));
    body.geoms.push(GeomDef::solid("board", shape, abs));
    let circuit = Circuit::new(net.unwrap(), Forward);
    let robot = app.world_mut().spawn((BodyTree(body), circuit)).id();
    app.finish();
    app.cleanup();
    app.update();
    let circuit = app.world().get::<Circuit>(robot).unwrap();
    assert_eq!(circuit.voltage(&(0, "+".into())), 7.4);
    assert!(circuit.state.powered.iter().all(|on| *on));
    assert!(circuit.state.battery_soc.is_empty());
}
