//! A box with a battery, a computer and a camera looking along −Z, shared by tests and the example.

use engine::bevy::prelude::*;
use engine::prelude::*;

const CAMERA: &str = include_str!("camera.ron");
const BATTERY: &str = r#"(
    id: "cell", name: "battery", manufacturer: "test", datasheet: "-", mass_kg: 0.1,
    size_m: (0.02, 0.02, 0.05), material: "abs", pins: { "+": PowerOut(Battery) },
    model: Battery(series: 1, parallel: 1, cell_capacity_ah: 5.0,
        cell_internal_resistance_ohm: 0.0, cell_cutoff_v: 3.0, max_discharge_a: 20.0,
        cell_ocv_curve: [(0.0, 5.0), (1.0, 5.0)]),
)"#;
const COMPUTER: &str = r#"(
    id: "computer", name: "computer", manufacturer: "test", datasheet: "-", mass_kg: 0.05,
    size_m: (0.05, 0.02, 0.05), material: "abs",
    pins: { "5V": PowerIn, "CAM": Camera, "3V3": PowerOut(Regulated(from: "5V", output_v: 3.3,
        dropout_v: 0.2, max_current_a: 1.0, quiescent_a: 0.0, efficiency: Some(0.9))) },
    power: [(pin: "5V", min_v: 4.6, max_v: 5.5, current_a: 0.5)],
    model: Computer(interface: [], supply: "5V", full_load_extra_a: 1.0, gflops: 40.0,
        inference_efficiency: 0.25, overhead_s: 0.0005,
        thermal: (resistance_k_per_w: 5.0, heat_capacity_j_per_k: 22.0, throttle_start_c: 80.0,
            throttle_full_c: 85.0, throttled_speed: 0.6, shutdown_c: 110.0)),
)"#;
const HEADLIGHT: &str = r#"(
    id: "headlight", name: "headlight", manufacturer: "test", datasheet: "-", mass_kg: 0.01,
    size_m: (0.01, 0.01, 0.01), material: "abs", pins: { "V": PowerIn },
    power: [(pin: "V", min_v: 4.0, max_v: 5.5, current_a: 0.0)],
    model: Lamp(supply: "V", control: None, lumens: 100.0, color_temperature_k: 6000.0,
        beam_deg: 60.0, radius_m: 0.003, full_current_a: 0.3),
)"#;

struct Idle;
impl Controller for Idle {
    fn tick(&mut self, _: &mut McuIo) {}
}

/// Camera part index of [`circuit`].
pub const CAMERA_PART: usize = 2;

pub fn circuit(format: PictureFormat, headlight: bool) -> Circuit {
    let mut catalog = PartCatalog::default();
    let mut parts = vec![
        ("battery", BATTERY),
        ("computer", COMPUTER),
        ("camera", CAMERA),
    ];
    let mut wires = vec![
        ("battery.+", "computer.5V"),
        ("computer.3V3", "camera.3V3"),
        ("computer.CAM", "camera.CSI"),
    ];
    if headlight {
        parts.push(("headlight", HEADLIGHT));
        wires.push(("battery.+", "headlight.V"));
    }
    let mut assembly = Assembly::default();
    for (name, text) in parts {
        catalog.add_part_ron(name, text).unwrap();
        assembly.parts.push(PartInstance {
            name: name.into(),
            part: if name == "battery" { "cell" } else { name }.into(),
        });
    }
    for (a, b) in wires {
        assembly.wires.push((a.into(), b.into()));
    }
    let (netlist, report) = Netlist::build(&assembly, &catalog);
    let mut circuit = Circuit::new(netlist.unwrap_or_else(|| panic!("{report}")), Idle);
    circuit
        .mount_camera("camera", "rig", Transform::from_xyz(0.0, 0.0, -0.051))
        .unwrap();
    if headlight {
        let at = Transform::from_xyz(0.03, 0.0, -0.051);
        circuit.mount_lamp("headlight", "rig", at).unwrap();
    }
    circuit.set_picture_format(format);
    circuit
}

pub fn abs() -> MaterialSpec {
    MaterialSpec {
        id: "abs".into(),
        density_kg_m3: 1000.0,
        friction: 0.5,
        restitution: 0.0,
        roughness: None,
        source: String::new(),
        ..default()
    }
}

/// The box it sits on. `joint` decides whether it can move.
pub fn rig(pose: Transform, joint: JointDef) -> BodyTree {
    let mut body = BodyDef::new("rig", joint).at(pose);
    body.geoms
        .push(GeomDef::solid("box", Shape::Box(Vec3::splat(0.1)), abs()));
    BodyTree(body)
}
