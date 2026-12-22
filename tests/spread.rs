//! Every robot built slightly differently (ADR 0039).

use bevy::prelude::*;
use engine::catalog::{DEFAULT_FRICTION_TOLERANCE, MaterialTolerance};
use engine::prelude::*;
use engine::spread::{draw, shape_draw, vary_body};

const PARTS: [&str; 3] = [
    r#"(id: "pack", name: "pack", manufacturer: "test", datasheet: "-", mass_kg: 0.5,
    size_m: (0.1, 0.04, 0.04), material: "abs", pins: { "+": PowerOut(Battery) },
    model: Battery(series: 2, parallel: 1, cell_capacity_ah: 2.0, cell_internal_resistance_ohm: 0.02,
        cell_cutoff_v: 3.0, max_discharge_a: 20.0, cell_ocv_curve: [(0.0, 3.0), (1.0, 4.2)]))"#,
    r#"(id: "servo", name: "servo", manufacturer: "test", datasheet: "-", mass_kg: 0.05,
    size_m: (0.04, 0.03, 0.02), material: "abs", pins: { "V": PowerIn, "BUS": ServoBus },
    tolerance: (torque_constant: 0.08, source: "test"),
    model: Servo(supply: "V", bus: "BUS", rated_v: 7.4, free_speed_rpm: 50.0, stall_torque_nm: 1.0,
        stall_current_a: 2.0, free_current_a: 0.2, counts_per_rev: 4096.0, inertia_kg_m2: 1e-4))"#,
    r#"(id: "led", name: "led", manufacturer: "test", datasheet: "-", mass_kg: 0.001,
    size_m: (0.005, 0.005, 0.005), material: "abs", model: Passive)"#,
];

fn parts() -> Vec<(String, PartSpec)> {
    let mut catalog = PartCatalog::default();
    for text in PARTS {
        catalog.add_part_ron("part", text).unwrap();
    }
    catalog.parts.into_iter().collect()
}

#[test]
fn tolerances_come_from_the_part_or_its_kind() {
    let parts = parts();
    let servo = parts[2].1.tolerance();
    assert_eq!(servo.torque_constant, 0.08, "from the part");
    assert_eq!(servo.winding_resistance, 0.1, "usual for a servo");
    assert_eq!(parts[1].1.tolerance().capacity_fade, 0.05);
    assert_eq!(parts[0].1.tolerance(), Tolerance::default(), "a led");
}

#[test]
fn the_same_seed_draws_the_same_parts_and_nothing_at_zero() {
    let parts = parts();
    assert_eq!(draw(&parts, 1.0, 7), draw(&parts, 1.0, 7));
    assert_ne!(draw(&parts, 1.0, 7), draw(&parts, 1.0, 8));
    assert!(
        draw(&parts, 0.0, 7)
            .iter()
            .all(|d| *d == PartDraw::default())
    );
}

#[test]
fn draws_stay_within_the_tolerances() {
    let parts = parts();
    for seed in 0..10_000 {
        for ((_, spec), d) in parts.iter().zip(draw(&parts, 1.0, seed)) {
            let t = spec.tolerance();
            let within = |factor: f32, share: f32| (factor - 1.0).abs() <= share + 1e-6;
            assert!(within(d.torque_constant, t.torque_constant));
            assert!(within(d.winding_resistance, t.winding_resistance));
            assert!(within(d.friction, t.friction));
            assert!(within(d.gear_efficiency, t.gear_efficiency));
            assert!(within(d.internal_resistance, t.internal_resistance));
            assert!(d.zero_offset_rad.abs() <= t.zero_offset_rad);
            assert!(d.capacity <= 1.0 && d.capacity >= 1.0 - t.capacity_fade - 1e-6);
        }
    }
}

fn rubber() -> MaterialSpec {
    MaterialSpec {
        id: "rubber".into(),
        density_kg_m3: 1100.0,
        friction: 1.0,
        tolerance: Some(MaterialTolerance {
            friction: (0.8, 1.3),
            density: 0.05,
            source: String::new(),
        }),
        ..default()
    }
}

#[test]
fn shapes_draw_within_their_materials_range() {
    let plain = MaterialSpec {
        friction: 0.5,
        ..default()
    };
    for seed in 0..10_000 {
        let (friction, mass) = shape_draw(&rubber(), "foot/sole", 1.0, seed);
        assert!((0.8..=1.3).contains(&friction), "{friction}");
        assert!((mass - 1.0).abs() <= 0.05 + 1e-6, "{mass}");
        let (friction, _) = shape_draw(&plain, "foot/sole", 1.0, seed);
        assert!((friction - 0.5).abs() <= 0.5 * DEFAULT_FRICTION_TOLERANCE + 1e-6);
    }
    assert_eq!(shape_draw(&rubber(), "a", 0.0, 3), (1.0, 1.0));
    assert_eq!(
        shape_draw(&rubber(), "a", 1.0, 3),
        shape_draw(&rubber(), "a", 1.0, 3)
    );
    assert_ne!(
        shape_draw(&rubber(), "a", 1.0, 3),
        shape_draw(&rubber(), "b", 1.0, 3)
    );
}

fn body() -> BodyDef {
    let mut trunk = BodyDef::new("trunk", JointDef::Free).at(Transform::from_xyz(0.0, 0.2, 0.0));
    trunk.geoms.push(GeomDef::new(
        "trunk shape 0",
        Shape::Box(Vec3::splat(0.1)),
        1.0,
        rubber(),
    ));
    let mut leg = BodyDef::new("leg", JointDef::hinge(Vec3::X));
    leg.inertial = Some(Inertial {
        mass_kg: 0.3,
        center: Vec3::ZERO,
        inertia_kg_m2: Mat3::from_diagonal(Vec3::splat(1e-4)),
    });
    leg.geoms.push(GeomDef::new(
        "leg shape 0",
        Shape::Sphere(0.02),
        0.0,
        rubber(),
    ));
    trunk.children.push(leg);
    trunk
}

#[test]
fn a_body_varies_by_its_shapes_names() {
    let mut zero = body();
    vary_body(&mut zero, 0.0, 1);
    assert_eq!(format!("{zero:?}"), format!("{:?}", body()));
    let mut once = body();
    vary_body(&mut once, 1.0, 1);
    let mut again = body();
    vary_body(&mut again, 1.0, 1);
    assert_eq!(format!("{once:?}"), format!("{again:?}"));
    let sole = &once.geoms[0];
    assert_ne!(sole.material.friction, 1.0);
    assert!((sole.mass_kg - 1.0).abs() <= 0.05 + 1e-6);
    let leg = once.children[0].inertial.unwrap();
    assert!(leg.mass_kg != 0.3 && (leg.mass_kg / 0.3 - 1.0).abs() <= 0.05 + 1e-6);
}

/// The compiled mass of a robot's trunk, with this spread.
fn compiled_mass(spread: Option<f32>) -> f64 {
    let mut app = headless_app(5);
    if let Some(spread) = spread {
        app.insert_resource(Spread {
            amount: spread,
            seed: 5,
        });
    }
    let net = Netlist::build(&Assembly::default(), &PartCatalog::default()).0;
    let circuit = Circuit::new(net.expect("an empty netlist"), ());
    app.world_mut().spawn((BodyTree(body()), circuit));
    app.finish();
    app.cleanup();
    app.update();
    let physics = app.world().resource::<Physics>();
    let model = physics.model().unwrap();
    let trunk = (0..model.ffi().nbody as usize)
        .find(|&b| model.body_mass()[b] > 0.5)
        .unwrap();
    model.body_mass()[trunk]
}

#[test]
fn a_spread_of_zero_compiles_the_same_bits() {
    assert_eq!(
        compiled_mass(None).to_bits(),
        compiled_mass(Some(0.0)).to_bits()
    );
    let varied = compiled_mass(Some(1.0));
    assert!(varied != compiled_mass(None) && (varied - 1.0).abs() <= 0.05 + 1e-6);
}
