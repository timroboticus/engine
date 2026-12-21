//! Processor time per simulated second of dirt on a floor of 4 x 4 m, with a nozzle, a cloth and a
//! plough sliding through it, against the same world without dirt.
//!
//!     cargo run --release --example dirt_cost

use std::time::Instant;

use engine::bevy::prelude::*;
use engine::prelude::*;

fn material(friction: f32) -> MaterialSpec {
    MaterialSpec {
        id: format!("friction {friction}"),
        density_kg_m3: 1000.0,
        friction,
        ..default()
    }
}

fn run(specks: u32, dirt: bool) -> (f64, f64) {
    let mut app = headless_app(0);
    if dirt {
        app.add_plugins(DirtPlugin);
    }
    let floor = GeomDef::new(
        "floor",
        Shape::Box(Vec3::new(4.0, 0.1, 4.0)),
        0.0,
        material(0.05),
    );
    app.world_mut().spawn((
        Floor,
        StaticGeom(floor),
        Transform::from_xyz(0.0, -0.05, 0.0),
    ));
    let mut sleds = Vec::new();
    for (i, x) in [-1.0f32, 0.0, 1.0].into_iter().enumerate() {
        let mut body = BodyDef::new("sled", JointDef::Free).at(Transform::from_xyz(x, 0.0105, 1.5));
        body.geoms.push(GeomDef::new(
            "sled",
            Shape::Box(Vec3::new(0.3, 0.02, 0.1)),
            2.0,
            material(0.05),
        ));
        let mut sled = app.world_mut().spawn(BodyTree(body));
        let below = Transform::from_xyz(0.0, -0.007, 0.0);
        match i {
            0 => sled.insert(Nozzle {
                at: below,
                airflow_m3_s: 0.03,
                width_m: 0.25,
                depth_m: 0.03,
                collected_kg: 0.0,
            }),
            1 => sled.insert(Wiper::new(
                Transform::from_xyz(0.0, -0.01, 0.0),
                0.3,
                0.1,
                0.05,
            )),
            _ => sled.insert(Plough::new(
                Transform::from_xyz(0.0, -0.01, 0.0),
                Vec2::new(0.15, 0.05),
            )),
        };
        sleds.push(sled.id());
    }
    app.finish();
    app.cleanup();
    if dirt {
        let mut world = app.world_mut().resource_mut::<Dirt>();
        let per_kind = specks / 5;
        for kind in 0..5 {
            world.scatter(kind, per_kind, Vec2::splat(-2.0), Vec2::splat(2.0));
        }
    }
    let start = Instant::now();
    app.update();
    let spawn_s = start.elapsed().as_secs_f64();
    for &sled in &sleds {
        app.world_mut()
            .resource_mut::<Physics>()
            .shove(sled, Vec3::new(0.0, 0.0, -1.2));
    }
    let start = Instant::now();
    let seconds = 10;
    for _ in 0..seconds * 60 {
        app.update();
    }
    (spawn_s, start.elapsed().as_secs_f64() / seconds as f64)
}

fn main() {
    let (_, bare) = run(0, false);
    println!("no dirt: {:.2} ms per simulated second", 1e3 * bare);
    for specks in [10_000, 100_000, 1_000_000] {
        let (spawn, per) = run(specks, true);
        println!(
            "{specks} specks: {:.2} ms per simulated second ({:+.2} ms for dirt), spawning took {:.0} ms",
            1e3 * per,
            1e3 * (per - bare),
            1e3 * spawn
        );
    }
}
