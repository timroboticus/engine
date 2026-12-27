//! Processor time of the update in which one more body joins a world of boxes at rest: with the world compiled
//! again, and with a spare body (`SpareBodies`) that the new one takes.
//!
//!     cargo run --release --example spawn_cost

use std::time::Instant;

use engine::bevy::prelude::*;
use engine::prelude::*;

fn material() -> MaterialSpec {
    MaterialSpec {
        id: "cardboard".into(),
        density_kg_m3: 700.0,
        friction: 0.4,
        ..default()
    }
}

fn crate_at(at: Vec3) -> BodyTree {
    let mut body = BodyDef::new("box", JointDef::Free).at(Transform::from_translation(at));
    let shape = Shape::Box(Vec3::splat(0.4));
    body.geoms.push(GeomDef::new("box", shape, 5.0, material()));
    BodyTree(body)
}

fn seconds(app: &mut App, updates: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..updates {
        app.update();
    }
    start.elapsed().as_secs_f64()
}

fn main() {
    for (count, spares) in [
        (100usize, 0),
        (500, 0),
        (2000, 0),
        (100, 8),
        (500, 8),
        (2000, 8),
    ] {
        let mut app = headless_app(0);
        app.insert_resource(SpareBodies(spares));
        let floor = GeomDef::new(
            "floor",
            Shape::Box(Vec3::new(80.0, 0.2, 80.0)),
            0.0,
            material(),
        );
        app.world_mut().spawn((
            Floor,
            StaticGeom(floor),
            Transform::from_xyz(0.0, -0.1, 0.0),
        ));
        app.finish();
        app.cleanup();
        let side = (count as f32).sqrt().ceil() as usize;
        let mut boxes = Vec::new();
        for i in 0..count {
            let at = Vec3::new(
                (i % side) as f32 * 0.6 - 20.0,
                0.2,
                (i / side) as f32 * 0.6 - 20.0,
            );
            boxes.push(app.world_mut().spawn(crate_at(at)).id());
        }
        seconds(&mut app, 180);
        let physics = app.world().resource::<Physics>();
        let asleep = boxes.iter().filter(|&&b| physics.asleep(b)).count();
        let rest = seconds(&mut app, 60);
        app.world_mut().spawn(crate_at(Vec3::new(25.0, 0.2, 0.0)));
        let first = seconds(&mut app, 1);
        let next = seconds(&mut app, 1);
        let later = seconds(&mut app, 60);
        println!(
            "{count:5} boxes ({asleep} asleep), {spares} spares: {:6.1} ms per simulated second at rest; adding one: {:6.1} ms that update, {:6.1} ms \
             the next, {:6.1} ms in the second after",
            rest * 1e3,
            first * 1e3,
            next * 1e3,
            later * 1e3
        );
    }
}
