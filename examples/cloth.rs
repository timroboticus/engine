//! Garments in a bedroom of boxes: on the floor, on a bed, over a chair and folded on a shelf.
//!
//! `cargo run --release --example cloth -- [--garments N] [--headless SECONDS] [--wind M/S]`

use engine::bevy::prelude::*;
use engine::prelude::*;

fn arg(name: &str) -> Option<f32> {
    std::env::args()
        .skip_while(|a| a != name)
        .nth(1)
        .and_then(|s| s.parse().ok())
}

fn wood() -> MaterialSpec {
    MaterialSpec {
        id: "wood".into(),
        density_kg_m3: 600.0,
        friction: 0.4,
        ..default()
    }
}

fn block(commands: &mut Commands, size: Vec3, at: Vec3, color: Color) {
    commands.spawn((
        StaticGeom(GeomDef::new("block", Shape::Box(size), 0.0, wood()).colored(color)),
        Transform::from_translation(at),
    ));
}

fn room(mut commands: Commands) {
    let floor = Color::srgb(0.55, 0.45, 0.35);
    block(
        &mut commands,
        Vec3::new(6.0, 0.1, 6.0),
        Vec3::new(0.0, -0.05, 0.0),
        floor,
    );
    let bed = Color::srgb(0.85, 0.85, 0.9);
    block(
        &mut commands,
        Vec3::new(1.6, 0.5, 2.0),
        Vec3::new(-1.6, 0.25, 0.0),
        bed,
    );
    let chair = Color::srgb(0.4, 0.25, 0.15);
    block(
        &mut commands,
        Vec3::new(0.45, 0.04, 0.45),
        Vec3::new(1.0, 0.45, -1.2),
        chair,
    );
    block(
        &mut commands,
        Vec3::new(0.45, 0.45, 0.03),
        Vec3::new(1.0, 0.7, -1.43),
        chair,
    );
    block(
        &mut commands,
        Vec3::new(1.0, 0.03, 0.4),
        Vec3::new(1.5, 0.4, 1.6),
        chair,
    );
    let basket = Color::srgb(0.75, 0.65, 0.45);
    let (w, d, h) = (0.42, 0.35, 0.55);
    let at = Vec3::new(0.2, 0.0, 1.4);
    block(
        &mut commands,
        Vec3::new(w, 0.01, d),
        at + Vec3::Y * 0.005,
        basket,
    );
    for side in [-1.0, 1.0] {
        let x = Vec3::new(side * w / 2.0, h / 2.0, 0.0);
        block(&mut commands, Vec3::new(0.01, h, d), at + x, basket);
        let z = Vec3::new(0.0, h / 2.0, side * d / 2.0);
        block(&mut commands, Vec3::new(w, h, 0.01), at + z, basket);
    }
}

fn garments(mut commands: Commands) {
    let count = arg("--garments").unwrap_or(5.0) as usize;
    let places = [
        (GarmentKind::TShirt, Lay::Crumpled, Vec3::new(0.0, 0.0, 0.0)),
        (
            GarmentKind::Blanket,
            Lay::Crumpled,
            Vec3::new(-1.6, 0.5, 0.0),
        ),
        (
            GarmentKind::BathTowel,
            Lay::Hung,
            Vec3::new(1.0, 0.94, -1.43),
        ),
        (
            GarmentKind::Trousers,
            Lay::Folded(2),
            Vec3::new(1.5, 0.415, 1.6),
        ),
        (GarmentKind::Sock, Lay::Crumpled, Vec3::new(0.6, 0.0, 0.3)),
        (
            GarmentKind::Pillowcase,
            Lay::Flat,
            Vec3::new(-1.6, 0.5, -0.7),
        ),
        (
            GarmentKind::HandTowel,
            Lay::Crumpled,
            Vec3::new(-0.4, 0.0, -0.9),
        ),
        (
            GarmentKind::DishTowel,
            Lay::Folded(2),
            Vec3::new(1.2, 0.415, 1.6),
        ),
        (
            GarmentKind::TShirt,
            Lay::Folded(2),
            Vec3::new(1.85, 0.415, 1.6),
        ),
        (GarmentKind::Sock, Lay::Crumpled, Vec3::new(0.7, 0.0, 0.0)),
    ];
    let colors = [
        Color::srgb(0.8, 0.15, 0.15),
        Color::srgb(0.2, 0.35, 0.7),
        Color::srgb(0.95, 0.95, 0.9),
        Color::srgb(0.2, 0.25, 0.4),
        Color::srgb(0.1, 0.1, 0.1),
    ];
    for i in 0..count {
        let (kind, lay, at) = places[i % places.len()];
        let shift = Vec3::new(0.1, 0.0, 0.1) * (i / places.len()) as f32;
        commands.spawn((
            Garment::new(kind)
                .laid(lay)
                .seeded(i as u64)
                .colored(colors[i % colors.len()]),
            Transform::from_translation(at + shift),
        ));
    }
}

fn wind(mut weather: ResMut<Weather>) {
    if let Some(speed) = arg("--wind") {
        weather.wind_mps = Vec3::new(speed, 0.0, 0.0);
    }
}

fn rss_mb() -> (f32, f32) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        status
            .lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1)?.parse::<f32>().ok())
            .unwrap_or(0.0)
            / 1024.0
    };
    (field("VmRSS:"), field("VmHWM:"))
}

/// Processor time of this process so far, all threads, in seconds. Unlike the clock, it doesn't count time
/// that other programs take from it.
fn processor_s() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let fields: Vec<&str> = stat
        .rsplit(')')
        .next()
        .unwrap_or("")
        .split_whitespace()
        .collect();
    // utime and stime, fields 14 and 15 of the line, in clock ticks of 1/100 s.
    let tick = |k: usize| {
        fields
            .get(k)
            .and_then(|f| f.parse::<f64>().ok())
            .unwrap_or(0.0)
    };
    (tick(11) + tick(12)) / 100.0
}

fn main() {
    if let Some(seconds) = arg("--headless") {
        let mut app = headless_app(0);
        app.add_systems(Startup, (room, garments, wind));
        app.finish();
        app.cleanup();
        let start = processor_s();
        app.update();
        let laid = processor_s() - start;
        let start = processor_s();
        let clock = std::time::Instant::now();
        let frames = (seconds * 60.0) as usize;
        for _ in 0..frames {
            app.update();
        }
        let ms = (processor_s() - start) * 1e3 / seconds as f64;
        let clock_ms = clock.elapsed().as_secs_f64() * 1e3 / seconds as f64;
        let world = app.world_mut();
        let asleep = world
            .query::<&ClothShape>()
            .iter(world)
            .filter(|s| s.asleep)
            .count();
        if let Ok(path) = std::env::var("CLOTH_DUMP") {
            let mut out = String::new();
            for shape in world.query::<&ClothShape>().iter(world) {
                let points: Vec<String> = shape
                    .points
                    .iter()
                    .map(|p| format!("[{},{},{}]", p.x, p.y, p.z))
                    .collect();
                let tris: Vec<String> = shape
                    .triangles
                    .iter()
                    .map(|t| format!("[{},{},{}]", t[0], t[1], t[2]))
                    .collect();
                out += &format!(
                    "{{\"points\":[{}],\"triangles\":[{}],\"asleep\":{}}}\n",
                    points.join(","),
                    tris.join(","),
                    shape.asleep
                );
            }
            std::fs::write(path, out).unwrap();
        }
        let (rss, peak) = rss_mb();
        println!(
            "laid down in {laid:.2} s; per simulated second {ms:.1} ms of processor time, {clock_ms:.1} ms on the clock; {asleep} asleep; memory {rss:.0} MB, peak {peak:.0} MB"
        );
        return;
    }
    App::new()
        .add_plugins((DefaultPlugins, SimPlugin { seed: 0 }, ViewerPlugin))
        .add_systems(Startup, (room, garments, wind))
        .run();
}
