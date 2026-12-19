//! Saves what a camera sees in every kind of light: `cargo run --release --example camera -- DIR`.

#[path = "../tests/parts/mod.rs"]
mod parts;

use engine::bevy::prelude::*;
use engine::prelude::*;

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| ".".into());
    for kind in LightingKind::ALL {
        for headlight in [false, true] {
            if headlight && !matches!(kind, LightingKind::Dark | LightingKind::Dim) {
                continue;
            }
            let picture = photograph(kind, headlight);
            let suffix = if headlight { "-headlight" } else { "" };
            let path = format!("{dir}/{}{suffix}.png", kind.name());
            image::save_buffer(
                &path,
                &picture.rgb,
                picture.width,
                picture.height,
                image::ColorType::Rgb8,
            )
            .expect("writable directory");
            println!("{path}: {:?}", picture.settings);
        }
    }
}

fn photograph(kind: LightingKind, headlight: bool) -> Picture {
    let mut app = headless_app(4);
    app.add_plugins((
        CameraPlugin::default(),
        ArenaPlugin {
            config: ArenaConfig {
                size: 4.0,
                wall_height: 0.2,
                wall_thickness: 0.05,
                obstacle_count: 14,
                obstacle_min_size: 0.1,
                obstacle_max_size: 0.4,
                spawn_clearance: 0.5,
                lighting: Some(LightingConfig {
                    kinds: vec![kind],
                    ..default()
                }),
                ..default()
            },
        },
    ));
    let robot = app
        .world_mut()
        .spawn((
            parts::rig(Transform::from_xyz(0.0, 0.1, 0.0), JointDef::Fixed),
            parts::circuit(PictureFormat::default(), headlight),
        ))
        .id();
    app.finish();
    app.cleanup();
    for _ in 0..30 {
        app.update();
    }
    let circuit = app.world().get::<Circuit>(robot).expect("just spawned");
    let camera = &circuit.state.cameras[&parts::CAMERA_PART];
    (**camera.picture.as_ref().expect("a GPU")).clone()
}
