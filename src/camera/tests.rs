//! Compares pictures with measurements and theory. Needs a GPU; a software one will do.

use std::f32::consts::{PI, TAU};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

use super::control::{ZONES, settle};
use super::scene::{Body, KEYS};
use super::*;
use crate::catalog::{Model, PartCatalog};
use crate::light::{Flicker, Sky};
use crate::mesh::{MeshAsset, Surface, Texture, Triangle, Vertex};
use crate::scene::{Shape, Tiles};

const DAYLIGHT: CameraSettings = CameraSettings {
    exposure_s: 0.01,
    gain: 1.0,
    color_temperature_k: 6500.0,
};

fn spec() -> CameraSpec {
    let mut catalog = PartCatalog::default();
    catalog
        .add_part_ron("camera", include_str!("../../tests/parts/camera.ron"))
        .unwrap();
    let Model::Camera(spec) = catalog.parts["camera"].model.clone() else {
        unreachable!()
    };
    *spec
}

fn wall(size: Vec3, at: Vec3, albedo: f32) -> Prim {
    Prim {
        shape: Shape::Box(size),
        pose: Transform::from_translation(at),
        albedo: Vec3::splat(albedo),
        roughness: None,
        tiles: None,
    }
}

/// Fills the view, one meter in front of the camera.
fn card() -> Prim {
    wall(Vec3::new(50.0, 50.0, 0.1), Vec3::new(0.0, 0.0, -1.05), 0.18)
}

fn lamp(lumens: f32) -> Lamp {
    Lamp {
        lumens,
        color_temperature_k: 6500.0,
        radius_m: 0.05,
        beam_deg: 120.0,
        flicker: None,
    }
}

fn sunny(lux: f32) -> Sky {
    let mut sky = Sky::dark();
    // From the side, so it lights the card at 45 degrees.
    sky.sun_direction = Vec3::new(1.0, 0.0, 1.0).normalize();
    sky.sun_temperature_k = 6500.0;
    sky.sun_lux = lux * 2f32.sqrt();
    sky
}

/// A camera at the origin that looks along −Z, on a body without geoms.
fn shot(
    fixed: Vec<Prim>,
    lamps: Vec<(Lamp, Transform)>,
    sky: Sky,
    settings: CameraSettings,
) -> Shot {
    let mut scene = Scene::new(fixed, &[], lamps, sky);
    scene.bodies.push(Body { prims: Vec::new() });
    let spec = spec();
    Shot {
        robot: Entity::PLACEHOLDER,
        mount: 0,
        scene: Arc::new(scene),
        width: 32,
        height: 18,
        samples: 16,
        body: 0,
        local: Transform::IDENTITY,
        motion: vec![[Pose(Vec3::ZERO, Quat::IDENTITY); KEYS]],
        lamps: Vec::new(),
        end_s: 1.0,
        due_s: 1.0,
        window_s: spec.readout_s + settings.exposure_s,
        settings: Some(settings),
        max_exposure_s: 0.05,
        haze_per_m: 0.0,
        dirt: CLEAN_LENS,
        seed: 7,
        spec: Arc::new(spec),
        cloth: None,
    }
}

/// One for all tests, which take turns: Mesa's software GPU crashes now and then when threads open
/// and close several at once.
fn renderer() -> MutexGuard<'static, Renderer> {
    static SHARED: LazyLock<Mutex<Renderer>> =
        LazyLock::new(|| Mutex::new(Renderer::new().unwrap()));
    SHARED.lock().unwrap_or_else(PoisonError::into_inner)
}

fn zones(shot: &Shot) -> Vec<Vec3> {
    let photo = renderer().render(std::slice::from_ref(shot));
    photo.into_iter().next().unwrap().zones
}

fn center(zones: &[Vec3]) -> Vec3 {
    zones[ZONES.1 / 2 * ZONES.0 + ZONES.0 / 2]
}

#[test]
fn grey_card_reads_what_the_real_sensor_read() {
    let spec = spec();
    let settings = CameraSettings {
        exposure_s: spec.calibration.exposure_s,
        gain: spec.calibration.gain,
        ..DAYLIGHT
    };
    let level = center(&zones(&shot(vec![card()], vec![], sunny(810.0), settings)));
    let ratio = level.dot(spec::LUMA) / spec.calibration.level;
    assert!((ratio - 1.0).abs() < 0.1, "{ratio} of the measured level");
}

#[test]
fn dust_fades_what_is_behind_it_and_glows() {
    let level = |albedo: f32, haze_per_m: f32| {
        let card = wall(
            Vec3::new(50.0, 50.0, 0.1),
            Vec3::new(0.0, 0.0, -1.05),
            albedo,
        );
        let shot = shot(vec![card], vec![], sunny(500.0), DAYLIGHT);
        center(&zones(&Shot { haze_per_m, ..shot })).y
    };
    // Half of the light gets through one meter. The card fills half of what the dust sees, so dust
    // scatters some of its light to the camera as well.
    let haze = 0.693;
    let contrast = (level(0.8, haze) - level(0.0, haze)) / (level(0.8, 0.0) - level(0.0, 0.0));
    let expected = 0.5 + 0.5 * 0.944 / 2.0;
    assert!((contrast / expected - 1.0).abs() < 0.05, "{contrast}");
    let glow = level(0.0, haze) / level(0.18, 0.0);
    let expected = 0.5 * 0.944 * 2f32.sqrt() / (4.0 * 0.18);
    assert!((glow / expected - 1.0).abs() < 0.1, "{glow}");
}

#[test]
fn light_falls_off_with_the_square_of_the_distance() {
    let at = |distance: f32| {
        let pose = Transform::from_xyz(0.0, 0.0, distance - 1.0);
        center(&zones(&shot(
            vec![card()],
            vec![(lamp(1000.0), pose)],
            Sky::dark(),
            DAYLIGHT,
        )))
        .y
    };
    let ratio = at(1.5) / at(3.0);
    assert!((ratio - 4.0).abs() < 0.2, "{ratio}");
}

#[test]
fn a_closed_room_keeps_the_light_it_should() {
    let (side, albedo, lumens) = (4.0, 0.8, 2000.0);
    let room = (0..6)
        .map(|face| {
            let mut out = Vec3::ZERO;
            out[face / 2] = if face % 2 == 0 { 1.0 } else { -1.0 };
            let size = Vec3::splat(side + 0.4) - out.abs() * (side + 0.2);
            wall(size, out * (side / 2.0 + 0.1), albedo)
        })
        .collect();
    // Shines at the wall behind the camera, so it sees only light that bounced.
    let pose = Transform::from_xyz(0.0, 1.0, 0.5).looking_to(Vec3::Z, Vec3::Y);
    let level = center(&zones(&shot(
        room,
        vec![(lamp(lumens), pose)],
        Sky::dark(),
        DAYLIGHT,
    )))
    .y;
    // All walls together receive lumens / (1 − albedo); only the first part isn't spread evenly.
    let bounced_lux = lumens * albedo / (1.0 - albedo) / (6.0 * side * side);
    let per_luminance = (spec().sensitivity() * Vec3::ONE).y * DAYLIGHT.exposure_s;
    let expected = bounced_lux * albedo / PI * per_luminance;
    assert!(
        (level / expected - 1.0).abs() < 0.15,
        "{} of the expected light",
        level / expected
    );
}

#[test]
fn noise_follows_the_calibration() {
    for exposure_s in [0.002, 0.02] {
        let settings = CameraSettings {
            exposure_s,
            gain: 4.0,
            ..DAYLIGHT
        };
        let mut shot = shot(vec![card()], vec![], sunny(500.0), settings);
        let mut spec = spec();
        // Few sensor pixels per pixel, and no shading, to see only the noise.
        spec.sensor_px = (64, 36);
        spec.shading = vec![(0.0, 1.0)];
        shot.spec = Arc::new(spec.clone());
        let green: Vec<f32> = zones(&shot).iter().map(|z| z.y).collect();
        let n = green.len() as f32;
        let mean = green.iter().sum::<f32>() / n;
        let sigma = (green.iter().map(|g| (g - mean).powi(2)).sum::<f32>() / n).sqrt();
        // Two of the four sensor pixels are green.
        let expected = ((spec.noise_slope.powi(2) * mean * 4.0 + (spec.read_noise * 4.0).powi(2))
            / 2.0)
            .sqrt();
        assert!(
            (sigma / expected - 1.0).abs() < 0.12,
            "{sigma} instead of {expected}"
        );
    }
}

#[test]
fn flicker_makes_bands_with_the_timing_of_the_rows() {
    let settings = CameraSettings {
        exposure_s: 0.002,
        gain: 1.0,
        ..DAYLIGHT
    };
    let mut flickering = lamp(5000.0);
    flickering.flicker = Some(Flicker {
        hz: 100.0,
        depth: 0.8,
        phase: 0.5,
    });
    let pose = Transform::from_xyz(0.0, 0.0, 1.0);
    let column = |lamp: Lamp| {
        let zones = zones(&shot(
            vec![card()],
            vec![(lamp, pose)],
            Sky::dark(),
            settings,
        ));
        (0..ZONES.1).map(move |y| zones[y * ZONES.0 + ZONES.0 / 2].y)
    };
    let readout_s = spec().readout_s;
    for (y, (seen, steady)) in column(flickering).zip(column(lamp(5000.0))).enumerate() {
        let read = 1.0 - readout_s * (1.0 - (y as f32 + 0.5) / ZONES.1 as f32);
        let blur = (PI * 0.2).sin() / (PI * 0.2);
        let expected = 1.0 + 0.8 * blur * (TAU * 100.0 * (read - 0.001) + 0.5).sin();
        assert!(
            (seen / steady - expected).abs() < 0.05,
            "row {y}: {} instead of {expected}",
            seen / steady
        );
    }
}

#[test]
fn turning_slants_a_post() {
    let turn = 5.0; // rad/s
    let post = wall(Vec3::new(0.05, 4.0, 0.05), Vec3::new(0.0, 0.0, -2.0), 0.9);
    let mut sky = sunny(2000.0);
    sky.sun_direction = Vec3::Z;
    let settings = CameraSettings {
        exposure_s: 0.001,
        ..DAYLIGHT
    };
    let mut shot = shot(vec![post], vec![], sky, settings);
    (shot.width, shot.height) = (320, 180);
    let window_s = shot.window_s;
    shot.motion[0] = std::array::from_fn(|k| {
        let t = window_s * (k as f32 / (KEYS - 1) as f32 - 1.0);
        Pose(Vec3::ZERO, Quat::from_rotation_y(turn * t))
    });
    let picture = &renderer().render(&[shot])[0].picture;
    let post_at = |row: usize| {
        let row = &picture.rgb[row * 320 * 3..(row + 1) * 320 * 3];
        let light = |x: usize| row[3 * x + 1] as f32;
        let sum: f32 = (0..320).map(light).sum();
        (0..320).map(|x| x as f32 * light(x)).sum::<f32>() / sum
    };
    let moved = post_at(130) - post_at(50);
    let spec = spec();
    let pixels_per_rad = spec.focal_length_mm / spec.sensor_size_mm.0 * 320.0;
    let expected = turn * spec.readout_s * 80.0 / 180.0 * pixels_per_rad;
    assert!(
        (moved - expected).abs() < 1.0,
        "{moved} instead of {expected}"
    );
}

#[test]
fn exposure_adapts_smoothly() {
    let spec = spec();
    let scene = |brightness: f32| vec![Vec3::new(0.4, 1.0, 0.6) * brightness; ZONES.0 * ZONES.1];
    let mut control = AutoControl::default();
    control.start(settle(&spec, 0.05, &scene(0.5)));
    let total = |s: CameraSettings| s.exposure_s * s.gain;
    let before = total(control.next().unwrap());
    let wanted = total(settle(&spec, 0.05, &scene(50.0)));
    let mut totals = Vec::new();
    for _ in 0..60 {
        let used = control.next().unwrap();
        let seen: Vec<Vec3> = scene(50.0)
            .iter()
            .map(|z| (*z * total(used)).min(Vec3::splat(spec.clip_level)))
            .collect();
        control.update(&spec, 0.05, used, &seen);
        totals.push(total(used));
    }
    assert_eq!(
        totals[1], before,
        "a measurement needs two pictures to arrive"
    );
    assert!(totals[3] > 1.5 * wanted, "adapts over several pictures");
    assert!(
        (totals[59] / wanted - 1.0).abs() < 0.1,
        "{totals:?}, wanted {wanted}"
    );
    let settled = &totals[50..];
    assert!(
        settled.iter().all(|t| (t / totals[59] - 1.0).abs() < 0.05),
        "keeps changing: {settled:?}"
    );
}

#[test]
fn a_shot_gives_the_same_picture_in_any_batch() {
    let make = |lumens: f32| {
        let pose = Transform::from_xyz(0.5, 0.5, 0.0);
        let mut shot = shot(
            vec![card(), wall(Vec3::ONE, Vec3::new(1.0, 0.0, -1.5), 0.5)],
            vec![(lamp(lumens), pose)],
            Sky::dark(),
            DAYLIGHT,
        );
        shot.settings = None;
        shot
    };
    let (a, b) = (make(1000.0), make(50.0));
    let renderer = renderer();
    let alone = renderer.render(std::slice::from_ref(&a));
    let batch = renderer.render(&[b, a.clone()]);
    assert_eq!(alone[0].picture, batch[1].picture);
    // With more light to store than there is room for.
    let mut large = make(50.0);
    large.scene = Arc::new(Scene::new(
        vec![wall(Vec3::splat(50.0), Vec3::ZERO, 0.5); 4],
        &[],
        vec![],
        Sky::dark(),
    ));
    large.motion.clear();
    let photos = std::thread::scope(|scope| {
        let others = scope.spawn(|| Renderer::new().unwrap().render(&[large]));
        let again = renderer.render(std::slice::from_ref(&a));
        others.join().unwrap();
        [again, renderer.render(std::slice::from_ref(&a))]
    });
    let elsewhere = Renderer::alone().render(&[a]);
    for photo in photos.iter().chain([&elsewhere]) {
        assert_eq!(alone[0].picture, photo[0].picture);
    }
}

/// A box made of triangles, with the corners also as its convex piece.
fn box_mesh(size: Vec3, color: Color, texture: Option<Arc<Texture>>) -> Arc<MeshAsset> {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for (normal, right) in [
        (Vec3::X, Vec3::NEG_Z),
        (Vec3::NEG_X, Vec3::Z),
        (Vec3::Y, Vec3::X),
        (Vec3::NEG_Y, Vec3::X),
        (Vec3::Z, Vec3::X),
        (Vec3::NEG_Z, Vec3::NEG_X),
    ] {
        let up = normal.cross(right);
        let first = vertices.len() as u32;
        for (x, y) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            vertices.push(Vertex {
                position: (normal * 0.5 + right * x + up * y) * size,
                normal,
                uv: Vec2::new(x + 0.5, 0.5 - y),
            });
        }
        triangles.extend([[0, 1, 2], [0, 2, 3]].map(|t: [u32; 3]| Triangle {
            vertices: t.map(|v| v + first),
            surface: 0,
        }));
    }
    let hull = vertices.iter().map(|v| v.position).collect();
    let surface = Surface {
        color,
        texture,
        roughness: None,
    };
    Arc::new(MeshAsset::new(vertices, triangles, vec![surface], vec![hull]).unwrap())
}

#[test]
fn a_box_of_triangles_looks_like_a_box() {
    let gray = Color::linear_rgb(0.5, 0.5, 0.5);
    let size = Vec3::new(0.8, 0.6, 0.4);
    let pose = Transform::from_xyz(0.1, 0.0, -1.5).with_rotation(Quat::from_rotation_y(0.6));
    let picture = |shape: Shape| {
        let block = Prim {
            shape,
            pose,
            albedo: Vec3::splat(0.5),
            roughness: None,
            tiles: None,
        };
        // Lamps only, since light that bounces is stored differently for the two.
        let at = Transform::from_xyz(0.5, 1.0, 0.5);
        let mut shot = shot(
            vec![block],
            vec![(lamp(20_000.0), at)],
            Sky::dark(),
            DAYLIGHT,
        );
        (shot.width, shot.height) = (64, 36);
        renderer().render(&[shot])[0].picture.rgb.clone()
    };
    let (a, b) = (
        picture(Shape::Box(size)),
        picture(Shape::Mesh(box_mesh(size, gray, None))),
    );
    assert!(a.iter().any(|&v| v > 60), "nothing to see");
    let differ = a
        .iter()
        .zip(&b)
        .filter(|(a, b)| a.abs_diff(**b) > 8)
        .count();
    assert!(
        differ < a.len() / 100,
        "{differ} of {} values differ",
        a.len()
    );
}

#[test]
fn textures_are_upright_and_keep_their_brightness() {
    // White above, 18% grey below.
    let side = Texture::SIDE as usize;
    let rgba = (0..side * side)
        .flat_map(|i| {
            if i < side * side / 2 {
                [255; 4]
            } else {
                [118, 118, 118, 255]
            }
        })
        .collect();
    let texture = Arc::new(Texture::new(rgba).unwrap());
    let size = Vec3::new(50.0, 50.0, 0.1);
    let card = |shape, tiles| Prim {
        shape,
        tiles,
        albedo: Vec3::ONE,
        ..wall(size, Vec3::new(0.0, 0.0, -1.05), 1.0)
    };
    let mesh = Shape::Mesh(box_mesh(size, Color::WHITE, Some(texture.clone())));
    let tiles = Tiles {
        texture,
        side_m: 50.0,
    };
    for prim in [card(mesh, None), card(Shape::Box(size), Some(tiles))] {
        let tiled = prim.tiles.is_some();
        let zones = zones(&shot(vec![prim], vec![], sunny(300.0), DAYLIGHT));
        let (above, below) = (zones[2 * ZONES.0 + 16].y, zones[15 * ZONES.0 + 16].y);
        // The tiles repeat from the middle of the box, so they are the other way up there.
        let ratio = if tiled { below / above } else { above / below };
        assert!(
            (ratio * 0.181 - 1.0).abs() < 0.05,
            "tiled {tiled}: {above} and {below}"
        );
    }
}

#[test]
fn cameras_see_cloth_where_it_is() {
    let red = |at: Option<f32>| {
        let shot = shot(vec![card()], vec![], sunny(810.0), DAYLIGHT);
        let cloth = at.map(|z| {
            let corner = |x: f32, y: f32| Vec3::new(x, y, z);
            Arc::new(vec![crate::cloth::ClothLook {
                points: vec![
                    corner(-1.0, -1.0),
                    corner(1.0, -1.0),
                    corner(1.0, 1.0),
                    corner(-1.0, 1.0),
                ],
                triangles: Arc::new(vec![[0, 1, 2], [0, 2, 3]]),
                albedo: Vec3::new(0.6, 0.02, 0.02),
            }])
        });
        let level = center(&zones(&Shot { cloth, ..shot }));
        level.x / level.y
    };
    // Sensor levels, before white balance: relative to the grey card.
    let grey = red(None);
    let front = red(Some(-0.5)) / grey;
    let behind = red(Some(0.5)) / grey;
    assert!(front > 3.0, "a red cloth in front of the card: {front}");
    assert!((behind - 1.0).abs() < 0.05, "behind the camera: {behind}");
}

#[test]
fn dust_on_the_lens_darkens_and_blurs_only_where_it_lies() {
    let half =
        |x: f32, albedo: f32| wall(Vec3::new(25.0, 50.0, 0.1), Vec3::new(x, 0.0, -1.05), albedo);
    let clean = shot(
        vec![half(-12.5, 0.6), half(12.5, 0.05)],
        vec![],
        sunny(500.0),
        DAYLIGHT,
    );
    let dusty = Shot {
        dirt: [0.5, 0.28, 0.1, 0.8],
        ..clean.clone()
    };
    let (a, b) = (zones(&clean), zones(&dusty));
    let luma = |z: &[Vec3], x: usize, y: usize| z[y * ZONES.0 + x].dot(spec::LUMA);
    let (row, left, right) = (ZONES.1 / 2, ZONES.0 / 2 - 2, ZONES.0 / 2 + 1);
    let contrast = |z: &[Vec3]| (luma(z, left, row) - luma(z, right, row)).abs();
    let sum = |z: &[Vec3]| luma(z, left, row) + luma(z, right, row);
    assert!(
        contrast(&b) < 0.8 * contrast(&a),
        "contrast {} against {}",
        contrast(&b),
        contrast(&a)
    );
    assert!(sum(&b) < sum(&a), "{} against {}", sum(&b), sum(&a));
    let corner = (luma(&b, 0, 0) - luma(&a, 0, 0)).abs();
    assert!(corner <= 0.01 * luma(&a, 0, 0), "{corner} in the corner");
}
