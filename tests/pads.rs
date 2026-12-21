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

/// How far a 5 cm block of friction 0.5 slides in 2 s down a slope as steep as friction 0.4.
fn slid_m(slope: GeomDef) -> f32 {
    let mut app = headless_app(0);
    let tilt = Quat::from_rotation_z(0.4_f32.atan());
    app.world_mut()
        .spawn((StaticGeom(slope), Transform::from_rotation(tilt)));
    let start = tilt * Vec3::new(0.0, 0.05 + 0.025 + 0.001, 0.0);
    let mut block = BodyDef::new("block", JointDef::Free)
        .at(Transform::from_translation(start).with_rotation(tilt));
    block.geoms.push(GeomDef::new(
        "block",
        Shape::Box(Vec3::splat(0.05)),
        0.2,
        material(0.5),
    ));
    let block = app.world_mut().spawn(BodyTree(block)).id();
    app.finish();
    app.cleanup();
    for _ in 0..120 {
        app.update();
    }
    let place = app.world().get::<Transform>(block).unwrap().translation;
    place.distance(start)
}

fn slope(friction: f32) -> GeomDef {
    GeomDef::new(
        "slope",
        Shape::Box(Vec3::new(1.0, 0.1, 1.0)),
        0.0,
        material(friction),
    )
}

#[test]
fn a_pad_holds_by_its_own_friction() {
    let mut grips = slope(0.3);
    grips.grips = true;
    assert!(slid_m(grips) < 0.005, "the block's higher friction counts");
    let mut pad = slope(0.3);
    pad.pad = Some(Pad {
        patch_radius_m: 0.005,
    });
    assert!(
        slid_m(pad.clone()) > 0.05,
        "the pad's lower friction counts alone"
    );
    pad.material = material(0.6);
    assert!(slid_m(pad) < 0.005);
}

#[test]
fn a_drawer_runs_on_its_slide_to_its_stop() {
    let run = |frictionloss: f32| {
        let mut app = headless_app(0);
        let mut cabinet =
            BodyDef::new("cabinet", JointDef::Fixed).at(Transform::from_xyz(0.0, 1.0, 0.0));
        let drawer = JointDef::Slide {
            axis: Vec3::Y,
            damping: 0.0,
            frictionloss,
            spring_n_per_m: 0.0,
            limits_m: Some((-0.3, 0.0)),
            start_m: 0.0,
        };
        let mut drawer = BodyDef::new("drawer", drawer);
        drawer.geoms.push(GeomDef::new(
            "box",
            Shape::Box(Vec3::splat(0.1)),
            1.0,
            material(0.5),
        ));
        cabinet.children.push(drawer);
        let cabinet = app.world_mut().spawn(BodyTree(cabinet)).id();
        app.finish();
        app.cleanup();
        for _ in 0..60 {
            app.update();
        }
        let physics = app.world().resource::<Physics>();
        assert!(physics.hinge(cabinet, "drawer").is_none());
        physics.slide(cabinet, "drawer").unwrap().0
    };
    // It weighs 9.8 N.
    assert!(run(12.0).abs() < 1e-4, "held by its runners");
    assert!((run(5.0) + 0.3).abs() < 0.002, "stops at its end");
}

#[test]
fn a_catch_holds_a_drawer_shut_until_pulled_harder() {
    // A 1 kg drawer hangs on a slide that opens downwards: gravity pulls it open with 9.8 N.
    let run = |holds: f32| {
        let mut app = headless_app(0);
        let mut cabinet =
            BodyDef::new("cabinet", JointDef::Fixed).at(Transform::from_xyz(0.0, 1.0, 0.0));
        let drawer = JointDef::Slide {
            axis: Vec3::Y,
            damping: 0.0,
            frictionloss: 0.0,
            spring_n_per_m: 0.0,
            limits_m: Some((-0.3, 0.0)),
            start_m: 0.0,
        };
        let mut drawer = BodyDef::new("drawer", drawer);
        drawer.geoms.push(GeomDef::new(
            "box",
            Shape::Box(Vec3::splat(0.1)),
            1.0,
            material(0.5),
        ));
        cabinet.children.push(drawer);
        let catch = Catch {
            body: "drawer".into(),
            holds,
            within: -0.005,
        };
        let cabinet = app
            .world_mut()
            .spawn((BodyTree(cabinet), Catches(vec![catch])))
            .id();
        app.finish();
        app.cleanup();
        for _ in 0..60 {
            app.update();
        }
        let physics = app.world().resource::<Physics>();
        physics.slide(cabinet, "drawer").unwrap().0
    };
    assert!(run(15.0).abs() < 0.005, "held");
    assert!((run(5.0) + 0.3).abs() < 0.002, "pulled open");
}

#[test]
fn a_thing_that_slides_on_a_pad_stops_as_friction_stops_it() {
    // Shoved at 1 cm/s across a pad of friction 0.6, Coulomb stops it after v² / 2μg = 8.5 µm.
    let mut app = headless_app(0);
    let mut floor = slope(0.6);
    floor.pad = Some(Pad {
        patch_radius_m: 0.005,
    });
    app.world_mut()
        .spawn((StaticGeom(floor), Transform::from_xyz(0.0, -0.05, 0.0)));
    let mut block = BodyDef::new("block", JointDef::Free).at(Transform::from_xyz(0.0, 0.0255, 0.0));
    block.geoms.push(GeomDef::new(
        "block",
        Shape::Box(Vec3::splat(0.05)),
        0.2,
        material(0.5),
    ));
    let block = app.world_mut().spawn(BodyTree(block)).id();
    app.finish();
    app.cleanup();
    for _ in 0..15 {
        app.update();
    }
    let start = app.world().get::<Transform>(block).unwrap().translation;
    app.world_mut()
        .resource_mut::<Physics>()
        .shove(block, Vec3::new(0.01, 0.0, 0.0));
    for _ in 0..60 {
        app.update();
    }
    let slid = app.world().get::<Transform>(block).unwrap().translation.x - start.x;
    assert!(slid > 0.0 && slid < 2.5e-5, "{slid}");
}
