//! Bodies, joints, geoms, meshes and heightfields as MuJoCo specifies them.

use super::*;

/// Extra armature, dry friction and damping per hinge body name, from motors coupled to it.
/// What a motor adds to the joint that it turns.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct JointExtra {
    pub armature: f32,
    pub friction: f32,
    pub damping: f32,
    /// A clutch between the motor and the joint, slipping at this torque: the motor then turns a horn of its own.
    pub clutch_nm: Option<f32>,
    /// Play of the gears: the motor turns a horn of its own, which the joint follows within this.
    pub play_rad: Option<f32>,
}

pub(crate) type JointExtras = BTreeMap<String, JointExtra>;

/// The body and joint of a clutch's gear side, beside the body that it turns.
pub(crate) fn horn(body: &str) -> String {
    format!("{body} horn")
}

pub(crate) fn clutch_name(body: &str) -> String {
    format!("{body} clutch")
}

pub(crate) fn play_name(body: &str) -> String {
    format!("{body} play")
}

pub(super) fn add_body(
    parent: &mut MjsBody,
    def: &BodyDef,
    prefix: &str,
    extras: &JointExtras,
    bounce: bool,
) {
    let name = format!("{prefix}{}", def.name);
    let body = parent
        .add_body()
        .with_name(&name)
        .with_pos(vec_to_mj(def.pose.translation))
        .with_quat(quat_to_mj(def.pose.rotation));
    if let Some(inertial) = &def.inertial {
        body.with_mass(f64::from(inertial.mass_kg))
            .with_ipos(vec_to_mj(inertial.center))
            .with_fullinertia(inertia_to_mj(inertial.inertia_kg_m2))
            .with_explicitinertial(true);
    }
    let mut horn_of = None;
    match &def.joint {
        JointDef::Fixed => {}
        JointDef::Free => {
            body.add_joint()
                .with_name(&name)
                .with_type(MjtJoint::mjJNT_FREE);
        }
        JointDef::Hinge {
            axis,
            armature,
            damping,
            frictionloss,
            limits_rad,
            start_rad: _,
        } => {
            let extra = extras.get(&def.name).copied().unwrap_or_default();
            // With a clutch or play, the motor's share goes to a horn of its own on the same axis.
            let (on_joint, on_horn) = match extra.clutch_nm.or(extra.play_rad) {
                Some(_) => (JointExtra::default(), Some(extra)),
                None => (extra, None),
            };
            let joint = body
                .add_joint()
                .with_name(&name)
                .with_type(MjtJoint::mjJNT_HINGE)
                .with_axis(vec_to_mj(*axis))
                .with_armature((armature + on_joint.armature) as f64)
                .with_damping([(damping + on_joint.damping) as f64, 0.0, 0.0])
                .with_frictionloss((frictionloss + on_joint.friction) as f64)
                // MuJoCo's dry friction is a soft constraint that creeps under load. As stiff as it
                // gets, it creeps about 9000 times slower than with the defaults.
                .with_solref_friction([2.0 / PHYSICS_HZ, 1.0])
                .with_solimp_friction([0.9999, 0.9999, 0.001, 0.5, 2.0]);
            if let Some((low, high)) = *limits_rad {
                joint
                    .with_limited(MjtLimited::mjLIMITED_TRUE)
                    .with_range([low as f64, high as f64]);
            }
            horn_of = on_horn.map(|extra| (extra, *axis));
        }
        JointDef::Ball { damping } => {
            body.add_joint()
                .with_name(&name)
                .with_type(MjtJoint::mjJNT_BALL)
                .with_damping([*damping as f64, 0.0, 0.0]);
        }
        JointDef::Slide {
            axis,
            damping,
            frictionloss,
            spring_n_per_m,
            limits_m,
            start_m: _,
        } => {
            let joint = body
                .add_joint()
                .with_name(&name)
                .with_type(MjtJoint::mjJNT_SLIDE)
                .with_axis(vec_to_mj(*axis))
                .with_damping([*damping as f64, 0.0, 0.0])
                .with_stiffness([*spring_n_per_m as f64, 0.0, 0.0])
                .with_frictionloss(*frictionloss as f64)
                .with_solref_friction([2.0 / PHYSICS_HZ, 1.0])
                .with_solimp_friction([0.9999, 0.9999, 0.001, 0.5, 2.0]);
            if let Some((low, high)) = *limits_m {
                joint
                    .with_limited(MjtLimited::mjLIMITED_TRUE)
                    .with_range([low as f64, high as f64]);
            }
        }
    }
    for geom in &def.geoms {
        add_geom(body, &format!("{name}/{}", geom.name), geom, 0, bounce);
    }
    for child in &def.children {
        add_body(body, child, prefix, extras, bounce);
    }
    if let Some((extra, axis)) = horn_of {
        let horn = format!("{prefix}{}", horn(&def.name));
        let horn_body = parent
            .add_body()
            .with_name(&horn)
            .with_pos(vec_to_mj(def.pose.translation))
            .with_quat(quat_to_mj(def.pose.rotation));
        // The horn's own mass is in the body it turns; MuJoCo wants some. A shape that touches nothing carries it,
        // because MuJoCo leaves an explicit inertial out of the XML of a body without shapes.
        horn_body
            .add_geom()
            .with_name(&format!("{horn}/mass"))
            .with_type(MjtGeomBase::mjGEOM_SPHERE)
            .with_size([0.005, 0.0, 0.0])
            .with_mass(1e-4)
            .with_contype(0)
            .with_conaffinity(0)
            .with_group(3);
        horn_body
            .add_joint()
            .with_name(&horn)
            .with_type(MjtJoint::mjJNT_HINGE)
            .with_axis(vec_to_mj(axis))
            .with_armature(extra.armature as f64)
            .with_damping([extra.damping as f64, 0.0, 0.0])
            .with_frictionloss(extra.friction as f64)
            .with_solref_friction([2.0 / PHYSICS_HZ, 1.0])
            .with_solimp_friction([0.9999, 0.9999, 0.001, 0.5, 2.0]);
    }
}

pub(super) fn grips(def: &BodyDef) -> bool {
    has(def, &|g: &GeomDef| g.grips)
}

pub(super) fn has(def: &BodyDef, test: &impl Fn(&GeomDef) -> bool) -> bool {
    def.geoms.iter().any(test) || def.children.iter().any(|c| has(c, test))
}

/// Pairs of shapes with `touches_parent` on a body and on its parent, which MuJoCo would leave out.
pub(super) fn touch_parents(spec: &mut MjSpec, def: &BodyDef, prefix: &str) {
    let marked = |body: &BodyDef| {
        let geoms = body.geoms.iter().filter(|g| g.touches_parent && g.collides);
        geoms
            .filter(|g| !matches!(g.shape, Shape::Mesh(_)))
            .cloned()
            .collect::<Vec<_>>()
    };
    let parents = marked(def);
    for child in &def.children {
        for own in marked(child) {
            for other in &parents {
                let friction = own.material.friction.max(other.material.friction) as f64;
                spec.add_pair()
                    .with_geomname1(&format!("{prefix}{}/{}", child.name, own.name))
                    .with_geomname2(&format!("{prefix}{}/{}", def.name, other.name))
                    .with_condim(3)
                    .with_friction([friction, friction, 0.005, 0.0001, 0.0001])
                    // MuJoCo's default softness scales with the light child's mass: a jaw that a fallen robot lies
                    // on went 2 cm into its stop. Nearly hard, as the engine's dry friction, it gives about 0.3 mm at 1 kN.
                    .with_solref([2.0 / PHYSICS_HZ, 1.0])
                    .with_solimp([0.9999, 0.9999, 0.001, 0.5, 2.0]);
            }
        }
        touch_parents(spec, child, prefix);
    }
}

/// Bodies next to each other don't collide, except in MuJoCo if the first is welded to the world.
pub(super) fn leave_room(spec: &mut MjSpec, root: &BodyDef, welded: &BodyDef, prefix: &str) {
    for child in &welded.children {
        if child.joint == JointDef::Fixed {
            leave_room(spec, root, child, prefix);
        } else {
            exclude_welded(spec, root, &child.name, prefix);
        }
    }
}

pub(super) fn exclude_welded(spec: &mut MjSpec, welded: &BodyDef, moving: &str, prefix: &str) {
    spec.add_exclude()
        .with_bodyname1(&format!("{prefix}{}", welded.name))
        .with_bodyname2(&format!("{prefix}{moving}"));
    for child in &welded.children {
        if child.joint == JointDef::Fixed {
            exclude_welded(spec, child, moving, prefix);
        }
    }
}

/// MuJoCo only does this by itself for trees with motors. Its trees start at the first body that
/// moves.
pub(super) fn keep_awake(spec: &mut MjSpec, def: &BodyDef, prefix: &str) {
    if def.joint == JointDef::Fixed {
        for child in &def.children {
            keep_awake(spec, child, prefix);
        }
    } else if let Some(body) = spec.body_mut(&format!("{prefix}{}", def.name)) {
        body.set_sleep(MjtSleepPolicy::mjSLEEP_NEVER);
    }
}

pub(super) fn add_meshes(spec: &mut MjSpec, known: &mut HashSet<u64>, def: &BodyDef) {
    for geom in &def.geoms {
        add_mesh(spec, known, geom);
    }
    for child in &def.children {
        add_meshes(spec, known, child);
    }
}

pub(super) fn piece_name(mesh: &MeshAsset, piece: usize) -> String {
    format!("mesh/{}/{piece}", mesh.id)
}

pub(super) fn add_mesh(spec: &mut MjSpec, known: &mut HashSet<u64>, geom: &GeomDef) {
    let Shape::Mesh(mesh) = &geom.shape else {
        return;
    };
    if !known.insert(mesh.id) {
        return;
    }
    for (i, hull) in mesh.hulls.iter().enumerate() {
        let corners: Vec<f32> = hull
            .iter()
            .flat_map(|&v| vec_to_mj(v).map(|x| x as f32))
            .collect();
        spec.add_mesh()
            .with_name(&piece_name(mesh, i))
            .set_uservert(&corners);
    }
}

/// Cells along a side of one MuJoCo hfield. A ray tests every cell in the rectangle that it crosses, so a
/// field in one piece made a rover's range sensors cost as much as the rest of it; more pieces cost more
/// in collisions. 16 was the cheapest of 8, 16 and 32.
pub(super) const TILE_CELLS: usize = 16;

/// A heightfield in pieces: the first column and row of each and its points along x and z. Neighbours
/// share their edge.
pub(super) fn tiles(field: &Heightfield) -> Vec<(usize, usize, usize, usize)> {
    let starts = |n: usize| {
        (0..n - 1)
            .step_by(TILE_CELLS)
            .map(move |s| (s, (n - s).min(TILE_CELLS + 1)))
    };
    let rows = starts(field.rows()).collect::<Vec<_>>();
    starts(field.columns())
        .flat_map(|(c, w)| rows.iter().map(move |&(r, h)| (c, r, w, h)))
        .collect()
}

pub(super) fn hfield_name(field: &Heightfield, tile: usize) -> String {
    format!("hfield/{}/{tile}", field.id)
}

/// Lowest and highest point of a tile, and its middle in the field's frame.
pub(super) fn tile_place(
    field: &Heightfield,
    (c, r, w, h): (usize, usize, usize, usize),
) -> (f32, f32, Vec3) {
    let heights = field.heights();
    let points =
        (r..r + h).flat_map(|row| (c..c + w).map(move |column| row * field.columns() + column));
    let (low, high) = points.fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), i| {
        (low.min(heights[i]), high.max(heights[i]))
    });
    let half = field.size() / 2.0;
    let cell = field.cell_m();
    let middle = Vec3::new(
        (c as f32 + (w - 1) as f32 / 2.0) * cell - half.x,
        low,
        (r as f32 + (h - 1) as f32 / 2.0) * cell - half.y,
    );
    (low, high, middle)
}

/// MuJoCo scales heights from 0 to 1 by the third size; its rows run along its y, which is our −z.
pub(super) fn add_hfield(spec: &mut MjSpec, known: &mut HashSet<u64>, geom: &GeomDef) {
    let Shape::Heightfield(field) = &geom.shape else {
        return;
    };
    if !known.insert(field.id) {
        return;
    }
    let heights = field.heights();
    for (i, tile) in tiles(field).into_iter().enumerate() {
        let (c, r, w, h) = tile;
        let (low, high, _) = tile_place(field, tile);
        let range = high - low;
        let data: Vec<f32> = (r..r + h)
            .rev()
            .flat_map(|row| (c..c + w).map(move |column| row * field.columns() + column))
            .map(|i| {
                if range > 0.0 {
                    (heights[i] - low) / range
                } else {
                    0.0
                }
            })
            .collect();
        let half = Vec2::new((w - 1) as f32, (h - 1) as f32) * field.cell_m() / 2.0;
        let size = [half.x, half.y, range.max(1e-6), Heightfield::BASE_M].map(f64::from);
        let hfield = spec.add_hfield();
        hfield.set_name(&hfield_name(field, i)).expect("a new name");
        hfield.set_nrow(h as i32);
        hfield.set_ncol(w as i32);
        hfield.with_size(size);
        hfield.set_userdata(data);
    }
}

/// Sliding, twisting (m) and rolling (m) friction. A pad's counts alone and twists as its patch does.
pub(super) fn friction(geom: &GeomDef, priority: i32) -> ([f64; 3], i32) {
    let mu = geom.material.friction as f64;
    match geom.pad {
        Some(pad) => ([mu, 2.0 / 3.0 * mu * pad.patch_radius_m as f64, 0.0001], 2),
        None => ([mu, 0.005, 0.0001], priority),
    }
}

pub(super) fn add_geom(
    body: &mut MjsBody,
    name: &str,
    geom: &GeomDef,
    priority: i32,
    bounce: bool,
) {
    let (friction, priority) = friction(geom, priority);
    let grips = geom.grips || geom.pad.is_some();
    // Pads keep the contact without bounce.
    let restitution = if grips {
        0.0
    } else {
        geom.material.restitution
    };
    let bounce = bounce.then_some(restitution);
    if let Shape::Mesh(mesh) = &geom.shape {
        // Each piece weighs in proportion to the box around it.
        let sizes: Vec<f32> = mesh
            .hulls
            .iter()
            .map(|hull| {
                let low = hull.iter().copied().reduce(Vec3::min).unwrap_or_default();
                let high = hull.iter().copied().reduce(Vec3::max).unwrap_or_default();
                (high - low).element_product().max(1e-12)
            })
            .collect();
        let total: f32 = sizes.iter().sum();
        for (i, size) in sizes.iter().enumerate() {
            let g = body
                .add_geom()
                .with_name(&format!("{name}/{i}"))
                .with_type(MjtGeomBase::mjGEOM_MESH)
                .with_meshname(&piece_name(mesh, i))
                .with_pos(vec_to_mj(geom.pose.translation))
                .with_quat(quat_to_mj(geom.pose.rotation))
                .with_mass((geom.mass_kg * size / total) as f64)
                .with_friction(friction)
                .with_priority(priority);
            if !geom.collides {
                g.with_contype(0).with_conaffinity(0);
            }
            hard(g, bounce);
            if grips {
                grip(g);
            }
        }
        return;
    }
    if let Shape::Heightfield(field) = &geom.shape {
        for (i, tile) in tiles(field).into_iter().enumerate() {
            let (_, _, middle) = tile_place(field, tile);
            let g = body
                .add_geom()
                .with_name(&format!("{name}/{i}"))
                .with_type(MjtGeomBase::mjGEOM_HFIELD)
                .with_hfieldname(&hfield_name(field, i))
                .with_pos(vec_to_mj(geom.pose.transform_point(middle)))
                .with_quat(quat_to_mj(geom.pose.rotation))
                .with_friction(friction)
                .with_priority(priority);
            hard(g, bounce);
        }
        return;
    }
    let (kind, size) = match geom.shape {
        Shape::Mesh(_) | Shape::Heightfield(_) => unreachable!("handled above"),
        // MuJoCo sizes are half extents in its own (Z-up) local frame.
        Shape::Box(s) => (
            MjtGeomBase::mjGEOM_BOX,
            [s.x as f64 / 2.0, s.z as f64 / 2.0, s.y as f64 / 2.0],
        ),
        Shape::Sphere(r) => (MjtGeomBase::mjGEOM_SPHERE, [r as f64, 0.0, 0.0]),
        Shape::Cylinder { radius, length } => (
            MjtGeomBase::mjGEOM_CYLINDER,
            [radius as f64, length as f64 / 2.0, 0.0],
        ),
    };
    let c = geom.color.to_srgba();
    let g = body
        .add_geom()
        .with_name(name)
        .with_type(kind)
        .with_size(size)
        .with_pos(vec_to_mj(geom.pose.translation))
        .with_quat(quat_to_mj(geom.pose.rotation))
        .with_mass(geom.mass_kg as f64)
        .with_friction(friction)
        .with_priority(priority)
        .with_rgba([c.red, c.green, c.blue, 1.0]);
    if !geom.collides {
        g.with_contype(0).with_conaffinity(0);
    }
    hard(g, bounce);
    if grips {
        grip(g);
    }
    if geom.rolling_m > 0.0 {
        // Its contacts resist twisting and rolling too; MuJoCo takes the larger of two geoms' condim.
        g.with_condim(6)
            .with_friction([friction[0], friction[1], geom.rolling_m as f64]);
    }
}

pub(crate) const HARD_S: f64 = 4.0 / PHYSICS_HZ;

/// MuJoCo's default contact gives with the lighter body's mass: a leg or a door leaf pushed hard went 2–3 cm
/// into furniture, a dropped baseball 3 cm into the floor. Solid things must not pass through each other: a
/// time constant of four steps and nearly full impedance keep it under a millimetre. Two steps, MuJoCo's
/// least, threw a tumbling box up into the air.
///
/// With [`Imperfections::bounce`], stiffness and damping of a material's `restitution` instead, see
/// [`contact`](crate::imperfect::contact).
pub(super) fn hard(geom: &mut MjsGeom, bounce: Option<f32>) {
    let solref = bounce.map_or([HARD_S, 1.0], |e| {
        let (stiffness, damping) = contact(e);
        [-stiffness, -damping]
    });
    geom.with_solref(solref)
        .with_solimp([0.95, 0.99, 0.001, 0.5, 2.0]);
}

pub(super) fn grip(geom: &mut MjsGeom) {
    // Its push, sliding friction both ways, and friction against twisting. With MuJoCo's defaults, a held
    // thing creeps out at 0.2 mm/s. The weight makes these values count, whatever it touches. Friction is a
    // damper toward no slip that acts within the time constant of `hard`: two steps stop a slide, as a real
    // pad does (with the default 20 ms a walking hand let a mug slide down 2.5 mm/s).
    geom.with_condim(4)
        .with_solimp([0.998, 0.998, 0.001, 0.5, 2.0])
        .with_solmix(1e3);
}
