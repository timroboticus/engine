//! Compiling what was spawned into one MuJoCo model, and what cameras see of it.

use super::*;

pub(super) fn in_spawn_order<T: Component>(world: &mut World) -> Vec<Entity> {
    let mut entities: Vec<(SpawnOrder, Entity)> = world
        .query_filtered::<(&SpawnOrder, Entity), With<T>>()
        .iter(world)
        .map(|(order, entity)| (*order, entity))
        .collect();
    entities.sort_unstable();
    entities.into_iter().map(|(_, entity)| entity).collect()
}

pub(super) type Placed<T> = Vec<(Entity, T, Transform)>;

/// The trees and fixed shapes as they are compiled.
pub(super) fn gather(
    world: &World,
    tree_entities: &[Entity],
    static_entities: &[Entity],
) -> (Vec<(Entity, BodyDef)>, Placed<GeomDef>) {
    let spread = world.get_resource::<Spread>().copied().unwrap_or_default();
    let trees: Vec<(Entity, BodyDef)> = tree_entities
        .iter()
        .filter_map(|&e| {
            let mut def = world.get::<BodyTree>(e)?.0.clone();
            if world.get::<Circuit>(e).is_some() {
                vary_body(&mut def, spread.amount, spread.seed);
            }
            Some((e, def))
        })
        .collect();
    let statics: Placed<GeomDef> = static_entities
        .iter()
        .filter_map(|&e| {
            let mut geom = world.get::<StaticGeom>(e)?.0.clone();
            if world.get::<Carpet>(e).is_some() && geom.rolling_m == 0.0 {
                geom.rolling_m = CARPET_ROLLING_M;
            }
            let pose = world.get::<Transform>(e).copied().unwrap_or_default();
            Some((e, geom, pose))
        })
        .collect();
    (trees, statics)
}

/// What MuJoCo compiles, with `spares` spare bodies.
pub(super) fn describe(
    world: &World,
    tree_entities: &[Entity],
    static_entities: &[Entity],
    spares: usize,
) -> (MjSpec, Vec<(Entity, BodyDef)>, Placed<GeomDef>) {
    let (trees, statics) = gather(world, tree_entities, static_entities);

    let physics_hz = world.resource::<Physics>().physics_hz;
    let steps = physics_hz / TIMESTEP_HZ;
    assert!(
        steps >= 1.0 && (steps - steps.round()).abs() < 1e-6,
        "Physics::physics_hz must be a multiple of {TIMESTEP_HZ}, such as 480 or 960, not {physics_hz}"
    );
    let mut spec = MjSpec::new();
    {
        let opt = spec.option_mut();
        opt.timestep = 1.0 / physics_hz;
        opt.integrator = MjtIntegrator::mjINT_IMPLICITFAST as i32;
        opt.cone = MjtCone::mjCONE_ELLIPTIC as i32;
        // Robots never sleep (see `keep_awake`), and alone they are a few percent faster without it.
        let rests = |(e, _): &(Entity, BodyDef)| world.get::<Circuit>(*e).is_none();
        if spares > 0 || trees.iter().any(rests) {
            opt.enableflags |= MjtEnableBit::mjENBL_SLEEP as i32;
            // MuJoCo's 1 mm/s put a ball let go on a 1.5 % slope to sleep before it reached that speed.
            opt.sleep_tolerance = 1e-4;
        }
        // Friction stiffer than the push of a contact, so that a held thing doesn't creep.
        if trees.iter().any(|(_, def)| grips(def)) {
            opt.impratio = 10.0;
        }
        let pad = |g: &GeomDef| g.pad.is_some();
        if trees.iter().any(|(_, def)| has(def, &pad)) || statics.iter().any(|(_, g, _)| pad(g)) {
            opt.impratio = 10.0;
            // Soft friction lets a held thing creep at a tenth of a millimetre per second; this
            // projection after each step removes nearly all of it.
            opt.noslip_iterations = NOSLIP_ITERATIONS;
        }
        // Without it, rolling friction is a damper: a ball on carpet creeps down any slope.
        if statics.iter().any(|(_, g, _)| g.rolling_m > 0.0) {
            opt.noslip_iterations = NOSLIP_ITERATIONS;
        }
    }
    spec.compiler_mut().set_degree(false);
    let mut meshes = HashSet::new();
    for (_, geom, _) in &statics {
        add_mesh(&mut spec, &mut meshes, geom);
        add_hfield(&mut spec, &mut meshes, geom);
    }
    for (_, def) in &trees {
        add_meshes(&mut spec, &mut meshes, def);
    }
    let dusty = world.resource::<Weather>().floor_friction;
    let bounce = world.resource::<Imperfections>().bounce;
    for (entity, geom, pose) in &statics {
        let mut geom = GeomDef {
            pose: *pose * geom.pose,
            ..geom.clone()
        };
        let dusty = dusty.filter(|_| world.get::<Floor>(*entity).is_some());
        geom.material.friction = dusty.unwrap_or(geom.material.friction);
        add_geom(
            spec.world_body_mut(),
            &format!("static/{}/{}", geom.name, entity.to_bits()),
            &geom,
            // Of two surfaces MuJoCo takes the higher friction, unless one has priority.
            i32::from(dusty.is_some()),
            bounce,
        );
    }
    for (entity, def) in &trees {
        let extras = world
            .get::<Circuit>(*entity)
            .map(|c| c.joint_extras())
            .unwrap_or_default();
        add_body(
            spec.world_body_mut(),
            def,
            &prefix(*entity),
            &extras,
            bounce,
        );
        touch_parents(&mut spec, def, &prefix(*entity));
        if def.joint == JointDef::Fixed {
            leave_room(&mut spec, def, def, &prefix(*entity));
        }
        if let Some(circuit) = world.get::<Circuit>(*entity) {
            circuit.add_to_spec(&mut spec, &prefix(*entity));
            keep_awake(&mut spec, def, &prefix(*entity));
        }
    }
    let waiting = waiting_place(&trees, &statics);
    for i in 0..spares {
        add_spare(spec.world_body_mut(), &spare_name(i), waiting);
    }
    (spec, trees, statics)
}

/// The scene as it was spawned, in MuJoCo's XML format, for other programs. Names of a robot's
/// parts start with the bits of its entity and a slash.
pub fn export_mjcf(world: &mut World) -> Result<String, String> {
    let trees = in_spawn_order::<BodyTree>(world);
    let statics = in_spawn_order::<StaticGeom>(world);
    let (mut spec, ..) = describe(world, &trees, &statics, 0);
    spec.compile().map_err(|e| e.to_string())?;
    let mut size = 1 << 20;
    loop {
        match spec.save_xml_string(size) {
            Err(MjEditError::XmlBufferTooSmall { required_size }) => size = required_size + 1,
            other => return other.map_err(|e| e.to_string()),
        }
    }
}

/// [`Physics::penetrations`] of the [`BodyTree`]s and [`StaticGeom`]s in `world` as they were spawned, with
/// their joints where they start, without simulating anything: (geom, geom, depth). For a generator to check
/// what it made in a `World` of its own, where this costs a few milliseconds.
pub fn start_penetrations(world: &mut World, tolerance_m: f64) -> Vec<(String, String, f64)> {
    world.init_resource::<Physics>();
    world.init_resource::<Weather>();
    world.init_resource::<Imperfections>();
    compile(world);
    let mut physics = world.resource_mut::<Physics>();
    let found = physics.penetrations(tolerance_m).into_iter();
    found.map(|(a, b, depth, _)| (a, b, depth)).collect()
}

pub(super) fn compile(world: &mut World) {
    let tree_entities = in_spawn_order::<BodyTree>(world);
    let static_entities = in_spawn_order::<StaticGeom>(world);
    let lamp_entities = in_spawn_order::<Lamp>(world);
    let current = [tree_entities.as_slice(), &static_entities, &lamp_entities].concat();
    if current == world.resource::<Physics>().compiled {
        refresh_sky(world);
        return;
    }
    if adopt(
        world,
        &tree_entities,
        &static_entities,
        &lamp_entities,
        &current,
    ) {
        refresh_sky(world);
        return;
    }
    let spares = world.get_resource::<SpareBodies>().map_or(0, |s| s.0);
    let imperfections = *world.resource::<Imperfections>();
    for mut circuit in world.query::<&mut Circuit>().iter_mut(world) {
        circuit.set_imperfections(imperfections);
    }
    let (mut spec, trees, statics) = describe(world, &tree_entities, &static_entities, spares);
    let mut model = spec
        .compile()
        .unwrap_or_else(|e| panic!("the scene does not compile in MuJoCo: {e}"));
    for i in 0..spares {
        if let Some(body) = model.name_to_id(MjtObjBase::mjOBJ_BODY, &spare_name(i)) {
            retire(&mut model, body);
        }
    }
    let model = Arc::new(model);
    let mut data = MjData::new(model.clone());
    for (entity, def) in &trees {
        let ids = ModelIds {
            model: &model,
            prefix: prefix(*entity),
        };
        bend_joints(&ids, def, &mut data);
    }

    // Keep the motion of everything that was already simulated.
    let mut physics = world.resource_mut::<Physics>();
    if let (Some(old_model), Some(old_data)) = (&physics.model, &physics.data) {
        copy_joint_state(old_model, old_data, &model, &mut data);
        carry(
            old_model,
            old_data,
            &physics.slots,
            &trees,
            &model,
            &mut data,
        );
        unsafe { data.ffi_mut().time = old_data.ffi().time };
    }
    data.forward();
    physics.model = Some(model.clone());
    physics.data = Some(data);
    physics.compiled = current;
    physics.sails = None;
    physics.blown = false;
    physics.shoved.clear();
    physics.dry_friction = model.dof_frictionloss().to_vec();
    physics.spares = spares;
    physics.waiting = waiting_place(&trees, &statics);
    let spare = |i| model.name_to_id(MjtObjBase::mjOBJ_BODY, &spare_name(i));
    physics.free = (0..spares).rev().filter_map(spare).collect();
    physics.slots.clear();

    let mut bodies = Vec::new();
    for (entity, def) in &trees {
        let p = prefix(*entity);
        let mut map = world
            .get::<TreeBodies>(*entity)
            .cloned()
            .unwrap_or_default();
        register_bodies(world, &model, *entity, def, &p, true, &mut map, &mut bodies);
        world.entity_mut(*entity).insert(map);
        let ids = ModelIds {
            model: &model,
            prefix: p,
        };
        if let Some(mut circuit) = world.get_mut::<Circuit>(*entity) {
            let own: HashSet<usize> = all_names(def).iter().filter_map(|n| ids.body(n)).collect();
            circuit.link(&ids, own, def);
        }
    }
    for (entity, geom, _) in &statics {
        if world.get::<ShapeVisual>(*entity).is_none() {
            world.entity_mut(*entity).insert(ShapeVisual::of(geom));
        }
    }
    // Static geoms are compiled first, in order; the rest belong to trees.
    let mut geom_owner: Vec<Entity> = statics
        .iter()
        .flat_map(|(e, geom, _)| std::iter::repeat_n(*e, pieces(geom)))
        .collect();
    for (entity, def) in &trees {
        let horns = world.get::<Circuit>(*entity).map_or(0, |c| {
            let extras = c.joint_extras();
            let names = all_names(def);
            names
                .iter()
                .filter(|n| {
                    let horned = |e: &JointExtra| e.clutch_nm.or(e.play_rad).is_some();
                    extras.get(*n).is_some_and(horned)
                })
                .count()
        });
        geom_owner.extend(std::iter::repeat_n(*entity, geom_count(def) + horns));
    }
    geom_owner.extend(std::iter::repeat_n(Entity::PLACEHOLDER, spares));
    assert_eq!(geom_owner.len(), model.ffi().ngeom as usize);
    if spares > 0 {
        let fitting = trees.iter().filter(|(tree, _)| fits(world, *tree));
        let slots = fitting.filter_map(|(tree, def)| {
            let name = format!("{}{}", prefix(*tree), def.name);
            let body = model.name_to_id(MjtObjBase::mjOBJ_BODY, &name)?;
            simple(&model, body).then_some((*tree, body))
        });
        let slots = slots.collect();
        world.resource_mut::<Physics>().slots = slots;
    }
    let film = film_scene(world, &trees, &statics, &lamp_entities);
    let mut physics = world.resource_mut::<Physics>();
    physics.film.load(film);
    physics.bodies = bodies;
    physics.index();
    physics.geom_owner = geom_owner;
    sync_transforms(world);
}

/// What cameras see. `None` in worlds without one, which then cost nothing extra.
pub(super) fn film_scene(
    world: &mut World,
    trees: &[(Entity, BodyDef)],
    statics: &[(Entity, GeomDef, Transform)],
    lamps: &[Entity],
) -> Option<Scene> {
    let bodies: Vec<(Entity, String)> = trees
        .iter()
        .flat_map(|(tree, def)| all_names(def).into_iter().map(|name| (*tree, name)))
        .collect();
    let mut any = false;
    for (tree, mut circuit) in world.query::<(Entity, &mut Circuit)>().iter_mut(world) {
        if circuit.has_cameras() {
            any = true;
        }
        circuit.link_optics(|name| {
            bodies
                .iter()
                .position(|(owner, body)| *owner == tree && body == name)
        });
    }
    if !any {
        return None;
    }
    let fixed = statics
        .iter()
        .map(|(_, geom, pose)| Prim::new(geom, *pose * geom.pose))
        .collect();
    let lamps = lamps
        .iter()
        .filter_map(|&e| {
            let pose = world.get::<Transform>(e).copied().unwrap_or_default();
            Some((*world.get::<Lamp>(e)?, pose))
        })
        .collect();
    Some(Scene::new(
        fixed,
        trees,
        lamps,
        world.resource::<Sky>().clone(),
    ))
}

pub(super) fn refresh_sky(world: &mut World) {
    if !world.is_resource_changed::<Sky>() {
        return;
    }
    let sky = world.resource::<Sky>().clone();
    let film = &mut world.resource_mut::<Physics>().film;
    if let Some(scene) = &film.scene
        && scene.sky != sky
    {
        let changed = scene.with_sky(sky);
        film.scene = Some(Arc::new(changed));
    }
}

/// MuJoCo geoms that a geom becomes.
pub(super) fn pieces(geom: &GeomDef) -> usize {
    match &geom.shape {
        Shape::Mesh(mesh) => mesh.hulls.len(),
        Shape::Heightfield(field) => tiles(field).len(),
        _ => 1,
    }
}

pub(super) fn geom_count(def: &BodyDef) -> usize {
    def.geoms.iter().map(pieces).sum::<usize>() + def.children.iter().map(geom_count).sum::<usize>()
}

pub(super) fn all_names(def: &BodyDef) -> Vec<String> {
    let mut names = vec![def.name.clone()];
    for c in &def.children {
        names.extend(all_names(c));
    }
    names
}

#[allow(clippy::too_many_arguments)]
pub(super) fn register_bodies(
    world: &mut World,
    model: &MjModel,
    tree: Entity,
    def: &BodyDef,
    prefix: &str,
    is_root: bool,
    map: &mut TreeBodies,
    bodies: &mut Vec<(Entity, usize)>,
) {
    let id = model
        .name_to_id(MjtObjBase::mjOBJ_BODY, &format!("{prefix}{}", def.name))
        .expect("compiled body");
    let entity = match map.0.get(&def.name) {
        Some(&e) => e,
        None => {
            let e = if is_root {
                tree
            } else {
                world.spawn(Name::new(def.name.clone())).id()
            };
            dress(world, tree, e, def);
            map.0.insert(def.name.clone(), e);
            e
        }
    };
    bodies.push((entity, id));
    for child in &def.children {
        register_bodies(world, model, tree, child, prefix, false, map, bodies);
    }
}

/// Marks an entity as a body of a tree, and gives it its looks.
pub(super) fn dress(world: &mut World, tree: Entity, body: Entity, def: &BodyDef) {
    world.entity_mut(body).insert(SimBody {
        tree,
        name: def.name.clone(),
    });
    for geom in def.geoms.iter().filter(|g| !g.hidden) {
        world.spawn((
            Name::new(geom.name.clone()),
            ChildOf(body),
            geom.pose,
            ShapeVisual::of(geom),
        ));
    }
}

/// Puts hinges and slides where they start.
pub(super) fn bend_joints(ids: &ModelIds, def: &BodyDef, data: &mut Data) {
    let start = match def.joint {
        JointDef::Hinge { start_rad, .. } => Some(start_rad),
        JointDef::Slide { start_m, .. } => Some(start_m),
        _ => None,
    };
    if let Some(start) = start {
        for name in [def.name.clone(), horn(&def.name)] {
            if let Some(joint) = ids.joint_of(&name) {
                data.qpos_mut()[ids.model.jnt_qposadr()[joint] as usize] = f64::from(start);
            }
        }
    }
    for child in &def.children {
        bend_joints(ids, child, data);
    }
}

pub(super) fn copy_joint_state(old_model: &MjModel, old: &Data, model: &MjModel, data: &mut Data) {
    let njnt = model.ffi().njnt as usize;
    for j in 0..njnt {
        let Some(name) = model.id_to_name(MjtObjBase::mjOBJ_JOINT, j) else {
            continue;
        };
        // A spare starts where it waits, whatever sat in it.
        if name.starts_with("spare/") {
            continue;
        }
        let Some(old_j) = old_model.name_to_id(MjtObjBase::mjOBJ_JOINT, name) else {
            continue;
        };
        let (nq, nv) = match model.jnt_type()[j] {
            MjtJoint::mjJNT_FREE => (7, 6),
            MjtJoint::mjJNT_BALL => (4, 3),
            _ => (1, 1),
        };
        let (q, oq) = (
            model.jnt_qposadr()[j] as usize,
            old_model.jnt_qposadr()[old_j] as usize,
        );
        let (v, ov) = (
            model.jnt_dofadr()[j] as usize,
            old_model.jnt_dofadr()[old_j] as usize,
        );
        data.qpos_mut()[q..q + nq].copy_from_slice(&old.qpos()[oq..oq + nq]);
        data.qvel_mut()[v..v + nv].copy_from_slice(&old.qvel()[ov..ov + nv]);
    }
}
