//! Bodies compiled ahead, so that a simple body can join or leave the world without compiling it again.
//!
//! MuJoCo compiles a world in a time that grows with the square of its bodies: half a second at 2000. A spare is
//! a free body with one small shape that waits far below the world. It is compiled as a shape that can touch,
//! since MuJoCo gives no bounding volume to one that can't, and then told to touch nothing: so MuJoCo leaves it
//! out when it looks for what is near what, which would otherwise take far longer with spares so far away. A tree that is just that, one
//! free body with one box, ball or cylinder, takes a spare over: the tree is compiled alone, which takes
//! microseconds, and what MuJoCo worked out for it is copied onto the spare.

use super::*;

/// How many spare bodies every compiled world has. With 0, the default, a world is the same as without them,
/// bit for bit.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpareBodies(pub usize);

pub(super) fn spare_name(i: usize) -> String {
    format!("spare/{i}")
}

/// Where bodies wait that are not in use: 5 m below the middle of what the world is compiled with. MuJoCo's
/// steps took five times as long with a few bodies waiting a kilometre away from 2000 others.
pub(super) fn waiting_place(trees: &[(Entity, BodyDef)], statics: &Placed<GeomDef>) -> Vec3 {
    let trees = trees.iter().map(|(_, def)| def.pose.translation);
    let places: Vec<Vec3> = trees
        .chain(statics.iter().map(|(_, _, pose)| pose.translation))
        .collect();
    if places.is_empty() {
        return Vec3::NEG_Y * 5.0;
    }
    let middle = places.iter().sum::<Vec3>() / places.len() as f32;
    let lowest = places.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
    middle.with_y(lowest - 5.0)
}

/// Spares lie beside each other: MuJoCo makes a step while it compiles, when they can still touch. 64 in one place took
/// it a second.
pub(super) fn apart(i: usize) -> Vec3 {
    const SIDE: usize = 16;
    let place = UVec3::new(
        (i % SIDE) as u32,
        (i / SIDE / SIDE) as u32,
        (i / SIDE % SIDE) as u32,
    );
    place.as_vec3() * 0.02
}

/// It starts asleep, so it costs what a body at rest does. Gravity is taken off it, so that one that is put
/// back later stays where it waits and falls asleep too. Its shape is fully transparent, which MuJoCo's rays skip.
/// Its center of mass is put off its origin, so that MuJoCo lays out a full inertia for it and not only the
/// diagonal: that layout can't be changed later, and the full one holds any body.
pub(super) fn add_spare(parent: &mut Body, name: &str, at: Vec3) {
    let mut body = parent
        .add_body()
        .name(name)
        .pos(vec_to_mj(at))
        .gravcomp(1.0)
        .mass(0.001)
        .ipos([0.001, 0.0, 0.0])
        .fullinertia([1e-8, 1e-8, 1e-8, 0.0, 0.0, 0.0])
        .explicitinertial(true)
        .sleep(sys::mjSLEEP_INIT);
    body.add_joint().name(name).kind(sys::mjJNT_FREE);
    body.add_geom()
        .name(&format!("{name}/geom"))
        .kind(sys::mjGEOM_BOX)
        .size([0.005; 3])
        .rgba([0.5, 0.5, 0.5, 0.0]);
}

fn alone(build: impl FnOnce(&mut Body)) -> Result<Model, String> {
    let mut spec = Spec::new();
    spec.compiler().degree(false);
    build(&mut spec.world());
    spec.compile()
}

pub(super) fn blank() -> Model {
    alone(|world| add_spare(world, "spare", Vec3::ZERO)).expect("a spare body is ours")
}

/// Whether a tree can sit in a spare body: one free body with one simple shape, and nothing that changes how
/// the whole world is compiled.
pub(super) fn fits(world: &World, tree: Entity) -> bool {
    let Some(BodyTree(def)) = world.get::<BodyTree>(tree) else {
        return false;
    };
    let [geom] = def.geoms.as_slice() else {
        return false;
    };
    def.joint == JointDef::Free
        && def.children.is_empty()
        && !matches!(geom.shape, Shape::Mesh(_) | Shape::Heightfield(_))
        && geom.collides
        && !geom.grips
        && geom.pad.is_none()
        && world.get::<Circuit>(tree).is_none()
        && world.get::<Catches>(tree).is_none()
}

/// MuJoCo wakes a sleeping tree whose speed is not exactly zero.
pub(super) const WAKES: f64 = 1e-12;

/// Whether MuJoCo keeps only the diagonal of the body's inertia: for a shape in the middle of its body and
/// along its axes. The layout of the inertia matrix is compiled for that and can't be changed later, so a body
/// with a full inertia can't sit where a simple one was compiled. A spare is compiled with the full one.
pub(super) fn simple(model: &Model, body: usize) -> bool {
    model.body_simple()[body] == 1
}

/// Lets a body that waits touch nothing.
pub(super) fn retire(model: &mut Model, body: usize) {
    let geom = model.body_geomadr()[body] as usize;
    // SAFETY: a body and a geom that touch nothing are valid.
    unsafe {
        model.body_contype_mut()[body] = 0;
        model.body_conaffinity_mut()[body] = 0;
        model.geom_contype_mut()[geom] = 0;
        model.geom_conaffinity_mut()[geom] = 0;
    }
}

/// What MuJoCo works out for a body, per kind of row, with the numbers in a row. A test compares it with MuJoCo's own
/// list, so that nothing which a new version adds is missed.
macro_rules! copied {
    ($do:ident) => {
        $do!(nbody, body_sameframe: 1, body_pos: 3, body_quat: 4, body_ipos: 3, body_iquat: 4, body_mass: 1,
            body_subtreemass: 1, body_inertia: 3, body_invweight0: 2, body_gravcomp: 1, body_margin: 1,
            body_contype: 1, body_conaffinity: 1);
        $do!(ngeom, geom_type: 1, geom_contype: 1, geom_conaffinity: 1, geom_condim: 1, geom_group: 1,
            geom_priority: 1, geom_sameframe: 1, geom_solref: sys::mjNREF, geom_solimp: sys::mjNIMP, geom_size: 3,
            geom_aabb: 6, geom_rbound: 1, geom_pos: 3, geom_quat: 4, geom_friction: 3, geom_margin: 1, geom_gap: 1,
            geom_fluid: sys::mjNFLUID, geom_rgba: 4);
        $do!(nbvhstatic, bvh_aabb: 6);
        $do!(nv, dof_frictionloss: 1, dof_armature: 1, dof_damping: 1, dof_invweight0: 1, dof_M0: 1, dof_length: 1);
        $do!(nq, qpos0: 1, qpos_spring: 1);
    };
}

/// Makes body `body` of `model` what the only body of `from` is, and puts it where that one starts, or at `at`.
fn fill(
    model: &mut Model,
    data: &mut Data,
    body: usize,
    from: &Model,
    at: Option<Vec3>,
    wake: bool,
) {
    let geom = model.body_geomadr()[body] as usize;
    let joint = model.body_jntadr()[body] as usize;
    let dof = model.body_dofadr()[body] as usize;
    let qpos = model.jnt_qposadr()[joint] as usize;
    let bvh = model.body_bvhadr()[body] as usize;
    let (from_geom, from_bvh) = (
        from.body_geomadr()[1] as usize,
        from.body_bvhadr()[1] as usize,
    );
    assert_eq!(
        (model.body_bvhnum()[body], model.body_geomnum()[body]),
        (1, 1)
    );
    assert_eq!((from.body_bvhnum()[1], from.body_geomnum()[1]), (1, 1));
    // Where the body's rows of a kind start in both, and how many it has.
    let rows = |kind: &str| match kind {
        "nbody" => (body, 1, 1),
        "ngeom" => (geom, from_geom, 1),
        "nbvhstatic" => (bvh, from_bvh, 1),
        "nv" => (dof, 0, 6),
        "nq" => (qpos, 0, 7),
        _ => unreachable!("no other kind is copied"),
    };
    // SAFETY: `body`, its geom, joint and degrees of freedom are in `model`, and body 1 with its own in `from`.
    // Both are one free body with one geom, so every field copied has the same length and meaning in both, and
    // none of them is an index into the model. Nobody else has this copy of `model` yet.
    unsafe {
        let (to, from) = (model.raw_mut(), from.raw());
        macro_rules! copy {
            ($rows:ident, $($field:ident: $n:expr),*) => {$(
                let (at, from_at, run) = rows(stringify!($rows));
                let n = $n as usize;
                std::ptr::copy_nonoverlapping(from.$field.add(from_at * n), to.$field.add(at * n), n * run);
            )*};
        }
        copied!(copy);
        if let Some(at) = at {
            retire(model, body);
            let to = model.raw_mut();
            let at = vec_to_mj(at);
            for field in [
                to.body_pos.add(3 * body),
                to.qpos0.add(qpos),
                to.qpos_spring.add(qpos),
            ] {
                std::ptr::copy_nonoverlapping(at.as_ptr(), field, 3);
            }
        }
    }
    let start = model.qpos0()[qpos..qpos + 7].to_vec();
    data.qpos_mut()[qpos..qpos + 7].copy_from_slice(&start);
    data.qvel_mut()[dof..dof + 6].fill(0.0);
    if wake {
        data.qvel_mut()[dof] = WAKES;
    }
    data.qacc_warmstart_mut()[dof..dof + 6].fill(0.0);
    data.qfrc_applied_mut()[dof..dof + 6].fill(0.0);
    data.xfrc_applied_mut()[body] = [0.0; 6];
}

/// Lets trees that were spawned take spare bodies, and puts the bodies of despawned ones back, if that is all
/// that changed. Otherwise the world has to be compiled.
pub(super) fn adopt(
    world: &mut World,
    trees: &[Entity],
    statics: &[Entity],
    lamps: &[Entity],
    current: &[Entity],
) -> bool {
    let physics = world.resource::<Physics>();
    if physics.spares == 0 || physics.model.is_none() {
        return false;
    }
    let before: HashSet<Entity> = physics.compiled.iter().copied().collect();
    let now: HashSet<Entity> = current.iter().copied().collect();
    let gone: Vec<Entity> = physics
        .compiled
        .iter()
        .copied()
        .filter(|e| !now.contains(e))
        .collect();
    let new: Vec<Entity> = current
        .iter()
        .copied()
        .filter(|e| !before.contains(e))
        .collect();
    // The bodies are kept in the order of the trees, which the cameras rely on: new ones have to come last.
    // An entity can be in more than one list (a lamp that is a static geom too), and then be neither new nor gone.
    let fit = current.len() + gone.len() == physics.compiled.len() + new.len()
        && gone.iter().all(|e| physics.slots.contains_key(e))
        && new.iter().all(|&e| fits(world, e))
        && trees.ends_with(&new);
    if !fit {
        return false;
    }
    let bounce = world.resource::<Imperfections>().bounce;
    // A body that MuJoCo refuses takes no spare: the whole scene is compiled, which reports it.
    let new: Result<Vec<(Entity, BodyDef, Model)>, String> = new
        .into_iter()
        .map(|tree| {
            let def = world.get::<BodyTree>(tree).expect("it fits").0.clone();
            let model = alone(|world| add_body(world, &def, "", &JointExtras::new(), bounce))?;
            Ok((tree, def, model))
        })
        .collect();
    let Ok(new) = new else {
        return false;
    };

    let mut physics = world.resource_mut::<Physics>();
    let physics = &mut *physics;
    let (Some(old), Some(data)) = (&physics.model, &mut physics.data) else {
        return false;
    };
    let mut model = Model::clone(old);
    // The lowest body that fits, so that the same spawns and despawns give the same world. A tree with a
    // diagonal inertia takes a body compiled for one if there is one, and leaves the others to those that need them.
    let leaving = gone.iter().map(|tree| physics.slots[tree]);
    let mut free: Vec<usize> = physics.free.iter().copied().chain(leaving).collect();
    free.sort_unstable();
    let mut taken = Vec::new();
    for (_, _, alone) in &new {
        let like = |body: &usize| simple(&model, *body) == simple(alone, 1);
        let roomy = |body: &usize| !simple(&model, *body);
        let Some(i) = free
            .iter()
            .position(like)
            .or_else(|| free.iter().position(roomy))
        else {
            return false;
        };
        taken.push(free.remove(i));
    }
    let blank = physics.blank.get_or_insert_with(blank);
    for tree in &gone {
        let body = physics.slots.remove(tree).expect("checked above");
        fill(&mut model, data, body, blank, Some(physics.waiting), false);
        physics.shoved.remove(&body);
        physics.geom_owner[model.body_geomadr()[body] as usize] = Entity::PLACEHOLDER;
    }
    physics.free = free.into_iter().rev().collect();
    physics.bodies.retain(|(entity, _)| !gone.contains(entity));
    physics
        .touches
        .retain(|(a, b)| !gone.contains(a) && !gone.contains(b));
    for ((tree, _, alone), body) in new.iter().zip(taken) {
        fill(&mut model, data, body, alone, None, true);
        physics.geom_owner[model.body_geomadr()[body] as usize] = *tree;
        physics.slots.insert(*tree, body);
        physics.bodies.push((*tree, body));
    }
    let model = Arc::new(model);
    data.swap_model(model.clone());
    physics.model = Some(model);
    physics.index();
    physics.compiled = current.to_vec();
    physics.sails = None;
    let filmed = physics.film.scene.is_some();

    for (tree, def, _) in &new {
        dress(world, *tree, *tree, def);
        let bodies = TreeBodies([(def.name.clone(), *tree)].into());
        world.entity_mut(*tree).insert((bodies, def.pose));
    }
    if filmed {
        let (trees, statics) = gather(world, trees, statics);
        let film = film_scene(world, &trees, &statics, lamps);
        world.resource_mut::<Physics>().film.load(film);
    }
    true
}

/// Where trees that sat in a body of the old model were, for the same trees compiled anew: their joints had
/// another name there.
pub(super) fn carry(
    old_model: &Model,
    old: &Data,
    slots: &BTreeMap<Entity, usize>,
    trees: &[(Entity, BodyDef)],
    model: &Model,
    data: &mut Data,
) {
    for (tree, def) in trees {
        let name = format!("{}{}", prefix(*tree), def.name);
        let (Some(&body), Some(joint)) = (slots.get(tree), model.name2id(sys::mjOBJ_JOINT, &name))
        else {
            continue;
        };
        let old_joint = old_model.body_jntadr()[body] as usize;
        let (q, old_q) = (
            model.jnt_qposadr()[joint] as usize,
            old_model.jnt_qposadr()[old_joint] as usize,
        );
        let (v, old_v) = (
            model.jnt_dofadr()[joint] as usize,
            old_model.jnt_dofadr()[old_joint] as usize,
        );
        data.qpos_mut()[q..q + 7].copy_from_slice(&old.qpos()[old_q..old_q + 7]);
        data.qvel_mut()[v..v + 6].copy_from_slice(&old.qvel()[old_v..old_v + 6]);
    }
}

#[cfg(test)]
mod tests {
    use mujoco::MODEL_ARRAYS;

    use super::*;

    #[test]
    fn rays_pass_through_a_spare_that_waits() {
        let mut app = headless_app(0);
        app.insert_resource(SpareBodies(1));
        let slab = GeomDef::new("slab", Shape::Box(Vec3::splat(0.2)), 0.0, default());
        app.world_mut().spawn(StaticGeom(slab));
        app.finish();
        app.cleanup();
        app.update();
        let mut physics = app.world_mut().resource_mut::<Physics>();
        assert_eq!(physics.spares(), 1);
        assert!(physics.below(Vec3::NEG_Y, 100.0).is_none());
    }

    /// The same for every free body with one simple geom and a full inertia, or where it is in the model, or not used
    /// by the engine.
    const LEFT: &str = "
        body_parentid body_rootid body_weldid body_mocapid body_jntnum body_jntadr body_dofnum body_dofadr body_treeid
        body_geomnum body_geomadr body_simple body_user body_plugin body_bvhadr body_bvhnum name_bodyadr B_rownnz B_rowadr
        geom_bodyid geom_dataid geom_matid geom_plugin geom_castshadow geom_surfacevel geom_adhesion geom_user name_geomadr
        dof_bodyid dof_jntid dof_parentid dof_treeid dof_Madr dof_simplenum dof_solref dof_solimp dof_dampingpoly
        M_rownnz M_rowadr D_rownnz D_rowadr D_diag";

    #[test]
    fn what_a_spare_takes_over_is_all_that_mujoco_has() {
        let mut copied = Vec::new();
        macro_rules! list {
            ($rows:ident, $($field:ident: $n:expr),*) => {
                $(copied.push((stringify!($field), stringify!($rows), $n as usize));)*
            };
        }
        copied!(list);
        for field in &copied {
            assert!(MODEL_ARRAYS.contains(field), "MuJoCo has no {field:?}");
        }
        let left: Vec<&str> = LEFT.split_whitespace().collect();
        for (name, rows, _) in MODEL_ARRAYS {
            if ["nbody", "ngeom", "nbvhstatic", "nv", "nq"].contains(rows) {
                let known = left.contains(name) || copied.iter().any(|(field, ..)| field == name);
                assert!(known, "new in MuJoCo: does a spare body need `{name}`?");
            }
        }
    }
}
