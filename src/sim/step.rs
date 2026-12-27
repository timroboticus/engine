//! One fixed step: wind, catches, physics, cameras and transforms.

use super::*;

/// Adds the catches' forces to what else is applied (cloth's pushes, if any this step).
pub(super) fn hold(data: &mut Data, catches: &[(usize, usize, Catch)], added: bool) {
    // Shut and still, the stop holds it: no force, so that the tree may sleep.
    let at: Vec<Option<f32>> = catches
        .iter()
        .map(|(qpos, dof, catch)| {
            let at = data.qpos()[*qpos] as f32;
            let still = data.qvel()[*dof].abs() < 1e-3;
            (!(still && at / catch.within < 0.02)).then_some(at)
        })
        .collect();
    let applied = data.qfrc_applied_mut();
    if !added {
        for (_, dof, _) in catches {
            applied[*dof] = 0.0;
        }
    }
    for ((_, dof, catch), at) in catches.iter().zip(at) {
        if let Some(at) = at {
            applied[*dof] += f64::from(catch.force(at));
        }
    }
}

pub(crate) fn step(world: &mut World) {
    let fixed_dt = world.resource::<Time<Fixed>>().timestep().as_secs_f64();
    let ambient = *world.resource::<AmbientTemperature>();
    let weather = *world.resource::<Weather>();
    let effects = *world.resource::<DamageEffects>();
    let imperfections = *world.resource::<Imperfections>();
    world.resource_scope(|world, mut physics: Mut<Physics>| {
        let physics = &mut *physics;
        physics.forget_touches();
        physics.shoved.clear();
        physics.put_in_place();
        let Some(dt) = physics.data.as_ref().map(|d| d.model().ffi().opt.timestep) else {
            return;
        };
        let steps = (fixed_dt / dt).round().max(1.0) as usize;
        let mut air = world.resource_mut::<Air>();
        air.advance(&weather, fixed_dt as f32);
        let wind = air.wind_mps;
        let windy = wind != Vec3::ZERO;
        physics.catch_wind(world, windy);
        physics.film.haze_per_m = weather.haze_per_m();
        let mut cloth = world.remove_resource::<ClothWorld>().unwrap_or_default();
        if let (Some(model), Some(data)) = (&physics.model, &physics.data) {
            cloth.adopt(world, model, data, dt as f32);
        }
        let catches = physics.catches(world);
        let pushes = physics.take_pushes();
        let mut streams = world.remove_resource::<ImperfectRng>();
        world.resource_scope(|world, mut rng: Mut<SimRng>| {
            let Some(streams) = streams.as_mut() else {
                return;
            };
            let mut circuits = world.query::<(Entity, &mut Circuit, Option<&Radio>)>();
            for (_, mut circuit, _) in circuits.iter_mut(world) {
                circuit.set_air(wind.length(), weather.haze_per_m());
                circuit.set_damage_effects(effects.0);
                circuit.set_imperfections(imperfections);
            }
            for _ in 0..steps {
                let Some(data) = physics.data.as_mut() else {
                    return;
                };
                for (_, mut circuit, radio) in circuits.iter_mut(world) {
                    circuit.before_step(data, radio.copied(), &mut rng.0, streams);
                }
                if windy {
                    for sail in physics.sails.iter().flatten() {
                        sail.push(data, wind);
                    }
                }
                if cloth.active() {
                    cloth.push(data);
                }
                if !catches.is_empty() {
                    hold(data, &catches, cloth.active());
                }
                let applied = pushes.iter().map(|(body, _)| data.xfrc_applied()[*body]);
                let applied: Vec<[f64; 6]> = applied.collect();
                for (body, push) in &pushes {
                    let applied = &mut data.xfrc_applied_mut()[*body];
                    for (applied, push) in applied.iter_mut().zip(push) {
                        *applied += push;
                    }
                }
                data.step();
                for ((body, _), applied) in pushes.iter().zip(applied) {
                    data.xfrc_applied_mut()[*body] = applied;
                }
                if cloth.active() {
                    cloth.step(data, wind, dt as f32);
                }
                for (_, mut circuit, _) in circuits.iter_mut(world) {
                    circuit.after_step(data, ambient, dt as f32);
                }
                if physics.film.scene.is_some() {
                    if cloth.active() && physics.film.wants(data.ffi().time) {
                        physics.film.cloth = Some(cloth.picture());
                    }
                    film(
                        &mut physics.film,
                        data,
                        &physics.bodies,
                        circuits.iter_mut(world),
                        &mut rng.0,
                    );
                }
                physics.record_touches();
            }
            for (tree, mut circuit, _) in circuits.iter_mut(world) {
                circuit.settle_heat(ambient, fixed_dt as f32);
                if let Some(friction) = circuit.health.new_friction() {
                    physics.stiffen(friction);
                }
                if let Some(play) = circuit.new_play() {
                    physics.widen_play(tree, &play);
                }
            }
        });
        if let Some(streams) = streams {
            world.insert_resource(streams);
        }
        cloth.sync(world, &physics.bodies);
        world.insert_resource(cloth);
    });
    sync_transforms(world);
}

/// Remembers how everything moves, and lets cameras take their pictures.
pub(super) fn film<'w>(
    film: &mut Film,
    data: &Data,
    bodies: &[(Entity, usize)],
    circuits: impl Iterator<Item = (Entity, Mut<'w, Circuit>, Option<&'w Radio>)>,
    rng: &mut ChaCha8Rng,
) {
    let now = data.ffi().time;
    if film.wants(now) {
        film.record(
            now,
            bodies.iter().map(|&(_, id)| {
                Pose(
                    vec_from_mj(&data.xpos()[id]),
                    quat_from_mj(&data.xquat()[id]),
                )
            }),
        );
    }
    let mut circuits: Vec<_> = circuits.collect();
    let lamps: Vec<_> = circuits
        .iter()
        .flat_map(|(_, circuit, _)| circuit.lit_lamps())
        .collect();
    for (robot, circuit, _) in &mut circuits {
        circuit.film(now, film, *robot, &lamps, rng);
    }
}

pub(super) fn sync_transforms(world: &mut World) {
    world.resource_scope(|world, physics: Mut<Physics>| {
        let Some(data) = physics.data.as_ref() else {
            return;
        };
        for &(entity, id) in &physics.bodies {
            if let Some(mut transform) = world.get_mut::<Transform>(entity) {
                transform.translation = vec_from_mj(&data.xpos()[id]);
                transform.rotation = quat_from_mj(&data.xquat()[id]);
            }
        }
    });
}
