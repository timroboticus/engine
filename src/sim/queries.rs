//! What other parts of the engine may ask of the compiled world without touching MuJoCo.

use bevy::prelude::*;

use super::Physics;
use crate::mj::{quat_from_mj, vec_from_mj, vec_to_mj};

/// What a ray met: how far, the body entity (or static geom entity), and whether that can move.
pub(crate) struct Hit {
    pub distance_m: f32,
    pub entity: Entity,
    pub moves: bool,
}

impl Physics {
    /// The first geom straight below `from`, within `max_m`, that collides.
    pub(crate) fn below(&mut self, from: Vec3, max_m: f32) -> Option<Hit> {
        let data = self.data.as_mut()?;
        let (geom, distance) =
            data.ray(&vec_to_mj(from), &[0.0, 0.0, -1.0], None, true, None, None);
        let geom = geom?;
        if distance as f32 > max_m {
            return None;
        }
        let body = data.model().geom_bodyid()[geom] as usize;
        let tree = self.bodies.iter().find(|b| b.1 == body).map(|b| b.0);
        Some(Hit {
            distance_m: distance as f32,
            entity: tree.unwrap_or(self.geom_owner[geom]),
            moves: tree.is_some(),
        })
    }

    /// World pose of a body entity, as simulated now.
    pub(crate) fn pose_of(&self, body: Entity) -> Option<Transform> {
        let data = self.data.as_ref()?;
        let &(_, id) = self.bodies.iter().find(|(e, _)| *e == body)?;
        Some(
            Transform::from_translation(vec_from_mj(&data.xpos()[id]))
                .with_rotation(quat_from_mj(&data.xquat()[id])),
        )
    }

    /// Sum of the pushes (N, along each contact's normal) of everything that touches this body now.
    pub(crate) fn push_on(&self, body: Entity) -> f32 {
        let Some(data) = &self.data else { return 0.0 };
        let Some(&(_, id)) = self.bodies.iter().find(|(e, _)| *e == body) else {
            return 0.0;
        };
        let bodies = data.model().geom_bodyid();
        let mut push = 0.0;
        for (i, contact) in data.contact().iter().enumerate() {
            let [a, b] = contact.geom.map(|g| bodies[g as usize] as usize);
            if a == id || b == id {
                push += data.contact_force(i)[0];
            }
        }
        push as f32
    }
}
