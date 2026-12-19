//! Cameras and lamps on a robot.

use std::sync::Arc;

use bevy::prelude::*;
use rand_chacha::ChaCha8Rng;

use super::Circuit;
use crate::assembly::InputSource;
use crate::camera::{CameraMount, DepthFormat, Film, PictureFormat};
use crate::catalog::Model;
use crate::light::Lamp;

pub(super) struct LampMount {
    part: usize,
    body: String,
    local: Transform,
    lamp: Lamp,
    /// `None` without a dimming input: always on.
    control: Option<InputSource>,
    active_low: bool,
    link: Option<usize>,
}

impl Circuit {
    /// Places a camera on `body` at `local`: the center of its lens, looking along local −Z. Put
    /// it at the surface of its housing, or it sees the housing from the inside.
    pub fn mount_camera(&mut self, name: &str, body: &str, local: Transform) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::Camera(_)))?;
        let host = *self
            .netlist
            .camera_host
            .get(&part)
            .ok_or_else(|| format!("camera `{name}` is not wired to a computer"))?;
        let Model::Camera(spec) = &self.netlist.parts[part].1.model else {
            unreachable!()
        };
        let mount = CameraMount::new(part, host, body, local, spec);
        self.cameras.push(mount);
        self.state.cameras.insert(part, default());
        Ok(())
    }

    /// Places a lamp on `body` at `local`, shining along local −Z.
    pub fn mount_lamp(&mut self, name: &str, body: &str, local: Transform) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::Lamp { .. }))?;
        let Model::Lamp {
            control,
            active_low,
            lumens,
            color_temperature_k,
            beam_deg,
            radius_m,
            ..
        } = &self.netlist.parts[part].1.model
        else {
            unreachable!()
        };
        let control = control.as_ref().and_then(|pin| {
            let input = self.netlist.driver_inputs.get(&(part, pin.clone()));
            input.cloned()
        });
        self.lamps.push(LampMount {
            part,
            body: body.into(),
            local,
            lamp: Lamp {
                lumens: *lumens,
                color_temperature_k: *color_temperature_k,
                radius_m: *radius_m,
                beam_deg: *beam_deg,
                flicker: None,
            },
            control,
            active_low: *active_low,
            link: None,
        });
        self.state.lamps.insert(part, 0.0);
        Ok(())
    }

    /// What every camera of this robot delivers from now on.
    pub fn set_picture_format(&mut self, format: PictureFormat) {
        for camera in &mut self.cameras {
            camera.format = format;
            camera.stop();
        }
    }

    /// The distances that every depth camera of this robot delivers from now on.
    pub fn set_depth_format(&mut self, format: DepthFormat) {
        for camera in &mut self.cameras {
            camera.depth_format = format;
        }
    }

    /// Whether its cameras take pictures, which they do by default. Without them a world is faster;
    /// depth cameras still measure. Call it before the robot's first update.
    pub fn set_filming(&mut self, on: bool) {
        self.films = on;
    }

    pub(crate) fn has_cameras(&self) -> bool {
        self.films && !self.cameras.is_empty()
    }

    /// `index` gives the place of a body of this robot in the scene that cameras see.
    pub(crate) fn link_optics(&mut self, index: impl Fn(&str) -> Option<usize>) {
        for camera in &mut self.cameras {
            camera.link = index(&camera.body);
        }
        for lamp in &mut self.lamps {
            lamp.link = index(&lamp.body);
        }
    }

    pub(super) fn drive_lamps(&mut self) {
        for lamp in &self.lamps {
            let input = match &lamp.control {
                Some(InputSource::Controller(pin)) => self
                    .outputs
                    .get(pin)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0),
                Some(InputSource::High) => 1.0,
                None => f32::from(!lamp.active_low),
            };
            let level = match lamp.active_low {
                _ if !self.state.powered[lamp.part] => 0.0,
                true => 1.0 - input,
                false => input,
            };
            self.state.lamps.insert(lamp.part, level);
        }
    }

    /// Lamps of this robot that are lit: brightness, body in the scene and pose on it.
    pub(crate) fn lit_lamps(&self) -> impl Iterator<Item = (Lamp, usize, Transform)> + '_ {
        self.lamps.iter().filter_map(|lamp| {
            let level = self.state.lamps[&lamp.part];
            let mut lit = lamp.lamp;
            lit.lumens *= level;
            (level > 0.0).then_some((lit, lamp.link?, lamp.local))
        })
    }

    /// Every lamp of this robot at its present brightness, with the body it is on.
    pub(crate) fn lamps_by_body(&self) -> impl Iterator<Item = (Lamp, &str, Transform)> + '_ {
        self.lamps.iter().map(|lamp| {
            let mut lit = lamp.lamp;
            lit.lumens *= self.state.lamps[&lamp.part];
            (lit, lamp.body.as_str(), lamp.local)
        })
    }

    pub(crate) fn film(
        &mut self,
        now: f64,
        film: &Film,
        robot: Entity,
        lamps: &[(Lamp, usize, Transform)],
        rng: &mut ChaCha8Rng,
    ) {
        for (i, camera) in self.cameras.iter_mut().enumerate() {
            if self.films && self.state.powered[camera.part] && self.state.powered[camera.host] {
                camera.film(now, film, robot, i, lamps, rng);
            } else {
                camera.stop();
            }
        }
        self.receive_pictures(now);
    }

    pub(crate) fn receive_pictures(&mut self, now: f64) {
        for camera in &mut self.cameras {
            if let Some(picture) = camera.received(now) {
                let state = self.state.cameras.entry(camera.part).or_default();
                state.picture = Some(Arc::clone(&picture));
            }
        }
    }
}

/// Current a lamp draws from its supply at full brightness.
pub(super) fn full_lamp_current(model: &Model, pin: &str) -> Option<f32> {
    match model {
        Model::Lamp {
            supply,
            full_current_a,
            ..
        } if supply == pin => Some(*full_current_a),
        _ => None,
    }
}
