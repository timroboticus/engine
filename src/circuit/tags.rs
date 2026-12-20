//! Printed square tags, such as AprilTags, that a camera reads.

use std::collections::{HashSet, VecDeque};

use bevy::prelude::*;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

use super::Circuit;
use super::sensors::{SampleClock, cast};
use crate::sim::Data;

/// A tag that stays where it is, facing along +Z of its pose.
#[derive(Clone, Debug, PartialEq)]
pub struct Tag {
    pub id: u32,
    /// Side of its black square.
    pub size_m: f32,
    pub pose: Transform,
}

/// How the computer looks for tags in the pictures of its cameras.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TagFormat {
    /// Width of the pictures that it searches.
    pub width_px: u32,
    pub rate_hz: f32,
    pub exposure_s: f32,
    /// It reads a tag whose side is at least this long in the picture.
    pub min_size_px: f32,
    /// Standard deviation of where it finds the edges.
    pub noise_px: f32,
    /// Beside the camera's own delay.
    pub delay_s: f32,
}

impl Default for TagFormat {
    fn default() -> Self {
        Self {
            width_px: 1280,
            rate_hz: 10.0,
            exposure_s: 0.01,
            min_size_px: 25.0,
            noise_px: 0.5,
            delay_s: 0.03,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TagSeen {
    pub id: u32,
    /// From the lens: x to the right, y up, z behind it.
    pub position_m: Vec3,
}

/// The tags in one picture, which may be none.
#[derive(Clone, Debug, PartialEq)]
pub struct TagPicture {
    pub seen: Vec<TagSeen>,
    pub taken_s: f32,
}

/// Cells along a tag's side, with its black border. Blur by more than one makes it unreadable.
const CELLS: f32 = 8.0;

#[derive(Default)]
pub(super) struct TagReader {
    tags: Vec<Tag>,
    format: TagFormat,
    clock: SampleClock,
    /// Per camera.
    before: Vec<Option<(f32, Transform)>>,
    on_the_way: Vec<VecDeque<TagPicture>>,
}

impl Circuit {
    /// From now on every camera of this robot looks for these tags. It is worked out from where they
    /// are, not from pictures, so it needs no GPU.
    pub fn look_for_tags(&mut self, tags: Vec<Tag>, format: TagFormat) {
        self.tags = TagReader {
            tags,
            format,
            ..default()
        };
    }

    pub(super) fn read_tags(&mut self, data: &mut Data, rng: &mut ChaCha8Rng) {
        let reader = &mut self.tags;
        if reader.tags.is_empty() {
            return;
        }
        let now = self.state.time_s;
        let due = reader.clock.due(now, reader.format.rate_hz);
        reader.before.resize(self.cameras.len(), None);
        reader.on_the_way.resize(self.cameras.len(), default());
        for (i, (camera, body)) in self
            .cameras
            .iter()
            .zip(&self.links.camera_bodies)
            .enumerate()
        {
            let Some(body) = *body else { continue };
            let state = self.state.cameras.entry(camera.part).or_default();
            let on_the_way = &mut reader.on_the_way[i];
            if !self.state.powered[camera.part] || !self.state.powered[camera.host] {
                on_the_way.clear();
                reader.before[i] = None;
                state.tags = None;
                continue;
            }
            let pose = Self::body_pose(data, body) * camera.local;
            // The camera as it was one step ago says how fast the tag crosses the picture.
            let before = reader.before[i].replace((now, pose));
            if due {
                let seen = reader.tags.iter().filter_map(|tag| {
                    let found = reader.format.find(tag, pose, before, now, &camera.spec)?;
                    let offset = tag.pose.translation - pose.translation;
                    let away = offset.length();
                    // The surface that the tag is on doesn't hide it.
                    let hidden = cast(
                        data,
                        pose.translation,
                        offset / away,
                        away - 0.01,
                        body,
                        &HashSet::new(),
                    );
                    hidden.is_none().then(|| TagSeen {
                        id: tag.id,
                        position_m: reader.format.blurred(found, tag.size_m, &camera.spec, rng),
                    })
                });
                on_the_way.push_back(TagPicture {
                    seen: seen.collect(),
                    taken_s: now,
                });
            }
            let delay_s = camera.spec.delay_s + reader.format.delay_s;
            while on_the_way
                .front()
                .is_some_and(|p| p.taken_s + delay_s <= now)
            {
                state.tags = on_the_way.pop_front();
            }
        }
    }
}

impl TagFormat {
    /// Pixels per unit of the picture's plane at 1 m.
    fn focal_px(&self, spec: &crate::camera::CameraSpec) -> f32 {
        self.width_px as f32 / (2.0 * (spec.fov_deg.0.to_radians() / 2.0).tan())
    }

    /// Where the tag is, seen from the camera, if it is large, sharp and whole in the picture.
    fn find(
        &self,
        tag: &Tag,
        camera: Transform,
        before: Option<(f32, Transform)>,
        now: f32,
        spec: &crate::camera::CameraSpec,
    ) -> Option<Vec3> {
        let from = |camera: Transform| {
            camera.rotation.inverse() * (tag.pose.translation - camera.translation)
        };
        let at = from(camera);
        let deep = -at.z;
        if deep < 0.05 {
            return None;
        }
        let half = tag.size_m / 2.0;
        let (wide, high) = (spec.fov_deg.0, spec.fov_deg.1);
        let edge = |fov: f32| (fov.to_radians() / 2.0).tan() * deep;
        if at.x.abs() + half > edge(wide) || at.y.abs() + half > edge(high) {
            return None;
        }
        let facing = (tag.pose.rotation * Vec3::Z).dot(-(camera.rotation * at).normalize());
        let side_px = self.focal_px(spec) * tag.size_m / deep;
        // Seen at an angle, it gets narrower.
        if side_px * facing < self.min_size_px {
            return None;
        }
        if let Some((then, camera)) = before
            && now > then
        {
            let old = from(camera);
            let moved = (at.xy() / deep - old.xy() / -old.z).length() * self.focal_px(spec);
            if moved / (now - then) * self.exposure_s > side_px * facing / CELLS {
                return None;
            }
        }
        Some(at)
    }

    fn blurred(
        &self,
        at: Vec3,
        size_m: f32,
        spec: &crate::camera::CameraSpec,
        rng: &mut ChaCha8Rng,
    ) -> Vec3 {
        let focal = self.focal_px(spec);
        let mut noise = || rng.sample::<f32, _>(StandardNormal) * self.noise_px;
        let deep = -at.z;
        // Its distance comes from its size in the picture, so that gets worse with the square.
        let measured = deep * (1.0 + noise() * deep / (focal * size_m));
        let (x, y) = (at.x / deep + noise() / focal, at.y / deep + noise() / focal);
        Vec3::new(x, y, -1.0) * measured
    }
}
