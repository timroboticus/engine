//! Rectangles on the floor (x, z), turned about +Y: footprints of blocks, furniture and things.

use bevy::prelude::*;

/// Turns a vector of a footprint's own frame (x along its width, z out of its front) into the
/// world's, as a rotation by `yaw` about +Y does.
pub fn turn(yaw: f32, v: Vec2) -> Vec2 {
    let (sin, cos) = yaw.sin_cos();
    Vec2::new(cos * v.x + sin * v.y, cos * v.y - sin * v.x)
}

/// The inverse of [`turn`].
pub fn unturn(yaw: f32, v: Vec2) -> Vec2 {
    turn(-yaw, v)
}

/// The yaw of a footprint whose front looks along `front`.
pub fn yaw_of(front: Vec2) -> f32 {
    front.x.atan2(front.y)
}

/// A rectangle on the floor, turned by `yaw`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub at: Vec2,
    pub yaw: f32,
    /// Half its width and depth.
    pub half: Vec2,
}

impl Rect {
    pub fn new(at: Vec2, yaw: f32, half: Vec2) -> Self {
        Self { at, yaw, half }
    }

    pub fn corners(&self) -> [Vec2; 4] {
        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .map(|(x, z)| self.at + turn(self.yaw, self.half * Vec2::new(x, z)))
    }

    /// In its own frame.
    pub fn local(&self, point: Vec2) -> Vec2 {
        unturn(self.yaw, point - self.at)
    }

    /// From its own frame.
    pub fn world(&self, local: Vec2) -> Vec2 {
        self.at + turn(self.yaw, local)
    }

    /// Distance from a point to the rectangle, 0 inside.
    pub fn distance(&self, point: Vec2) -> f32 {
        (self.local(point).abs() - self.half)
            .max(Vec2::ZERO)
            .length()
    }

    /// How far inside a point is: negative outside.
    pub fn depth(&self, point: Vec2) -> f32 {
        (self.half - self.local(point).abs()).min_element()
    }

    pub fn contains(&self, point: Vec2) -> bool {
        self.depth(point) >= 0.0
    }

    pub fn grown(&self, by: f32) -> Self {
        Self {
            half: self.half + by,
            ..*self
        }
    }

    pub fn area(&self) -> f32 {
        4.0 * self.half.x * self.half.y
    }

    /// Whether the two come closer than `gap`, along the directions of their sides. A negative
    /// `gap` asks whether they are inside each other by more than its size.
    pub fn meets(&self, other: &Self, gap: f32) -> bool {
        let (a, b) = (self.corners(), other.corners());
        [self.yaw, other.yaw].iter().all(|yaw| {
            let (sin, cos) = yaw.sin_cos();
            [Vec2::new(cos, -sin), Vec2::new(sin, cos)]
                .iter()
                .all(|&axis| {
                    let range = |c: [Vec2; 4]| {
                        let along = c.map(|v| v.dot(axis));
                        let low = along.into_iter().fold(f32::INFINITY, f32::min);
                        (low, along.into_iter().fold(f32::NEG_INFINITY, f32::max))
                    };
                    let ((a0, a1), (b0, b1)) = (range(a), range(b));
                    a0 < b1 + gap && b0 < a1 + gap
                })
        })
    }

    /// A strip of `depth` in front of it (its +z side), as wide as it is.
    pub fn front(&self, depth: f32) -> Self {
        let at = self.world(Vec2::new(0.0, self.half.y + depth / 2.0));
        Self::new(at, self.yaw, Vec2::new(self.half.x, depth / 2.0))
    }

    /// Points spread over it, `step` apart, for checks by sampling.
    pub fn samples(&self, step: f32) -> Vec<Vec2> {
        let n = (2.0 * self.half / step).ceil().max(Vec2::ONE).as_uvec2();
        let mut points = Vec::new();
        for i in 0..=n.x {
            for j in 0..=n.y {
                let f = Vec2::new(i as f32 / n.x as f32, j as f32 / n.y as f32);
                points.push(self.world((f * 2.0 - 1.0) * self.half));
            }
        }
        points
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_4;

    #[test]
    fn turn_and_unturn_are_inverse() {
        let v = Vec2::new(0.3, -1.2);
        assert!(unturn(0.7, turn(0.7, v)).abs_diff_eq(v, 1e-6));
        assert!(turn(FRAC_PI_4 * 2.0, Vec2::Y).abs_diff_eq(Vec2::X, 1e-6));
        assert!((yaw_of(turn(0.4, Vec2::Y)) - 0.4).abs() < 1e-6);
    }

    #[test]
    fn distance_and_depth() {
        let r = Rect::new(Vec2::new(1.0, 0.0), 0.0, Vec2::new(0.5, 0.25));
        assert_eq!(r.distance(Vec2::new(1.2, 0.1)), 0.0);
        assert!((r.distance(Vec2::new(2.5, 0.0)) - 1.0).abs() < 1e-6);
        assert!((r.depth(Vec2::new(1.0, 0.0)) - 0.25).abs() < 1e-6);
        assert!(!r.contains(Vec2::new(1.0, 0.3)));
        assert_eq!(r.corners()[2], Vec2::new(1.5, 0.25));
    }

    #[test]
    fn turned_rects_meet_only_when_close() {
        let square = |x: f32, yaw: f32| Rect::new(Vec2::new(x, 0.0), yaw, Vec2::splat(0.5));
        assert!(square(0.0, 0.0).meets(&square(0.9, 0.0), 0.0));
        assert!(!square(0.0, 0.0).meets(&square(1.1, 0.0), 0.0));
        assert!(square(0.0, 0.0).meets(&square(1.1, 0.0), 0.2));
        // A diamond reaches 0.71 m from its middle.
        assert!(square(0.0, 0.0).meets(&square(1.15, FRAC_PI_4), 0.0));
        assert!(!square(0.0, 0.0).meets(&square(1.25, FRAC_PI_4), 0.0));
        assert!(!square(0.0, 0.0).meets(&square(0.9, 0.0), -0.2));
    }

    #[test]
    fn front_lies_before_it() {
        let r = Rect::new(Vec2::ZERO, 0.0, Vec2::new(0.5, 0.25));
        let f = r.front(0.4);
        assert!(f.at.abs_diff_eq(Vec2::new(0.0, 0.45), 1e-6));
        assert!(!f.meets(&r, -0.001));
        assert_eq!(r.samples(0.5).len(), 3 * 2);
    }
}
