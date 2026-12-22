//! Uneven ground: a heightfield of hills, slopes, rough patches and ramps, with curbs and gravel
//! on it. Bevy frame (Y-up), SI units.

use std::f32::consts::PI;
use std::sync::{Arc, OnceLock};

use bevy::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::arena::Block;
use crate::mesh::{MeshAsset, Surface, Triangle, Vertex, next_id};

/// What robots and things stand on: the height of its surface at a point (x, z).
pub trait Ground {
    fn height_at(&self, point: Vec2) -> f32;
}

/// Ground of varying height: heights on a grid over x and z, centered on the origin of its pose.
/// Each cell is two flat triangles, split along the diagonal from its (−x, +z) corner to its
/// (+x, −z) corner, as MuJoCo splits them.
#[derive(Debug)]
pub struct Heightfield {
    pub(crate) id: u64,
    columns: usize,
    rows: usize,
    cell_m: f32,
    /// Row by row from −z, each from −x.
    heights: Vec<f32>,
    color: Color,
    looks: OnceLock<Arc<MeshAsset>>,
}

impl PartialEq for Heightfield {
    fn eq(&self, other: &Self) -> bool {
        (self.columns, self.rows, self.cell_m, &self.heights)
            == (other.columns, other.rows, other.cell_m, &other.heights)
    }
}

impl Heightfield {
    /// Solid ground below its lowest point.
    pub const BASE_M: f32 = 0.2;

    /// `columns` points along x and `rows` along z, `cell_m` apart.
    pub fn new(
        columns: usize,
        rows: usize,
        cell_m: f32,
        heights: Vec<f32>,
        color: Color,
    ) -> Result<Self, String> {
        if columns < 2 || rows < 2 || cell_m <= 0.0 {
            return Err("a heightfield needs at least 2 × 2 points, some distance apart".into());
        }
        if heights.len() != columns * rows || heights.iter().any(|h| !h.is_finite()) {
            return Err(format!(
                "a heightfield of {columns} × {rows} points needs as many finite heights, got {}",
                heights.len()
            ));
        }
        Ok(Self {
            id: next_id(),
            columns,
            rows,
            cell_m,
            heights,
            color,
            looks: OnceLock::new(),
        })
    }

    /// The same ground in another colour.
    pub fn colored(&self, color: Color) -> Self {
        Self::new(
            self.columns,
            self.rows,
            self.cell_m,
            self.heights.clone(),
            color,
        )
        .expect("checked when it was made")
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cell_m(&self) -> f32 {
        self.cell_m
    }

    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    /// Extent along x and z.
    pub fn size(&self) -> Vec2 {
        Vec2::new(
            (self.columns - 1) as f32 * self.cell_m,
            (self.rows - 1) as f32 * self.cell_m,
        )
    }

    /// Lowest and highest point.
    pub fn range(&self) -> (f32, f32) {
        let low = self.heights.iter().copied().fold(f32::INFINITY, f32::min);
        let high = self
            .heights
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        (low, high)
    }

    /// Opposite corners of the box around it, base included.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let (low, high) = self.range();
        let half = self.size() / 2.0;
        (
            Vec3::new(-half.x, low - Self::BASE_M, -half.y),
            Vec3::new(half.x, high, half.y),
        )
    }

    fn at(&self, column: usize, row: usize) -> f32 {
        self.heights[row * self.columns + column]
    }

    /// Height of the surface at a point (x, z) of its own frame; beyond its edges, that of the
    /// nearest edge.
    pub fn height_at(&self, point: Vec2) -> f32 {
        let grid = (point + self.size() / 2.0) / self.cell_m;
        let last = Vec2::new((self.columns - 2) as f32, (self.rows - 2) as f32);
        let cell = grid.floor().clamp(Vec2::ZERO, last);
        let Vec2 { x: u, y: v } = (grid - cell).clamp(Vec2::ZERO, Vec2::ONE);
        let (c, r) = (cell.x as usize, cell.y as usize);
        let [h00, h10, h01, h11] = [
            self.at(c, r),
            self.at(c + 1, r),
            self.at(c, r + 1),
            self.at(c + 1, r + 1),
        ];
        if u + v <= 1.0 {
            h00 + u * (h10 - h00) + v * (h01 - h00)
        } else {
            h11 + (1.0 - u) * (h01 - h11) + (1.0 - v) * (h10 - h11)
        }
    }

    /// Triangles for cameras and people, made the first time they are asked for.
    pub(crate) fn looks(&self) -> Arc<MeshAsset> {
        self.looks.get_or_init(|| Arc::new(self.mesh())).clone()
    }

    fn mesh(&self) -> MeshAsset {
        let (columns, rows, cell) = (self.columns, self.rows, self.cell_m);
        let half = self.size() / 2.0;
        let mut vertices = Vec::with_capacity(columns * rows);
        for r in 0..rows {
            for c in 0..columns {
                let h = |c: usize, r: usize| self.at(c.min(columns - 1), r.min(rows - 1));
                let dx = h(c + 1, r) - h(c.saturating_sub(1), r);
                let dz = h(c, r + 1) - h(c, r.saturating_sub(1));
                let spans = |i: usize, n: usize| ((i + 1).min(n - 1) - i.saturating_sub(1)) as f32;
                let normal = Vec3::new(
                    -dx / (spans(c, columns) * cell),
                    1.0,
                    -dz / (spans(r, rows) * cell),
                );
                let position = Vec3::new(
                    c as f32 * cell - half.x,
                    self.at(c, r),
                    r as f32 * cell - half.y,
                );
                vertices.push(Vertex {
                    position,
                    normal: normal.normalize(),
                    uv: position.xz(),
                });
            }
        }
        let index = |c: usize, r: usize| (r * columns + c) as u32;
        let mut triangles = Vec::with_capacity(2 * (columns - 1) * (rows - 1));
        for r in 0..rows - 1 {
            for c in 0..columns - 1 {
                let [a, b, d, e] = [
                    index(c, r),
                    index(c + 1, r),
                    index(c, r + 1),
                    index(c + 1, r + 1),
                ];
                triangles.push(Triangle {
                    vertices: [a, d, b],
                    surface: 0,
                });
                triangles.push(Triangle {
                    vertices: [e, b, d],
                    surface: 0,
                });
            }
        }
        let surface = Surface {
            color: self.color,
            texture: None,
            roughness: None,
        };
        MeshAsset::new(vertices, triangles, vec![surface], Vec::new())
            .expect("a grid of at least one cell")
    }
}

/// What a [`Terrain`] has. Heights in m, slopes in rad; a count of 0 or a height of 0 leaves a
/// feature out. The default is flat.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainConfig {
    /// Distance between the points of the heightfield. Finer is no slower to simulate, but takes
    /// more memory and drawing; at most [`TerrainConfig::MAX_POINTS`] points along a side.
    pub cell_m: f32,
    /// Hills whose sides are as steep as `slope_rad` at most.
    pub slopes: usize,
    pub slope_rad: f32,
    /// Ground that rolls up and down by up to `rolling_m`, in waves about `rolling_length_m` long.
    pub rolling_m: f32,
    pub rolling_length_m: f32,
    /// Patches of bumps up to `rough_m` high, one per point of the grid.
    pub rough_patches: usize,
    pub rough_m: f32,
    /// Ramps up to a level top `ramp_m` high, at a grade of [`TerrainConfig::RAMP_GRADE`].
    pub ramps: usize,
    pub ramp_m: f32,
    /// Kerbs, 15 cm wide and 1 to 3 m long.
    pub curbs: usize,
    pub curb_m: f32,
    /// Stones of gravel, fixed to the ground, each side of a size between the two.
    pub stones: usize,
    pub stone_m: (f32, f32),
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            cell_m: 0.1,
            slopes: 0,
            slope_rad: 0.0,
            rolling_m: 0.0,
            rolling_length_m: 4.0,
            rough_patches: 0,
            rough_m: 0.0,
            ramps: 0,
            ramp_m: 0.0,
            curbs: 0,
            curb_m: 0.0,
            stones: 0,
            stone_m: (0.02, 0.05),
        }
    }
}

impl TerrainConfig {
    pub const MAX_POINTS: usize = 256;
    pub const RAMP_GRADE: f32 = 0.2;

    /// A bit of everything, from flat at 0 to hard at 1: slopes of up to 9°, ground that rolls by
    /// 8 cm, bumps of 3 cm, ramps of 25 cm, kerbs of 12 cm and stones of up to 6 cm.
    pub fn rough(roughness: f32) -> Self {
        let r = roughness.clamp(0.0, 1.0);
        Self {
            slopes: 3,
            slope_rad: 0.15 * r,
            rolling_m: 0.08 * r,
            rough_patches: 6,
            rough_m: 0.03 * r,
            ramps: 2,
            ramp_m: 0.25 * r,
            curbs: 6,
            curb_m: 0.12 * r,
            stones: (80.0 * r).round() as usize,
            stone_m: (0.02, 0.02 + 0.04 * r),
            ..default()
        }
    }
}

/// Seeds terrain randomness apart from the arena's, so an arena keeps its obstacles with and
/// without terrain.
const SALT: u64 = 0x7e22_a1d5_90c3_4b6f;
/// Ground beside the walls stays flat, and rises from them over this much.
const WALL_FLAT_M: (f32, f32) = (0.6, 2.0);
/// Level ground around the spawn point.
const SPAWN_PAD_M: f32 = 1.2;
/// Ground blends from a level pad back into the terrain over this much.
const BLEND_M: f32 = 0.4;
const CURB_WIDTH_M: f32 = 0.15;

/// Ground generated from a seed, centered on the origin: a [`Heightfield`] and fixed curbs and
/// stones that rest on it. Ground is level under walls, obstacles, curbs and stones, so nothing
/// fixed is inside the ground.
#[derive(Clone, Debug, PartialEq)]
pub struct Terrain {
    pub config: TerrainConfig,
    pub field: Arc<Heightfield>,
    pub curbs: Vec<Block>,
    pub stones: Vec<Block>,
    seed: u64,
    /// Between the walls.
    inner_m: f32,
    spawn_clearance_m: f32,
    /// The hills, slopes, rough patches and ramps, before anything is levelled.
    raw: Vec<f32>,
    /// Blocks whose bottom stays where it is, such as stairs.
    flats: Vec<Block>,
}

impl Terrain {
    /// Covers a square of `side_m`, whose walls stand `inner_m` apart. Curbs and stones keep
    /// `spawn_clearance_m` from the origin. Call [`Terrain::settle`] before using it.
    pub fn generate(
        seed: u64,
        side_m: f32,
        inner_m: f32,
        spawn_clearance_m: f32,
        config: &TerrainConfig,
    ) -> Self {
        let points =
            ((side_m / config.cell_m).ceil() as usize + 1).clamp(2, TerrainConfig::MAX_POINTS);
        let cell = side_m / (points - 1) as f32;
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ SALT);
        let raw = raw_heights(points, cell, inner_m, config, &mut rng);
        let field = Heightfield::new(points, points, cell, raw.clone(), Color::WHITE);
        Self {
            config: config.clone(),
            field: Arc::new(field.expect("at least 2 × 2 points")),
            curbs: Vec::new(),
            stones: Vec::new(),
            seed,
            inner_m,
            spawn_clearance_m,
            raw,
            flats: Vec::new(),
        }
    }

    /// Levels the ground under the walls, under `flats` (at their bottom) and around the spawn
    /// point, then under each obstacle, which it lifts onto the ground, and places curbs and
    /// stones where the ground is free. The same each time for the same blocks.
    pub fn settle(&mut self, walls: &[Block], obstacles: &mut [Block]) {
        let mut ground = Levelled {
            heights: self.raw.clone(),
            claimed: vec![false; self.raw.len()],
            points: self.field.columns,
            cell: self.field.cell_m,
        };
        for wall in walls {
            ground.level(&wall.footprint(), Some(0.0), 0.0);
        }
        for flat in &self.flats {
            let bottom = flat.center.y - flat.size.y / 2.0;
            ground.level(&flat.footprint(), Some(bottom), BLEND_M);
        }
        let pad = Block {
            center: Vec3::ZERO,
            size: Vec3::new(SPAWN_PAD_M, 0.0, SPAWN_PAD_M),
            yaw: 0.0,
        };
        ground.level(&pad.footprint(), None, BLEND_M);
        for block in obstacles.iter_mut() {
            let h = ground.level(&block.footprint(), None, BLEND_M);
            block.center.y = h + block.size.y / 2.0;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed ^ SALT.rotate_left(17));
        let reach = (self.inner_m / 2.0 - WALL_FLAT_M.0 - 1.5).max(0.0);
        let config = &self.config;
        let mut place = |count: usize, size: &mut dyn FnMut(&mut ChaCha8Rng) -> Vec3| {
            let mut placed = Vec::new();
            for _ in 0..count {
                for _ in 0..20 {
                    let size = size(&mut rng);
                    let at = Vec2::new(
                        rng.random_range(-reach..=reach),
                        rng.random_range(-reach..=reach),
                    );
                    let yaw = rng.random_range(0.0..PI);
                    if reach <= 0.0
                        || at.length() - size.xz().length() / 2.0 < self.spawn_clearance_m
                    {
                        continue;
                    }
                    let mut block = Block {
                        center: Vec3::new(at.x, 0.0, at.y),
                        size,
                        yaw,
                    };
                    if ground.taken(&block.footprint()) {
                        continue;
                    }
                    let h = ground.level(&block.footprint(), None, BLEND_M / 2.0);
                    block.center.y = h + size.y / 2.0;
                    placed.push(block);
                    break;
                }
            }
            placed
        };
        let curbs = if config.curb_m > 0.0 { config.curbs } else { 0 };
        self.curbs = place(curbs, &mut |rng| {
            Vec3::new(rng.random_range(1.0..=3.0), config.curb_m, CURB_WIDTH_M)
        });
        let (small, large) = config.stone_m;
        let stones = if large > 0.0 { config.stones } else { 0 };
        self.stones = place(stones, &mut |rng| {
            let mut side = || rng.random_range(small..=large.max(small));
            Vec3::new(side(), side() * 0.6, side())
        });
        let field = &self.field;
        self.field = Arc::new(
            Heightfield::new(
                field.columns,
                field.rows,
                field.cell_m,
                ground.heights,
                field.color,
            )
            .expect("the same grid"),
        );
    }

    /// Keeps the ground level under these blocks at their bottom, from the next
    /// [`Terrain::settle`] on.
    pub fn keep_flat(&mut self, blocks: &[Block]) {
        self.flats.extend_from_slice(blocks);
    }
}

impl Ground for Terrain {
    fn height_at(&self, point: Vec2) -> f32 {
        self.field.height_at(point)
    }
}

/// Heights being levelled: a point under something fixed is claimed and stays as it is.
struct Levelled {
    heights: Vec<f32>,
    claimed: Vec<bool>,
    points: usize,
    cell: f32,
}

impl Levelled {
    /// Points of the cells that a footprint touches, as a range of columns and rows.
    fn under(&self, footprint: &[Vec2; 4]) -> ([usize; 2], [usize; 2]) {
        let low = footprint
            .iter()
            .copied()
            .reduce(Vec2::min)
            .unwrap_or_default();
        let high = footprint
            .iter()
            .copied()
            .reduce(Vec2::max)
            .unwrap_or_default();
        let half = (self.points - 1) as f32 * self.cell / 2.0;
        let last = (self.points - 1) as f32;
        let from = ((low + half) / self.cell)
            .floor()
            .clamp(Vec2::ZERO, Vec2::splat(last));
        let to = ((high + half) / self.cell)
            .ceil()
            .clamp(Vec2::ZERO, Vec2::splat(last));
        (
            [from.x as usize, to.x as usize],
            [from.y as usize, to.y as usize],
        )
    }

    fn taken(&self, footprint: &[Vec2; 4]) -> bool {
        let ([c0, c1], [r0, r1]) = self.under(footprint);
        (r0..=r1).any(|r| (c0..=c1).any(|c| self.claimed[r * self.points + c]))
    }

    /// Makes the ground level under a footprint and claims it. At `height`, or else at the ground
    /// in its middle, raised to whatever is claimed there already, so that it never pushes into
    /// what stands there. Blends back into the unclaimed ground around within `blend`. Returns
    /// the height.
    fn level(&mut self, footprint: &[Vec2; 4], height: Option<f32>, blend: f32) -> f32 {
        let ([c0, c1], [r0, r1]) = self.under(footprint);
        let index = |c: usize, r: usize| r * self.points + c;
        let h = height.unwrap_or_else(|| {
            let middle = (c0 + c1) / 2 + (r0 + r1) / 2 * self.points;
            let mut h = self.heights[middle];
            for r in r0..=r1 {
                for c in c0..=c1 {
                    if self.claimed[index(c, r)] {
                        h = h.max(self.heights[index(c, r)]);
                    }
                }
            }
            h
        });
        let reach = (blend / self.cell).ceil() as usize;
        let last = self.points - 1;
        for r in r0.saturating_sub(reach)..=(r1 + reach).min(last) {
            for c in c0.saturating_sub(reach)..=(c1 + reach).min(last) {
                let i = index(c, r);
                if self.claimed[i] {
                    continue;
                }
                let inside = (c0..=c1).contains(&c) && (r0..=r1).contains(&r);
                if inside {
                    self.heights[i] = h;
                    self.claimed[i] = true;
                    continue;
                }
                let off = |i: usize, from: usize, to: usize| {
                    (from.saturating_sub(i)).max(i.saturating_sub(to)) as f32 * self.cell
                };
                let away = Vec2::new(off(c, c0, c1), off(r, r0, r1)).length();
                if away < blend {
                    let t = smoothstep(away / blend);
                    self.heights[i] = h + (self.heights[i] - h) * t;
                }
            }
        }
        h
    }
}

fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Hills, slopes, rough patches and ramps, fading out towards the walls.
fn raw_heights(
    points: usize,
    cell: f32,
    inner_m: f32,
    config: &TerrainConfig,
    rng: &mut ChaCha8Rng,
) -> Vec<f32> {
    let half = (points - 1) as f32 * cell / 2.0;
    let position = |i: usize| Vec2::new((i % points) as f32, (i / points) as f32) * cell - half;
    let mut heights = vec![0.0; points * points];
    let reach = inner_m / 2.0 - WALL_FLAT_M.1;
    let anywhere = |rng: &mut ChaCha8Rng| {
        let reach = reach.max(0.0);
        Vec2::new(
            rng.random_range(-reach..=reach),
            rng.random_range(-reach..=reach),
        )
    };
    if config.rolling_m > 0.0 {
        let waves: Vec<(Vec2, f32)> = (0..3)
            .map(|_| {
                let turn = rng.random_range(0.0..2.0 * PI);
                let length = config.rolling_length_m * rng.random_range(0.7..1.3);
                let way = Vec2::from_angle(turn) * (2.0 * PI / length);
                (way, rng.random_range(0.0..2.0 * PI))
            })
            .collect();
        for (i, h) in heights.iter_mut().enumerate() {
            let p = position(i);
            let sum: f32 = waves
                .iter()
                .map(|(way, phase)| (way.dot(p) + phase).sin())
                .sum();
            *h += config.rolling_m / 3.0 * sum;
        }
    }
    if config.slope_rad > 0.0 {
        for _ in 0..config.slopes {
            let (middle, radius) = (anywhere(rng), rng.random_range(1.5..3.0));
            // A cosine hill is steepest halfway down: height × π / (2 × radius).
            let height = config.slope_rad.tan() * 2.0 * radius / PI;
            for (i, h) in heights.iter_mut().enumerate() {
                let d = position(i).distance(middle);
                if d < radius {
                    *h += height * (1.0 + (PI * d / radius).cos()) / 2.0;
                }
            }
        }
    }
    if config.rough_m > 0.0 {
        for _ in 0..config.rough_patches {
            let (middle, radius) = (anywhere(rng), rng.random_range(0.8..1.5));
            for (i, h) in heights.iter_mut().enumerate() {
                let d = position(i).distance(middle);
                if d < radius {
                    let bump = rng.random_range(-0.5..=0.5) * config.rough_m;
                    *h += bump * (1.0 - smoothstep(d / radius));
                }
            }
        }
    }
    if config.ramp_m > 0.0 {
        for _ in 0..config.ramps {
            let middle = anywhere(rng);
            let along = Vec2::from_angle(rng.random_range(0.0..PI));
            let (width, top) = (rng.random_range(1.0..2.0), rng.random_range(0.6..1.5));
            let rise = config.ramp_m / TerrainConfig::RAMP_GRADE;
            for (i, h) in heights.iter_mut().enumerate() {
                let off = position(i) - middle;
                let (a, b) = (off.dot(along).abs(), off.perp_dot(along).abs());
                let up = ((top / 2.0 + rise - a) / rise).clamp(0.0, 1.0);
                let side = ((width / 2.0 - b) / 0.2 + 1.0).clamp(0.0, 1.0);
                *h += config.ramp_m * up * side;
            }
        }
    }
    for (i, h) in heights.iter_mut().enumerate() {
        let wall = inner_m / 2.0 - position(i).abs().max_element();
        *h *= smoothstep((wall - WALL_FLAT_M.0) / (WALL_FLAT_M.1 - WALL_FLAT_M.0));
    }
    heights
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heights_between_points_lie_on_two_triangles_per_cell() {
        // One cell: 0 at (−x, −z), 1 at (+x, −z), 2 at (−x, +z), 4 at (+x, +z).
        let field = Heightfield::new(2, 2, 1.0, vec![0.0, 1.0, 2.0, 4.0], Color::WHITE).unwrap();
        let at = |x: f32, z: f32| field.height_at(Vec2::new(x - 0.5, z - 0.5));
        assert_eq!(at(0.0, 0.0), 0.0);
        assert_eq!(at(1.0, 1.0), 4.0);
        // Along the diagonal from (−x, +z) to (+x, −z), between 2 and 1.
        assert!((at(0.5, 0.5) - 1.5).abs() < 1e-6);
        assert!((at(0.25, 0.25) - 0.75).abs() < 1e-6);
        assert!((at(0.75, 0.75) - (4.0 - 0.25 * 2.0 - 0.25 * 3.0)).abs() < 1e-6);
        assert_eq!(at(-3.0, 0.0), 0.0);
    }

    #[test]
    fn walls_obstacles_curbs_and_stones_stand_on_level_ground() {
        let config = TerrainConfig::rough(1.0);
        let mut terrain = Terrain::generate(3, 12.0, 10.0, 1.0, &config);
        let mut obstacles = vec![Block {
            center: Vec3::new(2.0, 0.25, -1.5),
            size: Vec3::new(0.6, 0.5, 0.4),
            yaw: 0.4,
        }];
        let wall = Block {
            center: Vec3::new(0.0, 0.5, 5.0),
            size: Vec3::new(10.3, 1.0, 0.3),
            yaw: 0.0,
        };
        terrain.settle(std::slice::from_ref(&wall), &mut obstacles);
        assert!(!terrain.curbs.is_empty() && !terrain.stones.is_empty());
        let (low, high) = terrain.field.range();
        assert!(high - low > 0.1, "{low} to {high}");
        let blocks = [wall]
            .into_iter()
            .chain(obstacles)
            .chain(terrain.curbs.clone());
        for block in blocks.chain(terrain.stones.clone()) {
            let bottom = block.center.y - block.size.y / 2.0;
            let [a, b, c, d] = block.footprint();
            for s in 0..=10 {
                for t in 0..=10 {
                    let (s, t) = (s as f32 / 10.0, t as f32 / 10.0);
                    let p = a + (b - a) * s + (d - a) * t;
                    let ground = terrain.height_at(p);
                    assert!(ground <= bottom + 1e-5, "{block:?} at {p}: {ground}");
                    assert!(ground >= bottom - 1e-5, "{block:?} floats at {p}: {ground}");
                }
            }
            let _ = c;
        }
    }

    #[test]
    fn flat_config_is_flat_and_same_seed_same_ground() {
        let mut flat = Terrain::generate(1, 12.0, 10.0, 1.0, &TerrainConfig::default());
        flat.settle(&[], &mut []);
        assert_eq!(flat.field.range(), (0.0, 0.0));
        let rough = TerrainConfig::rough(0.7);
        let make = |seed| {
            let mut terrain = Terrain::generate(seed, 12.0, 10.0, 1.0, &rough);
            terrain.settle(&[], &mut []);
            terrain
        };
        assert_eq!(make(4), make(4));
        assert_ne!(make(4), make(5));
    }
}

#[cfg(test)]
mod simulated {
    use super::*;
    use crate::scene::{GeomDef, Shape, StaticGeom, matte};
    use crate::sim::{Physics, headless_app};

    /// Every cell twisted, so that a diagonal the other way, or rows the other way, would show.
    #[test]
    fn the_simulator_sees_the_same_heights() {
        let (columns, rows) = (9, 7);
        let heights = (0..columns * rows)
            .map(|i| ((i * 7 + (i / columns) * 13) % 5) as f32 * 0.03 - 0.02)
            .collect();
        let field = Arc::new(Heightfield::new(columns, rows, 0.25, heights, Color::WHITE).unwrap());
        let mut app = headless_app(0);
        let at = Vec3::new(1.0, 0.5, -2.0);
        let shape = Shape::Heightfield(field.clone());
        app.world_mut().spawn((
            StaticGeom(GeomDef::new("ground", shape, 0.0, matte("ground", 0.9))),
            Transform::from_translation(at),
        ));
        app.finish();
        app.cleanup();
        app.update();
        let mut physics = app.world_mut().resource_mut::<Physics>();
        for i in 0..200 {
            let local = Vec2::new((i % 20) as f32 * 0.1 - 0.97, (i / 20) as f32 * 0.14 - 0.71);
            let from = at + Vec3::new(local.x, 2.0, local.y);
            let hit = physics.below(from, 5.0).expect("ground below");
            let found = from.y - hit.distance_m;
            let wanted = at.y + field.height_at(local);
            assert!(
                (found - wanted).abs() < 1e-4,
                "{local}: {found} not {wanted}"
            );
        }
    }
}
