use std::sync::Arc;

use bevy::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::catalog::{MaterialSpec, PartCatalog};
use crate::light::{Lighting, LightingConfig};
use crate::scene::{GeomDef, Shape, StaticGeom, matte};
use crate::sim::SimSeed;
use crate::terrain::{Ground, Terrain, TerrainConfig};

#[derive(Clone, Debug)]
pub struct ArenaConfig {
    /// Side length of the square floor, m.
    pub size: f32,
    pub wall_height: f32,
    pub wall_thickness: f32,
    pub obstacle_count: usize,
    pub obstacle_min_size: f32,
    pub obstacle_max_size: f32,
    /// Radius around the origin kept free of obstacles, so robots can spawn there.
    pub spawn_clearance: f32,
    /// Friction of the floor, and of walls and obstacles. Defaults (0.9 and 0.5) if `None`.
    pub floor_material: Option<MaterialSpec>,
    pub obstacle_material: Option<MaterialSpec>,
    /// Lamps, a room around the arena and varied colours, for robots with cameras. With `None`
    /// the arena is under the open sky, in fixed colours.
    pub lighting: Option<LightingConfig>,
    /// Uneven ground instead of a flat floor. Obstacles stand on it.
    pub terrain: Option<TerrainConfig>,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        Self {
            size: 20.0,
            wall_height: 1.0,
            wall_thickness: 0.3,
            obstacle_count: 25,
            obstacle_min_size: 0.3,
            obstacle_max_size: 1.5,
            spawn_clearance: 2.0,
            floor_material: None,
            obstacle_material: None,
            lighting: None,
            terrain: None,
        }
    }
}

impl ArenaConfig {
    /// Makes the floor, and the walls and obstacles, of materials from a catalog.
    pub fn with_materials(
        mut self,
        catalog: &PartCatalog,
        floor: &str,
        obstacle: &str,
    ) -> Result<Self, String> {
        let material = |id: &str| {
            let found = catalog.materials.get(id).cloned();
            found.ok_or_else(|| format!("unknown material `{id}`"))
        };
        self.floor_material = Some(material(floor)?);
        self.obstacle_material = Some(material(obstacle)?);
        Ok(self)
    }

    /// Side of the square floor, which reaches past the walls.
    fn floor_side(&self) -> f32 {
        let margin = self.lighting.as_ref().map_or(1.0, |l| l.margin_m.max(1.0));
        self.size + 2.0 * margin
    }
}

/// Marks the floor of an arena, to tell resting on it from bumping into something.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Floor;

/// An axis-aligned box rotated by `yaw` about +Y, resting on the floor.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub center: Vec3,
    pub size: Vec3,
    pub yaw: f32,
}

impl Block {
    pub fn pose(&self) -> Transform {
        Transform::from_translation(self.center).with_rotation(Quat::from_rotation_y(self.yaw))
    }

    /// Corners of its footprint on the floor (x, z).
    pub fn footprint(&self) -> [Vec2; 4] {
        let turn = Quat::from_rotation_y(self.yaw);
        let half = self.size / 2.0;
        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(a, b)| {
            let corner = turn * Vec3::new(a * half.x, 0.0, b * half.z);
            self.center.xz() + corner.xz()
        })
    }

    /// Whether two blocks are inside each other by more than `margin_m`, in footprint and height.
    pub fn overlaps(&self, other: &Block, margin_m: f32) -> bool {
        let ((a0, a1), (b0, b1)) = (low_high(self), low_high(other));
        if a1.min(b1) - a0.max(b0) <= margin_m {
            return false;
        }
        let (a, b) = (self.footprint(), other.footprint());
        let edges = [a[1] - a[0], a[3] - a[0], b[1] - b[0], b[3] - b[0]];
        edges.into_iter().all(|edge| {
            let axis = edge.normalize();
            let span = |corners: &[Vec2; 4]| {
                let along = corners.map(|c| c.dot(axis));
                let min = along.into_iter().fold(f32::INFINITY, f32::min);
                let max = along.into_iter().fold(f32::NEG_INFINITY, f32::max);
                (min, max)
            };
            let ((a0, a1), (b0, b1)) = (span(&a), span(&b));
            a1.min(b1) - a0.max(b0) > margin_m
        })
    }
}

fn low_high(block: &Block) -> (f32, f32) {
    let half = block.size.y / 2.0;
    (block.center.y - half, block.center.y + half)
}

/// A straight flight of steps up to a landing, and perhaps down again on the other side. Forward
/// is the way up.
#[derive(Clone, Debug, PartialEq)]
pub struct Stairs {
    /// Middle of the front edge of the lowest step (x, z).
    pub at: Vec2,
    /// About +Y, where 0 climbs towards −Z.
    pub yaw: f32,
    pub rise_m: f32,
    /// Depth of a step.
    pub tread_m: f32,
    /// Including the landing.
    pub steps: usize,
    pub width_m: f32,
    pub landing_m: f32,
    pub down_again: bool,
}

impl Ground for Stairs {
    fn height_at(&self, point: Vec2) -> f32 {
        Stairs::height_at(self, point)
    }
}

impl Stairs {
    /// Height of the landing.
    pub fn height_m(&self) -> f32 {
        self.rise_m * self.steps as f32
    }

    pub fn length_m(&self) -> f32 {
        let flight = self.tread_m * (self.steps - 1) as f32;
        self.landing_m + flight * if self.down_again { 2.0 } else { 1.0 }
    }

    /// Start, end and height of every level along the way.
    fn levels(&self) -> Vec<(f32, f32, f32)> {
        let flight = self.tread_m * (self.steps - 1) as f32;
        let step = |i: usize| {
            let start = self.tread_m * i as f32;
            (start, start + self.tread_m, self.rise_m * (i + 1) as f32)
        };
        let mut levels: Vec<_> = (0..self.steps - 1).map(step).collect();
        levels.push((flight, flight + self.landing_m, self.height_m()));
        if self.down_again {
            let end = self.length_m();
            levels.extend((0..self.steps - 1).rev().map(|i| {
                let (from, to, height) = step(i);
                (end - to, end - from, height)
            }));
        }
        levels
    }

    /// One solid block per level.
    pub fn blocks(&self) -> Vec<Block> {
        let turn = Quat::from_rotation_y(self.yaw);
        let block = |(from, to, height): (f32, f32, f32)| Block {
            center: Vec3::new(self.at.x, height / 2.0, self.at.y)
                + turn * Vec3::new(0.0, 0.0, -(from + to) / 2.0),
            size: Vec3::new(self.width_m, height, to - from),
            yaw: self.yaw,
        };
        self.levels().into_iter().map(block).collect()
    }

    /// How high one stands at a point (x, z): 0 beside the stairs.
    pub fn height_at(&self, point: Vec2) -> f32 {
        let off = point - self.at;
        let own = Quat::from_rotation_y(-self.yaw) * Vec3::new(off.x, 0.0, off.y);
        if own.x.abs() > self.width_m / 2.0 {
            return 0.0;
        }
        let levels = self.levels().into_iter();
        levels
            .filter(|(from, to, _)| (*from..=*to).contains(&-own.z))
            .fold(0.0, |high, (.., height)| high.max(height))
    }

    /// Static geoms that count as [`Floor`].
    pub fn spawn(&self, commands: &mut Commands, material: &MaterialSpec, color: Color) {
        for block in self.blocks() {
            let shape = Shape::Box(block.size);
            commands.spawn((
                Floor,
                Name::new("step"),
                StaticGeom(GeomDef::new("step", shape, 0.0, material.clone()).colored(color)),
                block.pose(),
            ));
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArenaLayout {
    pub size: f32,
    pub walls: Vec<Block>,
    pub obstacles: Vec<Block>,
    /// With [`ArenaConfig::terrain`].
    pub terrain: Option<Terrain>,
}

/// The layout spawned by [`ArenaPlugin`].
#[derive(Resource, Clone, Debug)]
pub struct Arena(pub ArenaLayout);

impl ArenaLayout {
    /// Obstacles never overlap each other. Fails if they don't fit between the walls and the clear
    /// circle around the spawn.
    pub fn generate(seed: u64, config: &ArenaConfig) -> Result<Self, String> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let half = config.size / 2.0;
        let (h, t) = (config.wall_height, config.wall_thickness);
        let walls = [
            (
                Vec3::new(0.0, h / 2.0, -half),
                Vec3::new(config.size + t, h, t),
            ),
            (
                Vec3::new(0.0, h / 2.0, half),
                Vec3::new(config.size + t, h, t),
            ),
            // Between the other two, which take the corners.
            (
                Vec3::new(-half, h / 2.0, 0.0),
                Vec3::new(t, h, config.size - t),
            ),
            (
                Vec3::new(half, h / 2.0, 0.0),
                Vec3::new(t, h, config.size - t),
            ),
        ]
        .into_iter()
        .map(|(center, size)| Block {
            center,
            size,
            yaw: 0.0,
        })
        .collect();

        // A rotated block's footprint fits within a circle of radius max_size / sqrt(2).
        let reach = half - t / 2.0 - config.obstacle_max_size * std::f32::consts::FRAC_1_SQRT_2;
        let size_range = config.obstacle_min_size..=config.obstacle_max_size;
        let mut obstacles = Vec::with_capacity(config.obstacle_count);
        let mut tries = 0;
        while obstacles.len() < config.obstacle_count {
            tries += 1;
            if reach <= 0.0 || tries > 10_000 * config.obstacle_count {
                return Err(format!(
                    "obstacles of {} to {} m don't fit in an arena of {} m that is clear within {} m \
                     of its center; use smaller obstacles, less clearance or a larger arena",
                    config.obstacle_min_size,
                    config.obstacle_max_size,
                    config.size,
                    config.spawn_clearance
                ));
            }
            let x = rng.random_range(-reach..=reach);
            let z = rng.random_range(-reach..=reach);
            let size = Vec3::new(
                rng.random_range(size_range.clone()),
                rng.random_range(size_range.clone()),
                rng.random_range(size_range.clone()),
            );
            let yaw = rng.random_range(0.0..std::f32::consts::PI);
            let footprint = size.xz().length() / 2.0;
            if Vec2::new(x, z).length() - footprint < config.spawn_clearance {
                continue;
            }
            let block = Block {
                center: Vec3::new(x, size.y / 2.0, z),
                size,
                yaw,
            };
            if obstacles.iter().any(|other| block.overlaps(other, 0.0)) {
                continue;
            }
            obstacles.push(block);
        }

        let terrain = config.terrain.as_ref().map(|terrain| {
            let side = config.floor_side();
            Terrain::generate(seed, side, config.size, config.spawn_clearance, terrain)
        });
        let mut layout = Self {
            size: config.size,
            walls,
            obstacles,
            terrain,
        };
        layout.settle();
        Ok(layout)
    }

    /// Keeps the ground level under these blocks, at their bottom, such as under stairs, and
    /// places the obstacles on the ground again. Does nothing without terrain.
    pub fn keep_flat(&mut self, blocks: &[Block]) {
        if let Some(terrain) = &mut self.terrain {
            terrain.keep_flat(blocks);
        }
        self.settle();
    }

    /// Lays out the ground again, for walls and obstacles that changed.
    pub fn settle(&mut self) {
        if let Some(terrain) = &mut self.terrain {
            terrain.settle(&self.walls, &mut self.obstacles);
        }
    }

    /// Whether a circle of radius `clearance` around a point (x, z) touches no obstacle.
    pub fn is_free(&self, point: Vec2, clearance: f32) -> bool {
        self.obstacles.iter().all(|block| {
            let footprint = block.size.xz().length() / 2.0;
            point.distance(block.center.xz()) > footprint + clearance
        })
    }

    /// Spawns the floor, walls and obstacles as static geoms. Despawn every `StaticGeom` first
    /// to replace an arena.
    pub fn spawn(&self, commands: &mut Commands, config: &ArenaConfig) {
        self.spawn_lit(commands, config, None);
    }

    /// Like [`ArenaLayout::spawn`], in the colours, room and light of `lighting`.
    pub fn spawn_lit(
        &self,
        commands: &mut Commands,
        config: &ArenaConfig,
        lighting: Option<&Lighting>,
    ) {
        if let Some(lighting) = lighting {
            lighting.spawn(commands);
        }
        let side = config.floor_side();
        let floor = Vec3::new(side, 0.2, side);
        let floor_material = config
            .floor_material
            .clone()
            .unwrap_or_else(|| matte("floor", 0.9));
        let obstacle_material = config
            .obstacle_material
            .clone()
            .unwrap_or_else(|| matte("obstacle", 0.5));
        let floor_color = lighting.map_or(Color::srgb(0.35, 0.37, 0.33), |l| l.floor_color);
        match &self.terrain {
            None => {
                commands.spawn((
                    Floor,
                    Name::new("floor"),
                    StaticGeom(
                        GeomDef::new("floor", Shape::Box(floor), 0.0, floor_material.clone())
                            .colored(floor_color),
                    ),
                    Transform::from_xyz(0.0, -floor.y / 2.0, 0.0),
                ));
            }
            Some(terrain) => {
                let field = Shape::Heightfield(Arc::new(terrain.field.colored(floor_color)));
                commands.spawn((
                    Floor,
                    Name::new("floor"),
                    StaticGeom(
                        GeomDef::new("floor", field, 0.0, floor_material.clone())
                            .colored(floor_color),
                    ),
                ));
                let curbs = terrain.curbs.iter().map(|b| ("curb", b, CURB));
                for (name, block, color) in
                    curbs.chain(terrain.stones.iter().map(|b| ("stone", b, STONE)))
                {
                    commands.spawn((
                        Floor,
                        Name::new(name),
                        StaticGeom(
                            GeomDef::new(
                                name,
                                Shape::Box(block.size),
                                0.0,
                                obstacle_material.clone(),
                            )
                            .colored(color),
                        ),
                        block.pose(),
                    ));
                }
            }
        }
        let wall_color = lighting.map_or(Color::srgb(0.55, 0.55, 0.6), |l| l.wall_color);
        let obstacle_color = |i: usize| {
            lighting
                .and_then(|l| l.obstacle_colors.get(i).copied())
                .unwrap_or(Color::srgb(0.7, 0.45, 0.25))
        };
        let blocks = self.walls.iter().map(|b| ("wall", b, wall_color)).chain(
            self.obstacles
                .iter()
                .enumerate()
                .map(|(i, b)| ("obstacle", b, obstacle_color(i))),
        );
        for (name, block, color) in blocks {
            commands.spawn((
                Name::new(name),
                StaticGeom(
                    GeomDef::new(name, Shape::Box(block.size), 0.0, obstacle_material.clone())
                        .colored(color),
                ),
                block.pose(),
            ));
        }
    }
}

const CURB: Color = Color::srgb(0.62, 0.62, 0.6);
const STONE: Color = Color::srgb(0.5, 0.47, 0.42);

impl Ground for ArenaLayout {
    fn height_at(&self, point: Vec2) -> f32 {
        self.terrain.as_ref().map_or(0.0, |t| t.height_at(point))
    }
}

/// Spawns a floor, walls and obstacles generated from [`SimSeed`] as static geoms.
#[derive(Default)]
pub struct ArenaPlugin {
    pub config: ArenaConfig,
}

impl Plugin for ArenaPlugin {
    fn build(&self, app: &mut App) {
        let config = self.config.clone();
        app.add_systems(
            Startup,
            move |mut commands: Commands, seed: Res<SimSeed>| {
                let layout =
                    ArenaLayout::generate(seed.0, &config).unwrap_or_else(|e| panic!("{e}"));
                let lighting = config.lighting.as_ref().map(|lighting| {
                    Lighting::generate(seed.0, layout.size, layout.obstacles.len(), lighting)
                });
                layout.spawn_lit(&mut commands, &config, lighting.as_ref());
                commands.insert_resource(Arena(layout));
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obstacles_that_cannot_fit_are_an_error() {
        let config = ArenaConfig {
            size: 4.0,
            ..default()
        };
        let error = ArenaLayout::generate(0, &config).unwrap_err();
        assert!(error.contains("don't fit"), "{error}");
    }

    #[test]
    fn stairs_go_up_and_down_again() {
        let stairs = Stairs {
            at: Vec2::new(1.0, 2.0),
            yaw: std::f32::consts::FRAC_PI_2,
            rise_m: 0.1,
            tread_m: 0.3,
            steps: 3,
            width_m: 1.0,
            landing_m: 0.8,
            down_again: true,
        };
        // Turned left, the way up is towards -X.
        let height = |along: f32| stairs.height_at(Vec2::new(1.0 - along, 2.0));
        let heights = [-0.1, 0.1, 0.4, 1.0, 1.5, 1.9, 2.1].map(height);
        for (found, wanted) in heights.into_iter().zip([0.0, 0.1, 0.2, 0.3, 0.2, 0.1, 0.0]) {
            assert!((found - wanted).abs() < 1e-5, "{heights:?}");
        }
        assert_eq!(stairs.blocks().len(), 5);
        assert_eq!(stairs.height_at(Vec2::new(0.6, 2.6)), 0.0);
    }

    #[test]
    fn same_seed_same_layout() {
        let config = ArenaConfig::default();
        assert_eq!(
            ArenaLayout::generate(1, &config),
            ArenaLayout::generate(1, &config)
        );
        assert_ne!(
            ArenaLayout::generate(1, &config),
            ArenaLayout::generate(2, &config)
        );
    }

    #[test]
    fn obstacles_inside_walls_and_clear_of_spawn() {
        let config = ArenaConfig::default();
        let inner = config.size / 2.0 - config.wall_thickness / 2.0;
        for seed in 0..50 {
            let layout = ArenaLayout::generate(seed, &config).unwrap();
            assert_eq!(layout.obstacles.len(), config.obstacle_count);
            for block in &layout.obstacles {
                let radius = block.size.xz().length() / 2.0;
                assert!(block.center.x.abs() + radius <= inner);
                assert!(block.center.z.abs() + radius <= inner);
                assert!(block.center.xz().length() - radius >= config.spawn_clearance);
            }
            for (i, a) in layout.obstacles.iter().enumerate() {
                for b in &layout.obstacles[i + 1..] {
                    assert!(!a.overlaps(b, 0.0), "seed {seed}: {a:?} and {b:?}");
                }
            }
        }
    }

    #[test]
    fn turned_blocks_overlap_only_when_inside_each_other() {
        let block = |x: f32, yaw: f32| Block {
            center: Vec3::new(x, 0.5, 0.0),
            size: Vec3::ONE,
            yaw,
        };
        let quarter = std::f32::consts::FRAC_PI_4;
        assert!(block(0.0, 0.0).overlaps(&block(0.9, 0.0), 0.0));
        assert!(!block(0.0, 0.0).overlaps(&block(1.1, 0.0), 0.0));
        // A diamond reaches 0.71 m from its middle.
        assert!(block(0.0, 0.0).overlaps(&block(1.15, quarter), 0.0));
        assert!(!block(0.0, 0.0).overlaps(&block(1.25, quarter), 0.0));
        assert!(!block(0.0, 0.0).overlaps(&block(0.9, 0.0), 0.2));
    }
}
