use bevy::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::catalog::{MaterialSpec, PartCatalog};
use crate::scene::{GeomDef, Shape, StaticGeom};
use crate::sim::SimSeed;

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

#[derive(Clone, Debug, PartialEq)]
pub struct ArenaLayout {
    pub size: f32,
    pub walls: Vec<Block>,
    pub obstacles: Vec<Block>,
}

/// The layout spawned by [`ArenaPlugin`].
#[derive(Resource, Clone, Debug)]
pub struct Arena(pub ArenaLayout);

impl ArenaLayout {
    pub fn generate(seed: u64, config: &ArenaConfig) -> Self {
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
            (
                Vec3::new(-half, h / 2.0, 0.0),
                Vec3::new(t, h, config.size + t),
            ),
            (
                Vec3::new(half, h / 2.0, 0.0),
                Vec3::new(t, h, config.size + t),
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
        while obstacles.len() < config.obstacle_count {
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
            obstacles.push(Block {
                center: Vec3::new(x, size.y / 2.0, z),
                size,
                yaw,
            });
        }

        Self {
            size: config.size,
            walls,
            obstacles,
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
        let floor = Vec3::new(self.size + 2.0, 0.2, self.size + 2.0);
        let floor_material = config
            .floor_material
            .clone()
            .unwrap_or_else(|| default_material("floor", 0.9));
        let obstacle_material = config
            .obstacle_material
            .clone()
            .unwrap_or_else(|| default_material("obstacle", 0.5));
        commands.spawn((
            Floor,
            Name::new("floor"),
            StaticGeom(
                GeomDef::new("floor", Shape::Box(floor), 0.0, floor_material)
                    .colored(Color::srgb(0.35, 0.37, 0.33)),
            ),
            Transform::from_xyz(0.0, -floor.y / 2.0, 0.0),
        ));
        let blocks = self
            .walls
            .iter()
            .map(|b| ("wall", b, Color::srgb(0.55, 0.55, 0.6)))
            .chain(
                self.obstacles
                    .iter()
                    .map(|b| ("obstacle", b, Color::srgb(0.7, 0.45, 0.25))),
            );
        for (name, block, color) in blocks {
            commands.spawn((
                Name::new(name),
                StaticGeom(
                    GeomDef::new(name, Shape::Box(block.size), 0.0, obstacle_material.clone())
                        .colored(color),
                ),
                Transform::from_translation(block.center)
                    .with_rotation(Quat::from_rotation_y(block.yaw)),
            ));
        }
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
                let layout = ArenaLayout::generate(seed.0, &config);
                layout.spawn(&mut commands, &config);
                commands.insert_resource(Arena(layout));
            },
        );
    }
}

fn default_material(id: &str, friction: f32) -> MaterialSpec {
    MaterialSpec {
        id: id.into(),
        density_kg_m3: 1000.0,
        friction,
        restitution: 0.0,
        source: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            let layout = ArenaLayout::generate(seed, &config);
            assert_eq!(layout.obstacles.len(), config.obstacle_count);
            for block in &layout.obstacles {
                let radius = block.size.xz().length() / 2.0;
                assert!(block.center.x.abs() + radius <= inner);
                assert!(block.center.z.abs() + radius <= inner);
                assert!(block.center.xz().length() - radius >= config.spawn_clearance);
            }
        }
    }
}
