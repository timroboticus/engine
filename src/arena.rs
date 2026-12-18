use avian3d::prelude::*;
use bevy::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::catalog::Material;
use crate::sim::SimSeed;
use crate::visual::{ShapeVisual, VisualShape};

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
    /// Friction and restitution of the floor, and of walls and obstacles. Avian defaults if `None`.
    pub floor_material: Option<Material>,
    pub obstacle_material: Option<Material>,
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
}

/// Spawns a floor, walls and obstacles generated from [`SimSeed`] as static colliders.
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
                spawn_arena(&mut commands, &layout, &config);
                commands.insert_resource(Arena(layout));
            },
        );
    }
}

/// Friction and restitution components for a material.
pub fn surface(material: &Material) -> (Friction, Restitution) {
    (
        Friction::new(material.friction),
        Restitution::new(material.restitution),
    )
}

fn spawn_arena(commands: &mut Commands, layout: &ArenaLayout, config: &ArenaConfig) {
    let floor = Vec3::new(layout.size + 2.0, 0.2, layout.size + 2.0);
    let floor_surface = config
        .floor_material
        .as_ref()
        .map_or((Friction::new(0.9), Restitution::default()), surface);
    let obstacle_surface = config
        .obstacle_material
        .as_ref()
        .map_or((Friction::default(), Restitution::default()), surface);
    commands.spawn((
        Name::new("floor"),
        RigidBody::Static,
        Collider::cuboid(floor.x, floor.y, floor.z),
        floor_surface,
        Transform::from_xyz(0.0, -floor.y / 2.0, 0.0),
        ShapeVisual::new(VisualShape::Cuboid(floor), Color::srgb(0.35, 0.37, 0.33)),
    ));
    let blocks = layout
        .walls
        .iter()
        .map(|b| ("wall", b, Color::srgb(0.55, 0.55, 0.6)))
        .chain(
            layout
                .obstacles
                .iter()
                .map(|b| ("obstacle", b, Color::srgb(0.7, 0.45, 0.25))),
        );
    for (name, block, color) in blocks {
        commands.spawn((
            Name::new(name),
            RigidBody::Static,
            Collider::cuboid(block.size.x, block.size.y, block.size.z),
            obstacle_surface,
            Transform::from_translation(block.center)
                .with_rotation(Quat::from_rotation_y(block.yaw)),
            ShapeVisual::new(VisualShape::Cuboid(block.size), color),
        ));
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
