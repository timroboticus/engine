//! Garments in the viewer: one mesh each, moved with the cloth.

use bevy::asset::RenderAssetUsages;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;

use super::{ClothShape, Garment};

fn normals(shape: &ClothShape) -> Vec<[f32; 3]> {
    let mut sum = vec![Vec3::ZERO; shape.points.len()];
    for t in shape.triangles.iter() {
        let [a, b, c] = t.map(|i| shape.points[i as usize]);
        let n = (b - a).cross(c - a);
        for &i in t {
            sum[i as usize] += n;
        }
    }
    sum.iter().map(|n| n.normalize_or(Vec3::Y).into()).collect()
}

fn positions(shape: &ClothShape) -> Vec<[f32; 3]> {
    shape.points.iter().map(|p| (*p).into()).collect()
}

#[allow(clippy::type_complexity)]
pub(crate) fn show_cloth(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    new: Query<(Entity, &ClothShape, &Garment), Without<Mesh3d>>,
    moved: Query<(&ClothShape, &Mesh3d), Changed<ClothShape>>,
) {
    for (entity, shape, garment) in &new {
        let indices = shape.triangles.iter().flatten().copied().collect();
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions(shape))
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals(shape))
        .with_inserted_indices(Indices::U32(indices));
        let look = StandardMaterial {
            base_color: garment.color,
            perceptual_roughness: 0.95,
            double_sided: true,
            cull_mode: None,
            ..default()
        };
        commands.entity(entity).insert((
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(materials.add(look)),
        ));
    }
    for (shape, mesh) in &moved {
        if let Some(mut mesh) = meshes.get_mut(&mesh.0) {
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions(shape));
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals(shape));
        }
    }
}
