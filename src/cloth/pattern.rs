//! Garments as sewing patterns: panels on a square grid, cut into triangles. A garment of two layers has
//! its front and back sewn together along the outline, except where it is open.

use std::collections::BTreeMap;

use bevy::prelude::*;

use super::Fabric;

/// What a garment is. Sizes are those of an adult's, laid flat.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GarmentKind {
    /// 0.54 m wide, 0.72 m long, short sleeves; cotton jersey.
    TShirt,
    /// 0.54 m across the hips, 1.02 m long; denim.
    Trousers,
    /// A tube 0.09 × 0.24 m, flat; sock knit.
    Sock,
    /// 0.7 × 1.4 m; terry.
    BathTowel,
    /// 0.5 × 0.9 m; terry.
    HandTowel,
    /// 0.45 × 0.7 m; cotton.
    DishTowel,
    /// A throw, 1.3 × 1.5 m; fleece.
    Blanket,
    /// 0.5 × 0.6 m, open at one end; percale.
    Pillowcase,
    /// 0.56 m wide, 0.70 m long, long sleeves, zipped; padded.
    Jacket,
    /// 0.25 × 1.6 m; wool knit.
    Scarf,
}

impl GarmentKind {
    pub const ALL: [GarmentKind; 10] = [
        Self::TShirt,
        Self::Trousers,
        Self::Sock,
        Self::BathTowel,
        Self::HandTowel,
        Self::DishTowel,
        Self::Blanket,
        Self::Pillowcase,
        Self::Jacket,
        Self::Scarf,
    ];

    pub fn fabric(self) -> Fabric {
        match self {
            Self::TShirt => Fabric::COTTON_JERSEY,
            Self::Trousers => Fabric::DENIM,
            Self::Sock => Fabric::SOCK_KNIT,
            Self::BathTowel | Self::HandTowel => Fabric::TERRY,
            Self::DishTowel => Fabric::DISH_TOWEL,
            Self::Blanket => Fabric::FLEECE,
            Self::Pillowcase => Fabric::PERCALE,
            Self::Jacket => Fabric::PADDED,
            Self::Scarf => Fabric::WOOL_KNIT,
        }
    }

    pub(crate) fn cut(self) -> Cut {
        let sheet = |w, h, s| Cut {
            spacing_m: s,
            cells: (w, h),
            panels: vec![(0, 0, w, h)],
            openings: Vec::new(),
            layers: 1,
        };
        match self {
            Self::TShirt => Cut {
                spacing_m: 0.06,
                cells: (15, 12),
                panels: vec![(0, 9, 3, 12), (3, 0, 12, 12), (12, 9, 15, 12)],
                openings: vec![
                    (3, 0, 12, 0),
                    (6, 12, 9, 12),
                    (0, 9, 0, 12),
                    (15, 9, 15, 12),
                ],
                layers: 2,
            },
            Self::Trousers => Cut {
                spacing_m: 0.06,
                cells: (9, 17),
                panels: vec![(0, 0, 4, 12), (5, 0, 9, 12), (0, 12, 9, 17)],
                openings: vec![(0, 17, 9, 17), (0, 0, 4, 0), (5, 0, 9, 0)],
                layers: 2,
            },
            Self::Sock => Cut {
                spacing_m: 0.03,
                cells: (3, 8),
                panels: vec![(0, 0, 3, 8)],
                openings: vec![(0, 8, 3, 8)],
                layers: 2,
            },
            Self::Jacket => Cut {
                spacing_m: 0.07,
                cells: (24, 10),
                panels: vec![(0, 8, 8, 10), (8, 0, 16, 10), (16, 8, 24, 10)],
                openings: vec![
                    (8, 0, 16, 0),
                    (10, 10, 14, 10),
                    (0, 8, 0, 10),
                    (24, 8, 24, 10),
                ],
                layers: 2,
            },
            Self::Scarf => sheet(5, 32, 0.05),
            Self::BathTowel => sheet(10, 20, 0.07),
            Self::HandTowel => sheet(10, 18, 0.05),
            Self::DishTowel => sheet(9, 14, 0.05),
            Self::Blanket => sheet(13, 15, 0.1),
            Self::Pillowcase => Cut {
                spacing_m: 0.05,
                cells: (10, 12),
                panels: vec![(0, 0, 10, 12)],
                openings: vec![(0, 12, 10, 12)],
                layers: 2,
            },
        }
    }
}

/// Rectangles in cells, `(x0, y0, x1, y1)`; openings are segments along the outline, in grid points.
pub(crate) struct Cut {
    pub spacing_m: f32,
    pub cells: (u32, u32),
    pub panels: Vec<(u32, u32, u32, u32)>,
    pub openings: Vec<(u32, u32, u32, u32)>,
    pub layers: u32,
}

/// A garment cut into triangles.
#[derive(Clone, Debug)]
pub(crate) struct Pattern {
    /// Where each point lies on the flat pattern, centred.
    pub flat: Vec<Vec2>,
    /// 0 for the front or a single layer, 1 for the back; points on a seam belong to the front.
    pub layer: Vec<u8>,
    pub mass_kg: Vec<f32>,
    pub triangles: Vec<[u32; 3]>,
    /// Edges with their length.
    pub edges: Vec<([u32; 2], f32)>,
    /// An edge between two triangles of one layer and the points across from it: `[a, b, c, d]`, where
    /// `a`–`b` is the edge.
    pub hinges: Vec<[u32; 4]>,
    pub spacing_m: f32,
}

impl Cut {
    fn filled(&self, x: i64, y: i64) -> bool {
        self.panels.iter().any(|&(x0, y0, x1, y1)| {
            x >= x0 as i64 && x < x1 as i64 && y >= y0 as i64 && y < y1 as i64
        })
    }

    fn open(&self, x: u32, y: u32) -> bool {
        self.openings.iter().any(|&(x0, y0, x1, y1)| {
            if y0 == y1 {
                y == y0 && x > x0 && x < x1
            } else {
                x == x0 && y > y0 && y < y1
            }
        })
    }

    pub fn pattern(&self, fabric: &Fabric) -> Pattern {
        let (nx, ny) = self.cells;
        let (x, y) = (nx as i64, ny as i64);
        let around = |i: i64, j: i64| [(i - 1, j - 1), (i, j - 1), (i - 1, j), (i, j)];
        let mut index = BTreeMap::new();
        let mut flat = Vec::new();
        let mut layer = Vec::new();
        let center = Vec2::new(nx as f32, ny as f32) * self.spacing_m / 2.0;
        for l in 0..self.layers {
            for j in 0..=y {
                for i in 0..=x {
                    let cells = around(i, j).map(|(a, b)| self.filled(a, b));
                    if !cells.iter().any(|&c| c) {
                        continue;
                    }
                    let edge = !cells.iter().all(|&c| c);
                    let seam = edge && !self.open(i as u32, j as u32);
                    if l > 0 && seam {
                        index.insert((l, i, j), index[&(0, i, j)]);
                        continue;
                    }
                    index.insert((l, i, j), flat.len() as u32);
                    flat.push(Vec2::new(i as f32, j as f32) * self.spacing_m - center);
                    layer.push(l as u8);
                }
            }
        }
        let mut triangles = Vec::new();
        let mut tri_layer = Vec::new();
        for l in 0..self.layers {
            for j in 0..y {
                for i in 0..x {
                    if !self.filled(i, j) {
                        continue;
                    }
                    let v = |a, b| index[&(l, a, b)];
                    let (p00, p10, p01, p11) = (v(i, j), v(i + 1, j), v(i, j + 1), v(i + 1, j + 1));
                    let mut pair = if (i + j) % 2 == 0 {
                        [[p00, p10, p11], [p00, p11, p01]]
                    } else {
                        [[p00, p10, p01], [p10, p11, p01]]
                    };
                    if l > 0 {
                        for t in &mut pair {
                            t.swap(1, 2);
                        }
                    }
                    triangles.extend(pair);
                    tri_layer.extend([l, l]);
                }
            }
        }
        let mut mass_kg = vec![0.0; flat.len()];
        let mut sides: BTreeMap<[u32; 2], Vec<(u32, u32)>> = BTreeMap::new();
        for (t, l) in triangles.iter().zip(&tri_layer) {
            let [a, b, c] = t.map(|v| flat[v as usize]);
            let area = (b - a).perp_dot(c - a).abs() / 2.0;
            for v in t {
                mass_kg[*v as usize] += area / 3.0 * fabric.g_per_m2 / 1000.0;
            }
            for k in 0..3 {
                let (p, q, r) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                sides.entry([p.min(q), p.max(q)]).or_default().push((r, *l));
            }
        }
        let edges = sides
            .keys()
            .map(|&[a, b]| ([a, b], flat[a as usize].distance(flat[b as usize])))
            .collect();
        let hinges = sides
            .iter()
            .filter_map(|(&[a, b], across)| match across[..] {
                [(c, l), (d, m)] if l == m => Some([a, b, c, d]),
                _ => None,
            })
            .collect();
        Pattern {
            flat,
            layer,
            mass_kg,
            triangles,
            edges,
            hinges,
            spacing_m: self.spacing_m,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn garments_are_a_few_hundred_points_and_weigh_what_real_ones_do() {
        for kind in GarmentKind::ALL {
            let p = kind.cut().pattern(&kind.fabric());
            let mass: f32 = p.mass_kg.iter().sum();
            assert!(p.flat.len() <= 300, "{kind:?}: {} points", p.flat.len());
            let (low, high) = match kind {
                GarmentKind::TShirt => (0.12, 0.25),
                GarmentKind::Trousers => (0.4, 0.8),
                GarmentKind::Jacket => (0.6, 1.2),
                GarmentKind::Scarf => (0.1, 0.25),
                GarmentKind::Sock => (0.01, 0.05),
                GarmentKind::BathTowel => (0.4, 0.7),
                GarmentKind::Blanket => (0.6, 1.0),
                GarmentKind::DishTowel => (0.05, 0.1),
                _ => (0.03, 0.4),
            };
            assert!(mass > low && mass < high, "{kind:?}: {mass} kg");
        }
    }

    #[test]
    fn a_shirt_is_sewn_but_open_at_neck_hem_and_sleeves() {
        let p = GarmentKind::TShirt.cut().pattern(&Fabric::COTTON_JERSEY);
        let back = p.layer.iter().filter(|&&l| l == 1).count();
        let front = p.layer.len() - back;
        assert!(back > 0 && back < front);
        // Every edge of the outline that isn't open has triangles of both layers.
        let mut count: BTreeMap<[u32; 2], usize> = BTreeMap::new();
        for t in &p.triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *count.entry([a.min(b), a.max(b)]).or_default() += 1;
            }
        }
        let loose = count.values().filter(|&&n| n == 1).count();
        // Hem (9 cells), neck (3) and two sleeves (3 each), front and back.
        assert_eq!(loose, 2 * (9 + 3 + 3 + 3));
    }
}
