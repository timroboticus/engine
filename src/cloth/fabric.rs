//! Fabrics as numbers that a textile lab measures. Sources and estimates are listed in the README.

/// A fabric, by the quantities of the Kawabata evaluation system (KES-F) and a scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Fabric {
    pub name: &'static str,
    /// Mass per area.
    pub g_per_m2: f32,
    /// At 0.5 gf/cm² (49 Pa), KES-FB3's T0.
    pub thickness_m: f32,
    /// At 50 gf/cm² (4.9 kPa), KES-FB3's Tm.
    pub pressed_thickness_m: f32,
    /// Force per width for a strain of 1, from the start of the tensile curve (N/m).
    pub stretch_n_per_m: f32,
    /// Bending rigidity per width, KES-FB2's B (N·m; 1 gf·cm²/cm = 9.81e-5 N·m).
    pub bending_n_m: f32,
    /// Against itself and other fabric. Against other things the higher of the two counts, as for
    /// rigid bodies.
    pub friction: f32,
}

impl Fabric {
    /// Single jersey of cotton, as in T-shirts.
    pub const COTTON_JERSEY: Fabric = Fabric {
        name: "cotton jersey",
        g_per_m2: 170.0,
        thickness_m: 0.0007,
        pressed_thickness_m: 0.0005,
        stretch_n_per_m: 1500.0,
        bending_n_m: 2.0e-6,
        friction: 0.6,
    };
    /// Cotton terry with loops on both sides, as in bath towels.
    pub const TERRY: Fabric = Fabric {
        name: "cotton terry",
        g_per_m2: 500.0,
        thickness_m: 0.004,
        pressed_thickness_m: 0.0025,
        stretch_n_per_m: 8000.0,
        bending_n_m: 3.0e-5,
        friction: 0.7,
    };
    /// Heavy polyester fleece, as in throws (0.8 kg for 1.3 × 1.5 m).
    pub const FLEECE: Fabric = Fabric {
        name: "polyester fleece",
        g_per_m2: 410.0,
        thickness_m: 0.003,
        pressed_thickness_m: 0.0018,
        stretch_n_per_m: 1000.0,
        bending_n_m: 1.5e-5,
        friction: 0.6,
    };
    /// 13 oz denim (1 oz/yd² = 33.9 g/m²), as in jeans.
    pub const DENIM: Fabric = Fabric {
        name: "denim",
        g_per_m2: 441.0,
        thickness_m: 0.0009,
        pressed_thickness_m: 0.0007,
        stretch_n_per_m: 20000.0,
        bending_n_m: 4.0e-5,
        friction: 0.6,
    };
    /// Cotton percale, as in pillowcases and sheets.
    pub const PERCALE: Fabric = Fabric {
        name: "cotton percale",
        g_per_m2: 120.0,
        thickness_m: 0.0003,
        pressed_thickness_m: 0.00022,
        stretch_n_per_m: 10000.0,
        bending_n_m: 1.0e-5,
        friction: 0.5,
    };
    /// Knitted cotton blend with a terry sole, as in socks.
    pub const SOCK_KNIT: Fabric = Fabric {
        name: "sock knit",
        g_per_m2: 450.0,
        thickness_m: 0.002,
        pressed_thickness_m: 0.0012,
        stretch_n_per_m: 800.0,
        bending_n_m: 1.0e-5,
        friction: 0.7,
    };
    /// Cotton waffle or plain weave, as in dish towels.
    pub const DISH_TOWEL: Fabric = Fabric {
        name: "cotton dish towel",
        g_per_m2: 250.0,
        thickness_m: 0.0012,
        pressed_thickness_m: 0.0008,
        stretch_n_per_m: 8000.0,
        bending_n_m: 1.0e-5,
        friction: 0.6,
    };
    /// A padded jacket: nylon shell, polyester fill and lining as one layer (0.8 kg for a jacket).
    pub const PADDED: Fabric = Fabric {
        name: "padded nylon",
        g_per_m2: 730.0,
        thickness_m: 0.008,
        pressed_thickness_m: 0.003,
        stretch_n_per_m: 10000.0,
        bending_n_m: 2.0e-4,
        friction: 0.4,
    };
    /// Wool knit, as in scarves.
    pub const WOOL_KNIT: Fabric = Fabric {
        name: "wool knit",
        g_per_m2: 375.0,
        thickness_m: 0.003,
        pressed_thickness_m: 0.0018,
        stretch_n_per_m: 600.0,
        bending_n_m: 1.0e-5,
        friction: 0.7,
    };

    /// Pressure per thinning (Pa/m), between KES-FB3's two points.
    pub fn compression_pa_per_m(&self) -> f32 {
        4851.0 / (self.thickness_m - self.pressed_thickness_m)
    }

    /// The fibres themselves, which don't give: a third of the thickness at rest (est.).
    pub fn solid_thickness_m(&self) -> f32 {
        self.thickness_m / 3.0
    }
}
