use engine::bevy::prelude::*;
use engine::prelude::*;

/// `--seed N`, and `--terrain R` for uneven ground of roughness R from 0 to 1.
fn main() {
    let arg = |name: &str| {
        std::env::args()
            .skip_while(|a| a != name)
            .nth(1)
            .and_then(|s| s.parse::<f32>().ok())
    };
    let seed = arg("--seed").map_or(0, |s| s as u64);
    let config = ArenaConfig {
        terrain: arg("--terrain").map(TerrainConfig::rough),
        ..default()
    };
    App::new()
        .add_plugins((
            DefaultPlugins,
            SimPlugin { seed },
            ArenaPlugin { config },
            ViewerPlugin,
        ))
        .run();
}
