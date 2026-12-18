use engine::bevy::prelude::*;
use engine::prelude::*;

fn main() {
    let seed = std::env::args()
        .skip_while(|a| a != "--seed")
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    App::new()
        .add_plugins((
            DefaultPlugins,
            SimPlugin { seed },
            ArenaPlugin::default(),
            ViewerPlugin,
        ))
        .run();
}
