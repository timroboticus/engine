# engine

Simulation core for the robots platform: Bevy + avian3d physics, generated arenas, joint motors
and visuals. It is generic: nothing here knows about specific robots (that's `framework`).

## Public API

Everything other modules and users may rely on. If it's not listed here, it's internal.

- `engine::avian3d`: re-exported physics. Use it instead of depending on avian yourself.
- `engine::bevy`: re-exported Bevy. Bevy's derive macros (`#[derive(Component)]`, ...) need a
  crate named `bevy` in *your* `Cargo.toml`, so also add `bevy = "0.20.1"` (Cargo unifies them).
- `prelude::*` brings in everything below.

### Simulation (`sim`)
- `SimPlugin { seed }`: avian3d physics on a fixed 60 Hz step (`TIMESTEP_HZ`) with `SUBSTEPS`
  XPBD substeps, gravity −9.81 Y,
  transform interpolation, motors. Inserts `SimSeed`.
- `headless_app(seed) -> App`: no window/renderer; each `update()` is one physics step.
  Add your plugins, then call `app.finish(); app.cleanup();` before the first `update()`.

### Arena (`arena`)
- `ArenaConfig`: floor size, walls, obstacle count/size range, spawn clearance around the origin.
- `ArenaLayout::generate(seed, &config)`: deterministic layout (`walls`, `obstacles` as `Block`s).
- `ArenaPlugin { config }`: spawns floor, walls and obstacles from `SimSeed` as static colliders;
  inserts the layout as the `Arena` resource.

### Motors (`motor`)
- `WheelMotor { target_speed, max_torque }`: put next to a `RevoluteJoint`; drives it at
  `target_speed` rad/s about its hinge axis, limited to `max_torque` N·m (≤ 0 disables it).

### Visuals (`visual`)
- `ShapeVisual { shape: VisualShape, color }`: how an entity looks. Ignored when headless.
- `ViewerPlugin`: needs `DefaultPlugins`. Meshes for `ShapeVisual`s, lighting, chase camera.
- `CameraTarget`: marker; the viewer camera follows this entity.

## Conventions

- Units: meters, kilograms, seconds, radians. +Y is up, −Z is forward.

## Usage

```toml
[dependencies]
engine = { git = "https://github.com/timroboticus/engine", tag = "v0.1.1" }
bevy = "0.20.1"
```

```sh
cargo run --release --example arena -- --seed 3
```

## Development

```sh
task check   # fmt, clippy, tests
```
