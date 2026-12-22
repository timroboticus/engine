# engine (Rust module)

Simulation core: Bevy 0.20 + MuJoCo 3.17 physics (mujoco-rs 7.2), generated arenas, parts schema, wiring
validation, power/sensor/motor models, controller host, robot cameras, visuals.
Lowest layer in the root `docs/architecture.md`; `framework` builds robots on top of it.

This module follows the root `CLAUDE.md` (outside-in rule, conventions). Rules here add to it.

## Commands

- `go-task check`: must pass before every commit (fmt, clippy `-D warnings`, tests).
- `go-task fmt`: format.
- `cargo run --release --example arena -- --seed N`: view an arena.

## Rules

- The public API is what `README.md` documents. Update it in the same change as the code.
- Keep it generic: no robot-specific types here. Robot concepts belong in `framework`; real
  parts belong in a catalog (`parts`), never in engine code.
- A new kind of part = a new `Model` variant + its simulation in `src/circuit/` + validation rules
  in `assembly.rs` + a test in `tests/circuit.rs`.
- Model physics from datasheet quantities (stall torque, free speed, OCV curve, noise density),
  never tuned magic numbers.
- Everything must run headless (`headless_app`); rendering only via `ShapeVisual` + `ViewerPlugin`.
- Randomness only from `SimSeed` through a seeded RNG, so runs are reproducible.
- Physics logic runs in `FixedUpdate`/the physics schedule, never in `Update`.
- Before relying on a Bevy/MuJoCo API, check it in `~/.cargo/registry/src/*/mujoco-rs-7.2.1*`
  (builder methods are macro-generated: read the examples and tests there) or `bevy_*-0.20.1`:
  these versions are newer than most training data.
- Headless tests: add plugins, then `app.finish(); app.cleanup();`, then `app.update()` per step.
- Robot cameras (`src/camera/`) are a GPU ray tracer of our own, separate from the viewer. Light is in
  real units (lux, candela), sensor levels follow the part's calibration. `src/camera/tests.rs`
  compares with measurements and needs a GPU (`mesa-vulkan-drivers` gives a software one). After
  touching it, look at the pictures of `cargo run --release --example camera -- DIR`.
- MuJoCo is Z-up; everything public is Bevy's Y-up. Convert only through `src/mj.rs`.
- Physics must stay physical: real masses, real joints, inertia of gear trains as joint
  `armature`, friction as `frictionloss`. No hidden supports, no fake masses, no shortcuts that
  replace a joint; if something is unstable, fix the model or the step size.
