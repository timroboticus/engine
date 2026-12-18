# engine (Rust module)

Simulation core: Bevy 0.20 + avian3d 0.8 physics, generated arenas, parts schema, wiring
validation, power/sensor/motor models, controller host, visuals.
Lowest layer in the root `docs/architecture.md`; `framework` builds robots on top of it.

This module follows the root `CLAUDE.md` (outside-in rule, conventions). Rules here add to it.

## Commands

- `task check`: must pass before every commit (fmt, clippy `-D warnings`, tests).
- `task fmt`: format.
- `cargo run --release --example arena -- --seed N`: view an arena.

## Rules

- The public API is what `README.md` documents. Update it in the same change as the code.
- Keep it generic: no robot-specific types here. Robot concepts belong in `framework`; real
  parts belong in a catalog (`parts`), never in engine code.
- A new kind of part = a new `Model` variant + its simulation in `circuit.rs` + validation rules
  in `assembly.rs` + a test in `tests/circuit.rs`.
- Model physics from datasheet quantities (stall torque, free speed, OCV curve, noise density),
  never tuned magic numbers.
- Everything must run headless (`headless_app`); rendering only via `ShapeVisual` + `ViewerPlugin`.
- Randomness only from `SimSeed` through a seeded RNG, so runs are reproducible.
- Physics logic runs in `FixedUpdate`/the physics schedule, never in `Update`.
- Before relying on a Bevy/avian API, check it in `~/.cargo/registry/src/*/avian3d-0.8.0` or
  `bevy_*-0.20.1`: these versions are newer than most training data.
- Headless tests: add plugins, then `app.finish(); app.cleanup();`, then `app.update()` per step.
  Without `finish()` avian panics on missing diagnostics resources.
- Joint stability (XPBD): keep `SUBSTEPS` ≥ 12, avoid colliders of jointed bodies overlapping,
  and avoid large inertia ratios between jointed bodies (e.g. very light wheels on a heavy chassis).
  Real small robots break that rule: use `Wheels` (simulated wheels on the chassis body) instead.
