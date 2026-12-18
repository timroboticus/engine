# engine (Rust module)

TODO: what this module is and its place in the architecture (see the root `docs/architecture.md`).

This module follows the root `CLAUDE.md` (outside-in rule, conventions). Rules here add to it.

## Commands

- `task check` — must pass before every commit (fmt, clippy `-D warnings`, tests).
- `task fmt` — format.

## Rules

- The public API is what `README.md` documents. Update it in the same change as the code.
- Other modules are dependencies pinned by git tag or version, never path dependencies.
- Performance-sensitive simulation goes into Bevy ECS systems; avoid per-entity allocation in hot loops.
- Simulation must stay deterministic for a given seed and run headless.
