# engine

Simulation core for the robots platform: Bevy + avian3d physics, generated arenas, a schema for
real-world parts, wiring validation, power/sensor/motor models, a microcontroller program host and
visuals. It is generic: nothing here knows about specific robots (`framework`) or specific parts
(`parts`, or your own catalog).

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
- `ArenaConfig`: floor size, walls, obstacle count/size range, spawn clearance around the origin,
  optional `floor_material` / `obstacle_material`. `surface(&material)` gives friction + restitution.
- `ArenaLayout::generate(seed, &config)`: deterministic layout (`walls`, `obstacles` as `Block`s).
- `ArenaPlugin { config }`: spawns floor, walls and obstacles from `SimSeed` as static colliders;
  inserts the layout as the `Arena` resource.

### Parts catalog (`catalog`)
- `PartCatalog`: parts and materials by id. `load_dir(dir)` reads `dir/materials.ron` and
  `dir/parts/*.ron`; `add_part_ron`, `add_materials_ron` and `merge` combine catalogs.
- `PartSpec` (one RON file per part): id, name, manufacturer, `datasheet`, `notes`, `mass_kg`,
  `size_m`, `material`, `pins`, `power` requirements and a behaviour `model`.
- `Pin`: `PowerIn`, `PowerOut(Battery | Regulated{..})`, `Signal{dir, level, pwm}`,
  `I2c{address, level}`, `Motor`. `Level` is `Fixed{high_v, max_in_v, min_high_v}` or
  `Rail("PIN")` (follows that power pin).
- `Model`: `Passive`, `Battery`, `Microcontroller`, `RangeSensor`, `Imu`, `Encoder`, `DcMotor`,
  `MotorDriver`, `LevelShifter`. These are the behaviours the engine simulates; a new kind of
  part needs a new model here.
- `Material { id, density_kg_m3, friction, restitution }`.

### Wiring (`assembly`)
- `Assembly { parts: [(name, part)], wires: [("a.PIN", "b.PIN")] }`.
- `Netlist::build(&assembly, &catalog) -> (Option<Netlist>, Report)`: validates like an engineer
  would. Errors (no netlist): unpowered parts, voltages out of range, 5 V signals into 3.3 V pins,
  output conflicts, I2C address clashes, devices not reachable from the microcontroller, driver
  inputs not driven, PWM on non-PWM pins or too many PWM channels, motors without a driver.
  Warnings: brown-out on a low battery, regulator/battery current at peak, motors above rated
  voltage, stall current above the driver rating, weak logic highs.
- `Report`/`Issue`/`IssueSeverity`; `Report` prints one line per issue.

### Circuit (`circuit`)
- `Circuit::new(netlist, controller)`: put it on the chassis body. Mount the physical parts with
  `mount_range_sensor(name, local)` (looks along local −Z), `mount_imu`, `mount_motor(name, wheel,
  axis)` (wheel on a joint), `mount_motor_on_wheel(name, index)` (an entry of the chassis'
  `Wheels`) and `mount_encoder(name, motor)`; `add_body` for other bodies of the robot;
  `set_battery_soc`. Public `state: CircuitState` (power, battery V/A/SoC, sensor readings, rays,
  motor V/A/torque/speed) and `outputs` (pin levels).
- Every fixed step: sensors sample at their rate (ray-cast cones, IMU from body motion, encoder
  counts) with seeded noise; the controller ticks at the MCU loop rate while powered; DC motors
  apply torque from their driver's state (V = ±duty·Vm, back-EMF, current limit) to the wheel and
  the reverse to the chassis; then the power net is solved and batteries drain.
- `Controller` trait: `tick(&mut self, io: &mut McuIo)`, optional `reset()` on power-up.
- `McuIo`: `range_m(device)`, `imu(device)`, `encoder_count(device)` (only if the device is wired
  to the MCU and powered), `digital_write(pin, high)`, `pwm_write(pin, duty)`, `radio(channel)`,
  `time_s`, `dt_s`.
- `Radio { channels }`: host input the MCU can read, like an RC receiver.
- `DcMotorParams::from_model`: motor constants; `reflected_inertia_kg_m2` belongs on the wheel.

### Wheels (`wheel`)
- `Wheels::new(vec![Wheel::new(collider, center, axis, radius, friction, spin_inertia)])`: put it
  on the chassis. Each wheel's `collider` is a frictionless sphere child of the chassis (it
  carries the load); the engine simulates the wheel's spin and tire forces (slip against grip,
  friction circle with the measured normal load, friction averaged with the ground's).
  Use this for real, light wheels: jointed wheel bodies far lighter than the chassis are unstable.
- Drive a wheel by adding to `drive_torque_nm` each step (motors mounted with
  `mount_motor_on_wheel` do this); read `spin_rad_s`, `angle_rad`, `load_n`. Positive spin is
  right-handed about `axis`.

### Motors (`motor`)
- `WheelMotor { target_speed, max_torque }`: put next to a `RevoluteJoint`; drives it at
  `target_speed` rad/s about its hinge axis, limited to `max_torque` N·m (≤ 0 disables it).

### Visuals (`visual`)
- `ShapeVisual { shape: VisualShape, color }`: how an entity looks. Ignored when headless.
- `ViewerPlugin`: needs `DefaultPlugins`. Meshes for `ShapeVisual`s, lighting, chase camera,
  range-sensor rays, and a HUD with the followed robot's circuit telemetry.
- `WheelVisual { index }`: on a child of a body with `Wheels`; placed at and turned with that
  wheel (model its children with the spin axis along local Y).
- `CameraTarget`: marker; the viewer camera follows this entity. Add `ChaseCamera { distance_m,
  height_m }` next to it to change how far behind and above (default 4 m and 2.5 m).

## Conventions

- Units: meters, kilograms, seconds, radians. +Y is up, −Z is forward.

## Usage

```toml
[dependencies]
engine = { git = "https://github.com/timroboticus/engine", tag = "v0.3.1" }
bevy = "0.20.1"
```

```sh
cargo run --release --example arena -- --seed 3
```

## Development

```sh
task check   # fmt, clippy, tests
```
