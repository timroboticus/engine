# engine

Simulation core for the robots platform: [MuJoCo](https://mujoco.org) rigid-body physics driven
from Bevy, generated arenas, a schema for real-world parts, wiring validation, power/sensor/motor models, a microcontroller program host, cameras that see
realistic light, and visuals. It is generic: nothing here knows about specific robots (`framework`) or specific parts
(`parts`, or your own catalog).

## Public API

Everything other modules and users may rely on. If it's not listed here, it's internal.

- `engine::mujoco`: our re-exported [MuJoCo bindings](https://github.com/timroboticus/mujoco-sys), for reading the compiled model
  (`Physics::model`). Scenes are built with `scene`, not with MuJoCo directly.
- `engine::bevy`: re-exported Bevy. Bevy's derive macros (`#[derive(Component)]`, ...) need a
  crate named `bevy` in *your* `Cargo.toml`, so also add it (see Usage). Cargo unifies the two: engine
  turns on what the viewer needs, so leave out Bevy's default features unless you use them.
- `prelude::*` brings in everything below, except catalog details that only parts need
  (`engine::catalog`).

### Simulation (`sim`)
- `SimPlugin { seed }`: MuJoCo physics (implicit-fast integrator, elliptic friction cones,
  gravity −9.81 Y) at `PHYSICS_HZ` (960 Hz), advanced 16 steps per fixed 60 Hz update
  (`TIMESTEP_HZ`). Circuits run inside each physics step. Things at rest sleep until something touches
  them, so a full room costs little; robots, meaning trees with a `Circuit`, never do
  (`Physics::asleep(body)`). Contacts are hard: a time constant of 4 steps and impedance 0.95–0.99, so
  that a light link pushed hard stays within a millimetre of what it touches (MuJoCo's default let a leg
  go 2–3 cm into furniture). Inserts `SimSeed` and `Physics`.
- `Physics`: the compiled world. `time_s()`, `body_velocity(entity) -> (linear, angular)`
  (with what the body was shoved by since the last step),
  `model()`, `touching(root) -> entities` (what a body tree touched during the last update: other
  trees' roots and static geoms, including the floor), `touching_itself(root) -> (body, body)` pairs
  of one tree's own bodies that touched, `bodies_touching(root) -> (body, entity)` pairs of one of its bodies and the static geom
  or other tree that it touches now, `overlaps(depth_m) -> (geom, geom, depth_m, contact)` solid shapes of
  different trees, or of a tree and a static geom, inside each other by more than `depth_m` whatever the contact
  filters say, deepest first, and whether MuJoCo has a contact between them (things must never pass through each
  other: a test can ask this of any world), `penetrations(tolerance_m)` the same and also static geoms inside each
  other, to check what a generator built (static geoms are named `static/<name>/<entity bits>` in the model), `push_on(body) -> N` the sum of the pushes on one body now, `hinge(root, body_name) -> (angle, velocity)` in rad and
  rad/s, 0 in the pose in which the body is defined; set `physics_hz` before the first
  update to change the rate, to a multiple of 60 (anything else panics).
- `PhysicsStep`: the system set of the physics step in `FixedUpdate`. What spawns or shoves things goes
  `.before(PhysicsStep)`, what reads where they got to `.after(PhysicsStep)`; otherwise Bevy picks the order. The
  dirt and the cameras' pictures of the step are part of it.
- `start_penetrations(world, tolerance_m) -> (geom, geom, depth_m)`: `penetrations` of the body trees and static
  geoms in a `World` of their own, as spawned and with joints where they start, without simulating: for a
  generator to check what it made before it is used. A few milliseconds for a furnished room.
- `headless_app(seed) -> App`: no window/renderer; each `update()` is one fixed step (1/60 s).
  Single-threaded: to use more cores, run more apps (one per thread). Add your plugins, then call `app.finish(); app.cleanup();` before the first `update()`.
- `reseed(&mut World, seed)`: restarts the randomness, to run another episode in the same world. With
  the old trees and static geoms despawned, it matches a fresh app to the last bit.
- Needs nothing installed: MuJoCo (4.2) is downloaded at build time (hash-pinned) and linked
  statically.
- `SpareBodies(n)` (resource, 0 by default): every compiled world gets `n` spare bodies, and a tree that is one free
  body with one box, sphere or cylinder (no mesh, no `grips` or `pad`, no `Circuit`, no `Catches`) takes one when it is
  spawned, without the world being compiled again. Despawning such a tree gives its body back, also if it was
  compiled as an ordinary one. MuJoCo compiles in a time that grows with the square of the bodies, so in a world of
  2000 boxes one more costs about 680 ms compiled and under 10 ms with a spare (`cargo run --release --example
  spawn_cost`). Anything else that is spawned or despawned, or more trees than there are spares, compiles the world
  as before, with `n` new spares; everything keeps its motion. `Physics::spares()` says how many are left. A body
  in a spare moves as a compiled one does (to 0.1 mm over 1.5 s of tumbling), but not to the last bit, and worlds
  with spares don't match worlds without. In the model its body and geom keep the spare's name (`spare/N`, or that
  of the tree compiled there), which is what `overlaps` reports. Spares wait asleep 5 m below the middle of the
  world, touch nothing and are skipped by rays.
- `Physics::shove(body, by_mps)`: adds to the velocity of a body that moves freely, and wakes it.
- `Physics::place(body, at, velocity_mps, turn_rad_s)`: puts a body that moves freely somewhere else, moving and turning
  as told (world frame), at the next physics step. For what something outside this world moves, such as another
  physics engine: call it before `PhysicsStep`, also for a body spawned in the same step.
- `Physics::push(body, force_n, at)` and `Physics::twist(body, torque_nm)`: a force at a point (world frame) and a
  torque on any body during the next physics step (1/60 s). They add up and wake what sleeps. Call them in
  `FixedUpdate`, `.before(PhysicsStep)`, in every step to keep pushing: from `Update` the push would depend on the
  frame rate.
- `Physics::refused() -> Option<&str>`: why MuJoCo did not compile the trees and geoms that are in the world now (a
  body without mass, for example). Nothing panics: the world goes on as it was compiled last, without what was added
  since, and compiles again once what is at fault is despawned. To ask before spawning into a running world, build
  the scene in a `World` of its own and call `export_mjcf`, which returns the same error.
- `export_mjcf(&mut World) -> Result<String, String>`: everything in the world in MuJoCo's XML format, for other
  simulators. Names start with the entity's number and `/`.

### Weather (`weather`)
- Resource `Weather { wind_mps, gusts, visibility_m, floor_friction }`: calm and clean by default, which costs
  nothing. Change it at any time, but set `floor_friction` before the floor is spawned.
- `wind_mps` is the mean, the same everywhere; `gusts` is their standard deviation as a share of it (0.2
  outdoors), for both horizontal directions. `Air::wind_mps` is the wind right now. It pushes every body by the area
  that its geoms show it (drag coefficient 1.05, or 0.47 for spheres), in every physics step. Things without a
  `Circuit` that rest are left alone while that is too little to slide them or tip them over, so that they sleep. It also cools
  computers.
- `visibility_m`: dust in the air. Range sensors with `optical: true` and depth cameras see less far,
  others don't notice. Pictures are veiled by light that the dust scatters.
- `floor_friction`: of a dusty floor. It counts alone for everything that touches a `Floor`. Otherwise the
  higher friction of two surfaces counts.
- Not modelled: shelter behind walls or other bodies, less wind near the ground, vertical gusts, lift, drag
  in calm air, dust that settles on fans, false echoes from dust, and dust that hides printed tags. Dust on lenses
  is one of the [imperfections](#imperfect-hardware-imperfect).

### Imperfect hardware (`imperfect`)
Resource `Imperfections { bounce, sensor_bias, bus, gear_play, lens_dust }`: ways in which real hardware falls short.
All are off by default, and then a world gives the same signals to the last bit. Set it before the arena and robots are
spawned. Each draws its random numbers from a stream of its own (`ImperfectRng`, restarted by `reseed`), so turning one
on changes nothing else. ADR 0038 in the project root has the reasons and the numbers.

- `bounce`: contacts bounce as the materials' `restitution` says. A contact is a damped spring that only pushes:
  `damping_ratio(e)` is the damping ratio that sends things back with `e` of their speed, and `restitution(ζ)` the
  other way. `contact(e)` gives its stiffness and damping, those of a time constant τ = max(4 steps, 3 steps / ζ),
  so that a contact is never softer than without bounce. They go to MuJoCo in its direct form, which gives two
  shapes the larger stiffness and the larger damping of the two: `mixed_restitution(a, b)`, about the lower of the
  two. Grip pads count as materials that don't bounce. A dropped ball comes back within 25 % of e² of its height.
- `sensor_bias`: IMUs get a bias when switched on, one that moves with their temperature (the part's in `Health`),
  and one that wanders (a Gauss-Markov process with a correlation time of 20 s, so that its Allan deviation has its
  floor at the instability, at 38 s). Range sensors add `offset_m` to every distance, encoders on motors start at
  `zero_offset_counts`; each standard deviation is drawn once per part. A datasheet's typical ± value is taken as one
  standard deviation.
- `bus: Some(lost)`: commands and readings of joint drives take the time that their bytes need on the servo or CAN
  bus. For each new command the computer writes every drive on a bus its share, one after the other, then reads every
  drive's angle; a command that comes while the bus is busy waits for it. `lost` is the share of messages that are
  lost, which leaves the last command or reading in place. `CircuitState.command_age_s[drive]` says how old the
  command was when it got there. I2C (under half a millisecond per reading at 400 kHz) is left out.
- `gear_play`: a servo turns a horn of its own, and the joint follows it within the gears' play (`backlash_deg`, 1°
  without it), as hard at either end as things that touch. The play grows to 1 + 3 × the servo's `Wear`, in tenths.
  A servo with a clutch has none, since the clutch takes the place of the horn. The servo's encoder measures the horn.
- `lens_dust`: cameras and optical range sensors start with a smudge (up to 5 % of the lens covered, at a random
  place and size), and gather dust as wind × `haze_per_m` × 0.001 × the part not yet covered. A camera's picture
  is darker where the dust lies, and veiled: the cover adds to its glare. A range sensor or depth camera reaches
  (1 − cover) as far, and a range sensor reads its `min_range_m` with half the cover's probability, from light that the
  window throws back.

### Scene (`scene`)
What is simulated, in the Bevy frame:
- `BodyDef { name, pose, joint, inertial, geoms, children }`: a rigid body (names are unique per tree); `pose` is relative to its parent
  (for a root: its world pose at spawn). `find(name)`, `total_mass()`. `inertial: Some(Inertial { mass_kg,
  center, inertia_kg_m2 })` gives its mass properties, such as from CAD, instead of those of its geoms.
- `JointDef`: `Fixed` (welded to the parent), `Free` (roots), `Hinge { axis, armature, damping,
  frictionloss, limits_rad, start_rad }` (`JointDef::hinge(axis)` turns freely; loads below
  `frictionloss` are held; it spawns at `start_rad`), `Ball { damping }`, `Slide { axis, damping, frictionloss,
  spring_n_per_m, limits_m, start_m }` (a drawer on its runners; `Physics::slide(root, body_name) -> (place_m, speed_mps)`). Contacts between a body and its parent are ignored, also if
  the parent is fixed in the world.
- `Catches(Vec<Catch { body, holds, within }>)` beside a `BodyTree`: a magnet catch or a seal that holds a body's
  hinge or slide at 0 with `holds` (N or N·m), less as it opens, nothing past `within` (m or rad; its sign is the
  way the joint opens). A pull above `holds` opens it. `Catch::force(at)`.
- `GeomDef { name, shape, pose, mass_kg, material, color, collides }` (names are unique per body); `GeomDef::new(name, shape,
  mass, material)`, `GeomDef::solid` (mass from density), `.at(pose)`, `.colored(color)`.
  `Shape`: `Box(full size)`, `Sphere(r)`, `Cylinder { radius, length }` along local Y, `Mesh(Arc<MeshAsset>)`,
  `Heightfield(Arc<Heightfield>)` (ground, in a `StaticGeom` only). A body's
  mass and inertia come from its geoms, unless it has an `inertial`.
- `BodyTree(BodyDef)`: spawn it to simulate the tree. The entity is the root body; on compile it
  gets `TreeBodies` (body name → entity). Every body entity has a `SimBody { tree, name }`, a
  `Transform` that follows the simulation, and children showing its geoms.
- `MeshAsset::new(vertices, triangles, surfaces, hulls)`: a detailed object. Cameras and the viewer see
  its triangles; collisions and distance sensors use `hulls`, the corners of convex pieces; without any, it is only for looks. Each
  `Surface { color, texture, roughness }` may have a `Texture` (1024×1024 RGBA; holes where alpha is
  below one half). Make one per kind of object and share it between worlds: the physics, the
  cameras and the viewer then keep one copy. No glass or metal.
- `MeshAsset::hulls()` and `looks()` (a Bevy `Mesh` for each `Surface`): for another physics engine and another viewer.
- `MeshAsset::varied(scale, tint)`: a copy stretched by `scale` along each axis, each `Surface` changed by
  `tint`. It is a new mesh to the cameras and the viewer, so make a few and share them, not one per world.
- `GeomDef.grips`: for fingers. What they touch also resists twisting, and hardly creeps out of a grasp. It makes friction in
  the whole world stiffer, so leave it off elsewhere.
- `GeomDef.pad: Some(Pad { patch_radius_m })`: a finger pad. It grips as `grips` does, but its own friction counts alone (give its
  material the friction of the pad against what it holds), it resists twisting as a flat patch of that radius (2/3 · friction ·
  radius · push), and its world uses MuJoCo's no-slip solver, so a held thing doesn't creep (0.01 mm in 10 s at half of its hold,
  against about 1 mm with `grips` alone). A thing that slips on a pad stops within two steps once friction can hold it, as
  on a real pad, so a shaken hand doesn't let it slide on (a walking humanoid's mug: 1.2 mm in 10 s, not 26). For a round
  thing that lies along a pad, `patch_radius_m` about 3/8 of the length it touches. Worlds without pads are as before.
- `GeomDef.touches_parent`: geoms of a body and of its parent that both have it touch each other, which bodies next to
  each other never do otherwise; such as a finger whose tip stops on a fixed one. They touch nearly hard (within
  about 0.3 mm at 1 kN on a light finger), unlike MuJoCo's default. Worlds without it are as before.
- `GeomDef.carried`: a part that the body carries, such as a bearing or a motor. It weighs and collides, but health
  judges the body by its other solid shapes (their section and material), unless it has no others.
- `GeomDef::textured(texture, side_m)`: repeats a texture over a box, every `side_m` meters.
- `StaticGeom(GeomDef)`: a fixed geom at the entity's `Transform` (floors, walls).
- Spawning trees or static geoms recompiles the world before the next step; bodies already
  simulated keep their motion.
- `ball_caster(name, &PartSpec, &materials, spacer_m) -> Option<BodyDef>`: a `BallCaster` part as
  a housing welded below its mount (raised by `spacer_m` of standoffs) and a free-rolling ball.
- `omni_wheel(name, &PartSpec, &materials) -> Option<(Vec<GeomDef>, Vec<BodyDef>)>`: an `OmniWheel` part as a hub, and a
  body on a free hinge for each of its rollers, made of three spheres. For a body that turns about its local Y axis.

### Dirt (`dirt`)
Many small specks, each an entity (`Speck { kind, at, velocity, on }`), not a MuJoCo body. They rest on whatever is below
them and cost nothing until a tool comes near, which finds them in a grid of 10 cm cells. They never push on bodies, so the
bodies of a world move exactly as without dirt.
- `DirtPlugin` (after `SimPlugin`) inserts `Dirt`. `Dirt::kind(name)`, `scatter(kind, count, low_xz, high_xz)` (dropped onto
  what is below at the next update, from `drop_from_m`, 3 m; lower it under a ceiling), `count()`, `count_in(low_xz, high_xz)`. `DirtKind::presets()`: `sand`, `crumb`, `dust`,
  `hair`, `fluff`, with size, mass, fall speed, the air speed that lifts it, the wind that blows it, and the share a nozzle or
  a cloth takes per pass.
- Tools are components on a body entity, each a rectangle at `at` in the body's frame, facing its local −Y:
  `Nozzle { at, airflow_m3_s, width_m, depth_m, collected_kg }` lifts what the air in the gap under its lips (airflow over
  the gap's area) can lift, and takes a share per pass; `Wiper::new(at, width_m, length_m, capacity_kg)` on a body of its own
  takes a share per pass that grows with the push on that body over its area and shrinks as it fills (`held_kg`), and pushes
  the rest ahead; `Plough::new(at, half_size)` (a foot, a wheel) pushes what it meets. What one edge pushes is limited to a
  pile of 0.1 kg per metre; the rest passes under it.
- `Carpet` on a `StaticGeom`: nozzles take 13 % per pass from it (EU 666/2013), cloths little, and
  things roll on it as on pile: `GeomDef::rolling_m` defaults to `CARPET_ROLLING_M` (1 mm, a ball of
  radius r with a rolling resistance of 1 mm / r). Any geom may set `rolling_m`.
- In `Weather::visibility_m`, dust from the air settles on the `Floor` and what stands on it, at its fall speed.
- Wind blows away the kinds it can lift, which then fly and land again.
- About 39 ms of processor time per simulated second for 10⁶ specks on 16 m² with three tools working in them, 3 ms for 10⁵
  (`cargo run --release --example dirt_cost`). Cameras don't see specks yet.

### Cloth (`cloth`)
Clothes, towels and blankets as real cloth: a few hundred points each, simulated with XPBD (stretch and bending) at MuJoCo's
960 Hz, beside MuJoCo rather than in it ([ADR 0030](https://github.com/timroboticus/robots/blob/main/docs/decisions/0030-cloth.md)).
Cloth lies on, hangs over and is pushed by MuJoCo's geoms, and pushes back on their bodies with real forces; garments lie on each
other. Fingers hold it by friction.
- Spawn `(Garment::new(kind), Transform)` with `SimPlugin`. The pose is the middle of the garment laid out flat, its top (collar,
  waist, open end) towards the pose's −Z and its front up. `.laid(Lay)`, `.colored(Color)`, `.seeded(u64)`; `fabric` can be
  changed. Lays: `Flat` (dropped from 2 cm: a bed, a table, the floor), `Crumpled` (held by one point, lowered in circles and let
  go; the seed decides how; the heap ends with its middle where the pose is), `Folded(n)` (in half n times, then put down: a drawer, a shelf), `Hung` (falls over what is below the
  pose: a chair's back, a rail; put the pose at its top).
- At the first update after spawning, the engine lays the garment down: it simulates the lay for a few seconds against what is
  around it (about 1 s of processor time per garment), then up to 3 s more until it lies still; a garment still moving then (on a
  steep slope) starts awake. The result is kept per process (garment, pose, seed and the geoms around it), so a world that
  starts again with the same seed costs nothing. Same seed, same heap.
- The engine then adds `ClothShape { points, triangles, mass_kg, asleep, touching }` (Bevy frame) and sets the garment's
  `Transform` to identity. `center_of_mass()`, `bounds()`. `touching`: bodies of trees it touched in the last update.
- `ClothShape::grasp_points() -> Vec<Grasp>`: places for a gripper to pinch, highest first. `Grasp { at, along, kind }`, `along`
  the line of the edge or fold, `GraspKind::Edge` (a hem or a cut edge), `Fold` (a ridge where the cloth turns back under
  itself) or `Top` (the highest point). Only places that no other cloth lies on are proposed.
- `GarmentKind` (`ALL`, `fabric()`), sizes of an adult's, laid flat:

| Kind | Size | Fabric | Points | Mass |
| --- | --- | --- | --- | --- |
| `TShirt` | 0.54 × 0.72 m, two layers, open at hem, neck, sleeves | cotton jersey | 268 | 0.15 kg |
| `Trousers` | 0.54 × 1.02 m, two layers, two legs | denim | 298 | 0.45 kg |
| `Sock` | 0.09 × 0.24 m tube | sock knit | 52 | 0.02 kg |
| `BathTowel` | 0.7 × 1.4 m | terry | 231 | 0.49 kg |
| `HandTowel` | 0.5 × 0.9 m | terry | 209 | 0.23 kg |
| `DishTowel` | 0.45 × 0.7 m | dish towel | 150 | 0.08 kg |
| `Blanket` | 1.3 × 1.5 m throw | fleece | 224 | 0.80 kg |
| `Pillowcase` | 0.5 × 0.6 m, open at one end | percale | 251 | 0.07 kg |
| `Jacket` | 0.56 × 0.70 m, long sleeves, zipped, two layers | padded | 238 | 0.80 kg |
| `Scarf` | 0.25 × 1.6 m | wool knit | 198 | 0.15 kg |

- `Fabric { name, g_per_m2, thickness_m, pressed_thickness_m, stretch_n_per_m, bending_n_m, friction }`, as KES-FB measures
  them: thickness at 50 Pa and at 5 kPa (KES-FB3), bending rigidity B per unit width (KES-FB2), stretch stiffness per unit width
  in the small-strain range (KES-FB1), friction against itself. Presets `COTTON_JERSEY`, `TERRY`, `FLEECE`, `DENIM`, `PERCALE`,
  `SOCK_KNIT`, `DISH_TOWEL`, `PADDED`, `WOOL_KNIT`; the sources and which values are estimates are in ADR 0030. Cloth is pressed in linearly between
  the two thicknesses, and no further than a third of its thickness.
- Contacts: points against planes, boxes, spheres, capsules, cylinders, ellipsoids (as boxes) and convex meshes; the edges of
  boxes and the axes of capsules, cylinders and spheres also against the cloth's triangles, so cloth hangs on a thin rail or an
  edge wherever its points lie. Geoms with `condim` 4 (grips, pads) touch the triangles everywhere, and hold the place they touch
  until friction gives. Two fingers that press the cloth from opposite sides squeeze it with the force it takes to press it
  in; otherwise a finger pushes it only as hard as it moves it. Garments touch themselves and each other.
- Wind (`Weather::wind_mps`) and still air drag every triangle (flat plate, Cd 1.17).
- A garment at rest for 0.5 s sleeps and costs nothing; it wakes when a body or another garment moves near it, or in wind.
- `ViewerPlugin` draws garments, and robot cameras (`camera`) see them: each picture traces the garments as they are then.
- Costs, processor time per simulated second (`cargo run --release --example cloth -- --garments N --headless 10 [--wind 3]`):
  asleep garments cost nothing measurable (10 garments: 2 ms, as without any); an awake T-shirt about 0.2–0.35 s, five awake
  garments about 1.1–1.3 s. Awake garments run on Bevy's compute threads, to the same result as on one.
- Not modelled: tearing, wetness, stretch that differs along warp and weft, cloth on cloth friction that differs from the
  fabric's own, and seams that are stiffer than the fabric.

### Arena (`arena`)
- `ArenaConfig`: floor size, walls, obstacle count/size range, spawn clearance around the origin,
  optional `floor_material` / `obstacle_material`.
- `ArenaLayout::generate(seed, &config) -> Result`: deterministic layout (`walls`, `obstacles` as
  `Block`s), or an error if the obstacles don't fit. `ArenaPlugin` panics with it. Obstacles never overlap
  each other; the front and back walls take the corners.
- `Block::rect() -> Rect` its footprint, `Block::footprint() -> [Vec2; 4]` the corners of it (x, z),
  `Block::overlaps(&other, margin_m)` whether two blocks are inside each other by more than `margin_m`.
- `ArenaConfig::with_materials(&catalog, floor_id, obstacle_id) -> Result`: materials by id.
- `ArenaLayout::is_free(point, clearance)`: whether a spot (x, z) is clear of obstacles.
- `Floor`: marks the floor entity, e.g. to ignore it in `Physics::touching`.
- `ArenaLayout::spawn(&mut Commands, &config)`: spawns a layout yourself, for example to replace
  an arena (despawn the old `StaticGeom`s first).
- `Stairs { at, yaw, rise_m, tread_m, steps, width_m, landing_m, down_again }`: a straight flight up to a
  landing, and down again behind it. `blocks()`, `height_at(point)`, and `spawn(&mut Commands, &material,
  color)`, whose steps count as `Floor`.
- `ArenaConfig::lighting`, `ArenaLayout::spawn_lit(&mut Commands, &config, Option<&Lighting>)`: light,
  a room and varied colours, see Light.
- `ArenaPlugin { config }`: spawns floor, walls and obstacles from `SimSeed` as `StaticGeom`s;
  inserts the layout as the `Arena` resource.
- `ArenaConfig::terrain: Option<TerrainConfig>`: uneven ground instead of a flat floor (`None`, the default, keeps the
  same arenas as before). The layout then has `terrain: Option<Terrain>`, its obstacles stand on the ground, and
  `spawn` puts down a heightfield as the floor and the curbs and stones as `StaticGeom`s that count as `Floor`.
  `ArenaLayout::keep_flat(&blocks)` levels the ground under blocks at their bottom, such as stairs (`Stairs::blocks()`),
  and stands the obstacles on the ground again; `settle()` does the latter alone, after changing obstacles.
  `ArenaLayout` is a `Ground`: 0 without terrain.

### Footprints (`footprint`)
Rectangles on the floor (x, z) turned about +Y, the one geometry of footprints for arenas and rooms.
- `Rect { at, yaw, half }` (`Rect::new`): `corners()`, `local(point)` / `world(local)` (its own frame: x along its
  width, z out of its front), `distance(point)` (0 inside), `depth(point)` (negative outside), `contains(point)`,
  `grown(by)`, `area()`, `meets(&other, gap)` (whether the two come closer than `gap`; a negative gap: whether they
  are inside each other by more than that), `front(depth)` (a strip before its +z side), `samples(step)`.
- `turn(yaw, v)` / `unturn(yaw, v)`: a vector from a footprint's frame into the world's and back; `yaw_of(front)`.

### Terrain (`terrain`)
Uneven ground, generated in the Bevy frame, centered on the origin.
- `Ground::height_at(point) -> f32`: the height of what one stands on at a point (x, z). `Stairs`, `Terrain` and
  `ArenaLayout` are grounds; place robots and things at it.
- `Heightfield::new(columns, rows, cell_m, heights, color) -> Result`: heights on a grid over x and z, row by row
  from −z, each from −x, centered on its pose. Each cell is two flat triangles, split along the diagonal from its
  (−x, +z) corner to its (+x, −z) corner, as in MuJoCo. `height_at(point)` (beyond the edges, that of the nearest
  edge), `size()`, `range()`, `bounds()`, `colored(color)`; `BASE_M` of solid ground below its lowest point.
  MuJoCo gets it as an hfield; the viewer and cameras see its triangles.
- `TerrainConfig { cell_m, slopes, slope_rad, rolling_m, rolling_length_m, rough_patches, rough_m, ramps, ramp_m, curbs,
  curb_m, stones, stone_m }`: what it has; the default is flat, with points 0.1 m apart and at most `MAX_POINTS` (256)
  along a side. `TerrainConfig::rough(roughness)` has a bit of everything, from flat at 0 to hard at 1: hills with
  slopes of up to 9°, ground that rolls by 8 cm, bumps of 3 cm, ramps of 25 cm at a grade of 0.2, kerbs of 12 cm and
  80 stones of up to 6 cm.
- `Terrain::generate(seed, side_m, inner_m, spawn_clearance_m, &config)`, then `settle(&walls, &mut obstacles)`: the
  ground fades to flat within 0.6–2 m of the walls, and is level under walls, around the spawn point (1.2 m) and under
  each obstacle, curb and stone, so nothing fixed is inside it. Draws from the seed with its own salt, so the arena's
  own draws stay the same. `field: Arc<Heightfield>`, `curbs` and `stones` as `Block`s, `keep_flat(&blocks)`.
- Costs (ADR 0037): MuJoCo gets the heightfield in tiles of 16 × 16 cells. In an arena of 12 m at roughness 1 the rover
  takes 1.45 times and the duck 1.3 times the processor time of the flat floor (0.028 and 0.037 s per simulated
  second); in an arena of 4 m, where the ground is flat along the walls, the same as the flat floor. A heightfield of
  256 × 256 points takes 256 KB and about 130,000 triangles to draw.

### Light (`light`)
In real units, for cameras and the viewer.
- `Lamp { lumens, color_temperature_k, radius_m, beam_deg, flicker }`: a component; shines along its
  entity's local −Z. `Flicker { hz, depth, phase }`.
- `Sky` (resource): `sun_lux`, `sun_direction`, `sky_lux`, colour temperatures, and the `Window`s
  that let daylight into a closed room. Defaults to a hazy day; `Sky::dark()` is nothing.
- `LightingKind`: `Office`, `Home`, `Flickering`, `Dim`, `Dark`, `SunThroughWindow`, `Outdoors`;
  `ALL`, `name()`, `from_name()`.
- `LightingConfig { kinds, margin_m, room_height_m, mains_hz }` picks one kind per arena.
  `Lighting::generate(seed, arena_size, obstacles, &config)` draws lamps, sky, the room around the
  arena and colours from its own random numbers, so the layout of a seed stays the same.
  `Lighting` is inserted as a resource when spawned. Despawn `Lamp`s too when replacing an arena.

### Cameras (`camera`)
A camera part takes pictures as a real sensor does. A ray tracer on the GPU (Vulkan, Metal or DX12; no
ray-tracing hardware needed) follows light from lamps, sun and sky, with shadows, bounces and
reflections. Then come the lens (angle of view, focus, dark corners, glare), the rolling shutter with
motion blur and flicker, the sensor (noise, clipping) and the processing (automatic exposure and white
balance, colour, tone curve).
- `Circuit::mount_camera(name, body, local)` and `mount_lamp(name, body, local)`: both face local −Z.
  `set_picture_format(PictureFormat { width, height, rate_hz, samples })` applies to all cameras of
  the robot. `rate_hz` also limits the exposure time.
- `CircuitState.cameras[part].picture`: the newest `Picture { width, height, rgb, settings, taken_s }`
  that reached the computer. `CircuitState.lamps[part]`: brightness 0..1.
- `Model::Lamp`: `control` pin dims it by PWM (its flicker isn't modelled), inverted with
  `active_low`.
- `CameraPlugin { preview }`: computes the pictures of a world in the background, and with `preview:
  Some((width, height))` a large one for the viewer. To compute those of many worlds at
  once: `take_shots(&mut World) -> Vec<Shot>`, one `Renderer::new()?` with
  `render(&[Shot]) -> Vec<Photo>`, and `deliver(&mut World, photos)`. Do it at least once per picture
  interval; a picture nobody computed is dropped. `Shot::resized` gives the same moment in another
  size. All renderers of a program share one GPU context, from any thread; the last one dropped closes it.
- Depth cameras: with `CameraSpec.depth` (`DepthSpec`: angles of view, range, noise, delay) a part also
  measures distances, by casting rays against what the physics collides with, so without the GPU.
  `Circuit::set_depth_format(DepthFormat { width, height, rate_hz })`; `CircuitState.cameras[part].depth` is the
  newest `DepthPicture { width, height, distances_m, taken_s }`, along the camera's axis, NaN where nothing is in
  range. Not modelled: blind spots beside near things, and surfaces that are hard to see.
- `Circuit::look_for_tags(tags, TagFormat)`: every camera of the robot looks for these printed squares, such as
  AprilTags (`Tag { id, size_m, pose }`, facing along +Z, fixed in the world). `CircuitState.cameras[part].tags` is the
  newest `TagPicture { seen, taken_s }`, with `TagSeen { id, position_m }` from the lens. This is worked out from where
  things are, without pictures or the GPU: a tag is missed when it is not whole in the picture, too small in it, hidden in its
  middle, or blurred because the camera turns too fast. The numbers of `TagFormat` are estimates. Not modelled: light, and mistakes.
- `Circuit::set_filming(false)`: no colour pictures, for when only depth is needed.
- `CameraSpec`: what a part needs, from its datasheet and calibration (libcamera's tuning files).
- The same seed gives the same pictures on the same GPU and driver, in any batch. Other GPUs may
  round differently.
- Light that bounces is computed once per arena (a few milliseconds) and stored every 0.25 m, for
  static boxes. Moving bodies cast shadows from lamps and sun, but don't block or reflect stored
  light. Of a robot's own lamp, one bounce is followed.
- Only geoms are visible, not bare `ShapeVisual`s. Not modelled: autofocus, HDR, the colour mosaic,
  denoising, lens ghosts, transparent things.
- Worlds without a camera never open the GPU.

### Parts catalog (`catalog`)
- `PartCatalog`: parts and materials by id. `load_dir(dir)` reads `dir/materials.ron` and
  `dir/parts/*.ron`; `add_part_ron`, `add_materials_ron` and `merge` combine catalogs.
- `PartSpec` (one RON file per part): id, name, manufacturer, `datasheet`, `notes`, `mass_kg`,
  `size_m`, `material`, `pins`, `power` requirements and a behaviour `model`.
- `Pin`: `PowerIn`, `PowerOut(Battery | Mains{..} | Regulated{..})`, `Signal{dir, level, pwm}`,
  `I2c{address, level}`, `Can`, `Usb`, `Motor`, `Camera` (ribbon cable). `Level` is `Fixed{high_v, max_in_v, min_high_v}` or
  `Rail("PIN")` (follows that power pin).
- `Model`: `Passive`, `Battery`, `Microcontroller`, `RangeSensor`, `Imu`, `Switch`, `Encoder`, `DcMotor`,
  `MotorDriver`, `BrushlessMotor`, `JointDrive`, `CanAdapter`, `Servo`, `ServoAdapter`, `UsbHub`, `LevelShifter`, `BallCaster`, `OmniWheel`, `Computer`,
  `Camera`, `Lamp`. These are the behaviours the engine simulates; a new kind of
  part needs a new model here.
- `MaterialSpec { id, density_kg_m3, friction, restitution, roughness, heat, strength, tolerance }`. `roughness` makes a surface
  reflect lamps and surroundings for cameras; matte without it. In a contact the higher of the two
  frictions applies (MuJoCo). `restitution` counts only with [`Imperfections::bounce`](#imperfect-hardware-imperfect).
  `heat`: `(specific_heat_j_per_kg_k, conductivity_w_per_m_k, softens_c, max_c)`, where `softens_c` leaves a tenth of the
  strength and `max_c` is withstood for 20 000 hours. `strength`: `(tensile_mpa, impact_kj_m2, endurance,
  fatigue_exponent)`, where `endurance` is the share of the tensile strength that it withstands two million times. Smaller loads count far less (Haibach's rule).
  Without them a material counts as a common plastic (`HeatSpec::default()`, `Strength::default()`).
- Parts without electrical pins (casters, wheels) may omit `pins`.

Fields of a part file. Units are in the names; `interface` lists the pins that must reach the
microcontroller, or for a `Usb` pin a computer (an `Imu` or `Switch` can also be wired to a computer's own pins), `supply` the power pin that the rest is drawn from. Write a value that may be absent as
the value itself or `None`.

| Where | Fields |
| --- | --- |
| `pins` | `PowerIn`; `PowerOut(Battery)`; `PowerOut(Mains(output_v, max_current_a))`, a wall adapter, whose voltage stays the same at any load (more than `max_current_a` is a warning, but doesn't switch it off); `PowerOut(Regulated(from, output_v, dropout_v, max_current_a, quiescent_a, efficiency))`, efficiency 0..1 or `None` for a linear regulator; `Signal(dir, level, pwm)`, dir `In`, `Out` or `InOut`, pwm `false` if omitted; `I2c(address, level)`, address `None` on a controller; `Can`; `Usb`, on both ends; `Motor`; `Camera` |
| `level` | `Fixed(high_v, max_in_v, min_high_v)`: what it drives, tolerates, and reads as high; `Rail("PIN")` |
| `power` | a list of `(pin, min_v, max_v, current_a)`: allowed supply, and what it typically draws |
| `limits` | what the part withstands, all optional: `max_c` (for 20 000 hours; of a motor's winding), `fails_c` (at once), `shuts_off_c` (a servo protects itself), `shock`: `(g, ms)` of a half sine, `rated_torque_nm`, `breaking_torque_nm` and `life_h` (hours at that torque and full speed) of a motor. See [health](#heat-and-damage-health) for what counts without them |
| `Passive` | none: regulators, or parts that are only a mass |
| `Battery` | `series`, `parallel`, `cell_capacity_ah`, `cell_internal_resistance_ohm`, `cell_cutoff_v`, `max_discharge_a`, `cell_ocv_curve`: resting voltage of one cell against charge, as `[(0.0, 3.0), ..., (1.0, 4.2)]` from empty to full |
| `Microcontroller` | `loop_rate_hz` (how often `Controller::tick` runs), `pwm_channels` |
| `RangeSensor` | `interface`, `min_range_m`, `max_range_m`, `fov_deg` (the full cone), `rate_hz`, `noise_fraction` (standard deviation as a share of the distance), `resolution_m`, `optical` (measures with light, which dust weakens; false by default), `offset_m` (standard deviation of an offset that each part has, with `sensor_bias`) |
| `Imu` | `interface`, `rate_hz`, `accel_range_g`, `gyro_range_dps`, `accel_noise_g_per_sqrt_hz`, `gyro_noise_dps_per_sqrt_hz`, `tilt_error_deg` (typical error of the tilt that it works out itself; omitted if it only measures); with `sensor_bias`, all 0 if omitted: `gyro_bias_dps` and `accel_bias_g` (standard deviation of the bias when it is switched on), `gyro_bias_dps_per_k` and `accel_bias_g_per_k` (away from 25 °C), `gyro_instability_dps` and `accel_instability_g` (the floor of its Allan deviation) |
| `Switch` | closes while enough force presses on the body that it is built into, such as a foot: `interface`, `operating_force_n`, `releasing_force_n` (below which it opens again) |
| `Encoder` | `interface`, `counts_per_motor_rev` (before the gearbox), `zero_offset_counts` (standard deviation of the count that it starts from, with `sensor_bias`; 0 if omitted) |
| `DcMotor` | `rated_v`, and at that voltage, at the output shaft: `free_speed_rpm`, `free_current_a`, `stall_torque_nm`, `stall_current_a`; `gear_ratio`, `rotor_inertia_kg_m2` (before the gearbox) |
| `MotorDriver` | `motor_supply` (pin), `channels`: a list of `(in1, in2, pwm, out)` pins, `standby` (pin that enables it, or `None`), `continuous_current_a`, `peak_current_a` |
| `BrushlessMotor` | three phases, without gears: `torque_constant_nm_per_a` (amplitude of the phase current), `kv_rpm_per_v`, `phase_resistance_ohm`, `no_load`: `(volts, amperes)` of the supply when it spins freely, `rotor_inertia_kg_m2` |
| `JointDrive` | `motor_supply`, `motor`, `bus` and `encoder` (pins), `peak_current_a` (amplitude of the phase current) |
| `CanAdapter` | `usb`, `can` (pins), `bitrate` (bits per second; 1 Mbit/s if omitted) |
| `Servo` | motor, gears, encoder and drive in one, on a `ServoBus`: `supply` and `bus` (pins), `rated_v`, and at that voltage `free_speed_rpm`, `stall_torque_nm`, `stall_current_a`, `free_current_a`; `counts_per_rev`, `inertia_kg_m2` (of the rotor, felt at the shaft), `thermometer` (tells its temperature; false by default), `baud` (on its bus as it comes; 1 Mbit/s if omitted), `bus_bytes`: `(command, reading)` (bytes to give it an angle and to read its angle back, answers included; `(13, 16)` if omitted), `backlash_deg` (play of its gears when new; 1° if omitted) |
| `ServoAdapter` | `usb`, `bus` (pins), `baud` (the most that it carries; as fast as the servos if omitted) |
| `UsbHub` | `upstream`: the pin of its plug; its other `Usb` pins are ports |
| `LevelShifter` | `pairs`: a list of `("PIN", "PIN")` |
| `BallCaster` | `ball_diameter_m`, `height_m` (mounting surface to ground), `ball_material` |
| `OmniWheel` | `diameter_m` (over the rollers), `plates`, `plate_spacing_m`, `rollers_per_plate`, `roller_length_m`, `roller_diameter_m` (in the middle), `roller_mass_kg`, `roller_material`; `material` is the hub's |
| `Computer` | `interface`, `supply`, `full_load_extra_a` (on top of its `power` entry), `gflops`, `inference_efficiency` (the part of it that a neural network reaches), `overhead_s` (per inference), `thermal` |
| `thermal` | `resistance_k_per_w` (fan off), `heat_capacity_j_per_k`, `fan`: `(on_c, off_c, resistance_k_per_w)` or omitted, `throttle_start_c`, `throttle_full_c`, `throttled_speed` (0..1), `shutdown_c` |
| `Lamp` | `supply`, `control` (pin, or `None` for always on), `active_low`, `lumens`, `color_temperature_k`, `beam_deg`, `radius_m`, `full_current_a` |
| `Camera` | see `CameraSpec` and [a real one](https://github.com/timroboticus/parts/blob/main/catalog/parts/camera-module-3-wide.ron) |

- `MaterialSpec.tolerance: Some((friction: (low, high), density, source))`: how much pieces of it differ, `density` as a
  ± share. `friction_range()` and `density_tolerance()` give it, or ± 15 % friction and ± 3 % density without one.
- `PartSpec.tolerance: (torque_constant, winding_resistance, friction, gear_efficiency, zero_offset_rad,
  internal_resistance, capacity_fade, source)`, each optional: how much two of it differ, as ± shares; the zero in
  radians either way; `capacity_fade` only lowers. `PartSpec::tolerance() -> Tolerance` fills in what is missing by
  the kind of part: servos and DC motors 10 % in torque constant and resistance, 20 % in friction, a servo's zero
  within 0.02 rad; brushless motors 5 % and 7 % and 20 %; a joint drive 3 % in its gears' efficiency and 0.005 rad;
  batteries 20 % in resistance and up to 5 % less capacity; 0 for the rest.

### Spread (`spread`, ADR 0039)
Every robot built slightly differently, within the tolerances of its parts and materials. `amount` 0 changes nothing,
bit for bit; 1 is the full tolerance.
- `Circuit::vary(amount, seed)`: after mounting, before the scene compiles. Each motor's torque constant (and the voltage
  that turning induces), winding resistance and friction, each joint drive's gear efficiency (at most 1) and zero (its
  encoder reads the angle less it, so the joint holds off by it), and each battery's cell resistance and capacity.
- `Spread { amount, seed }` (resource): when the scene compiles, each shape of a robot with a `Circuit` takes a friction in its
  material's range and a mass within its density tolerance, and each body with an `inertial` a mass and inertia, from a
  stream of its own keyed by its name (`body/shape`). Give it the seed of `Circuit::vary`.
- `spread::draw(parts, amount, seed) -> Vec<PartDraw>`: what `vary` uses, one per part. `spread::shape_draw(material, key,
  amount, seed) -> (friction, mass factor)` and `spread::vary_body(&mut BodyDef, amount, seed)`: what compiling uses.

### Wiring (`assembly`)
- `Assembly { parts: [(name, part)], wires: [("a.PIN", "b.PIN")], max_duty, can_ids }`. The optional `max_duty`
  says that the firmware never gives motors more PWM than this, for the warning about their voltage.
  `can_ids` numbers the joint drives and servos on their bus, by part name.
- `Netlist::build(&assembly, &catalog) -> (Option<Netlist>, Report)`: validates like an engineer
  would. Errors (no netlist): unpowered parts, voltages out of range, 5 V signals into 3.3 V pins,
  output conflicts, I2C address clashes, devices not reachable from the microcontroller, driver
  inputs not driven or driven by an input-only pin, PWM on non-PWM pins or too many PWM channels, motors without a driver,
  cameras without a computer, joint drives without a motor, an encoder or a CAN bus that reaches a
  computer, or with the number of another on their bus, USB plugs without a port. A robot without a
  microcontroller is fine if nothing needs one; its computer's `interface` then stays free.
  Warnings: brown-out on a low battery, regulator/battery current at peak, motors above rated
  voltage, stall current above the driver rating, weak logic highs.
- `Netlist`: `parts` (name and spec by part index), `part(name) -> (index, spec)`, `name(index)`,
  `controller` (index of the microcontroller), `driver_inputs` ((part, pin) of every input that has to
  be driven → `InputSource::Controller(pin)` or `High` for one tied to a supply), `motor_channel`
  (motor → (driver, index in its `channels`)), `drives` (joint drive → `DriveLink { motor, encoder,
  computer, adapter }`, `adapter` being the USB adapter of its bus), `usb_host` (device → computer). `CircuitState` uses the same indices.
- `Netlist::supplies() -> Vec<Supply>`: every regulated, mains and battery output (`output` as `part.pin`), with
  `typical_a` (what the parts it feeds draw while running, from their data sheets), `peak_a` (motors stalled,
  computers busy, lamps on; what the warning about it uses), `limit_a` (its rating or a battery's max discharge)
  and `battery`.
- `Report`/`Issue`/`IssueSeverity`; `Report` prints one line per issue.

### Circuit (`circuit`)
- `Circuit::new(netlist, controller)`: put it on the root entity of the robot's `BodyTree`. Mount
  the physical parts by body name: `mount(name, body, center)` does the right thing for every kind of
  sensor, camera and lamp, given where the part's center is. Or place exactly what looks or measures:
  `mount_range_sensor(name, body, local)` (looks along local
  −Z; ignores the robot's own bodies), `mount_imu(name, body, local)` (MuJoCo accelerometer and
  gyro at that point), `mount_motor(name, body)` (drives that body's hinge; the rotor inertia ×
  gear ratio² and the motor's friction torque are added to the joint as armature and
  frictionloss) and `mount_encoder(name, motor)`; `set_battery_soc`. Public `state:
  CircuitState` (power, battery V/A/SoC, sensor readings, rays, motor V/A/torque/speed) and
  `outputs` (pin levels).
- Every physics step: sensors sample at their rate with seeded noise, the controller ticks at the
  MCU loop rate while powered, DC motors set their joint torque from the driver's state (V =
  ±duty·Vm, back-EMF, current limit), then the power net is solved and batteries drain.
- `Controller` trait: `tick(&mut self, io: &mut McuIo)`, optional `reset()` on power-up. `()` is one that
  does nothing, for robots without a microcontroller.
- `mount_joint(drive, body, JointControl { gear_ratio, gear_efficiency, stiffness_nm_per_rad,
  damping_nm_s_per_rad, torque_limit_nm, channel, peak_torque_nm, peak_channel })`: a brushless motor with gears on that body's hinge.
  While powered, its drive pulls the joint to the angle in `channel` of the computer's command like a
  spring with a damper, within the torque limit, the drive's current and the battery's voltage. The encoder
  limits how finely it sees the angle. While `peak_channel` of the command is above 0, the limit is
  `peak_torque_nm`, for short efforts. `CircuitState.joints[drive]: JointReading { angle_rad,
  velocity_rad_s, temperature_c }`. Backlash and time on the bus are [imperfections](#imperfect-hardware-imperfect),
  off by default. Not modelled: power fed back into the battery. A `Servo` takes the place of the drive, motor and encoder, with a gear ratio and efficiency
  of 1: its figures are for its shaft. With `by_speed: true`, like a servo in its wheel mode, the number in `channel` is a speed in
  rad/s, and the joint needs no limits. With `clutch: Some(Clutch { slip_nm, life_turns })`, a friction clutch
  between the gears and the joint, such as a clutch horn on a servo: the motor turns a horn of its own (joint and
  body `"<body> horn"`), which turns the joint through dry friction up to `slip_nm` and slips above it. The encoder
  is on the horn, so a slip shifts the joint against its command. The gears take only what the clutch passes on;
  slipping warms the motor (torque × slip speed) and wears it by the turns slipped over `life_turns`. Without a
  clutch everything is as before.
- `place(name, body)`: which body any other part sits on, whose shocks it feels and which it warms. Without it, motors
  sit with their drives and encoders on what holds their joint, and the rest on the trunk.
- `set_program(computer, program)`: a `Program` on a computer, the counterpart of `Controller`:
  `rate_hz()`, `tick(&mut self, &ProgramIo) -> PolicyCommand`, optional `reset()`. It ticks within the
  physics steps, so at any rate up to theirs, and what it returns counts once the inference would be done.
  `ProgramIo`: `imu(device)`, `switch(device)`, `joint(drive)`, `depth(camera)`, `tags(camera)` (only what is powered and reaches that computer), `time_s` and
  `operator`, the newest `send_command`.
- `ImuReading { accel_mps2, gyro_rad_s, up }`: `up` points away from the ground, from sensors with a
  `tilt_error_deg`, which is drawn once per robot.
- `McuIo`: `range_m(device)`, `imu(device)`, `encoder_count(device)` (only if the device is wired
  to the MCU and powered), `digital_write(pin, high)`, `pwm_write(pin, duty)`, `radio(channel)`,
  `time_s`, `dt_s`.
- `Circuit::send_command(PolicyCommand)`: hands an input to the model on the robot's computer
  (`COMMAND_CHANNELS` = 32 numbers, meaning up to you);
  firmware reads the answer with `McuIo::command(computer) -> Option<(PolicyCommand, age_s)>`
  once the inference is done.
- `Radio { channels }`: host input the MCU can read, like an RC receiver.
- `DcMotorParams::from_model`: motor constants at the output shaft.
- `encoder_counts_per_rad(&encoder_model, &motor_model)`: at the output shaft.

### Onboard computers (`computer`)
A `Model::Computer` part (such as a Raspberry Pi) isn't simulated beyond what its work costs the
robot: weight, current, heat and delay. Describe the work, and the rest follows:
- `Circuit::set_workload(Workload::macs(macs))`: the size of the model it runs, in
  multiply-accumulates per inference. One inference takes `overhead_s + 2·macs / (gflops ·
  inference_efficiency · speed)`. `Workload::measured(seconds)` uses a measured time instead. While busy, the newest request waits and older ones are
  dropped, so a model that is too big lowers the real control rate.
- `Circuit::set_vision(Some(Vision { workload, rate_hz }))` and `look_at(picture)`: a second, slower
  model for pictures, such as an object detector. It gets the time that decisions leave over. The
  number of the picture is `ComputerState::looking_at()` while it is worked on and turns up in
  `ComputerState.seen: Option<(u64, time_s)>` when it is done; act on its result from then on.
- Supply current rises from idle to full load with the share of time spent computing. All of it
  becomes heat in one thermal mass, `C·dT/dt = P − (T − T_ambient)/R`, where a fan lowers `R`. So does wind, as over
  a flat plate the size of the part; for a computer in a closed case that is optimistic.
- It slows down between `throttle_start_c` and `throttle_full_c`. At `shutdown_c` it turns off
  until its power is cut.
- `Circuit::warm_up(rate_hz, AmbientTemperature)`: starts at the temperature it settles at when
  asked `rate_hz` times per second, instead of at air temperature. In wind, call `expose(&weather)` first.
- `CircuitState.computers[part]: ComputerState`: temperature, fan, speed, latency, utilisation,
  `shut_down`, last command. Resource `AmbientTemperature(°C)`, default 25.

### Heat and damage (`health`)
Every part and every link of a robot has a temperature, and damage from 0 (new) to 1 (broken). Both are always worked
out, but change what the robot does only with the resource `DamageEffects(true)`. They are **estimates**: good to compare
designs and to teach a robot to be careful, not to promise hours.

- `Circuit::health: Health`. `items: Vec<Item { name, temperature_c, winding_c, damage, load, harm }>`: the parts in the order of the
  netlist, then the links as `link:NAME`. Wheels and balls without a motor count to the link that they hang on.
  `item(name)`; `Item::total()`, `broken()`, `hottest_c()`. `load` is the highest share of what breaks or burns it since
  `forget_loads()`, `harm` the damage since then. `health_names(&netlist, &body, &circuit.driven_bodies())` has the names before the robot is spawned.
- `wear() -> Wear` and `set_wear(Wear)` save and restore the damage, also before the first update: for a robot that keeps
  its wear, or starts with some.
- **Heat** flows 60 times per second. It comes from motors (current in the winding, gears, friction), drivers, regulators,
  batteries, lamps and what parts draw themselves, goes to the air (10 W/m²K, more in wind) and into the link that a part
  sits on. How well a winding gets rid of it follows from the motor's rated torque. Computers keep their own model.
- **Damage** by `Cause`:

| `Cause` | What | How |
| --- | --- | --- |
| `Load` | links at their joints, gears | force and bending that MuJoCo finds at the joint, smoothed over 10 ms as real limbs give, against a section of the nearest shape with the link's real mass, weaker when warm. Above its strength it breaks; repeated loads follow the material's S-N curve |
| `Hit` | links | energy that goes into a contact, against the material's impact strength |
| `Shock` | parts | sudden change of speed, against that of the part's `shock` |
| `Wear` | gears | (torque / rated)³ × turns / life |
| `Wear` | clutches | turns slipped / `life_turns`, on the motor's part |
| `Wear` | casters, rollers | load × distance rolled, at the wear rate of dry POM on steel, until 1 mm is gone |
| `Heat` | all | life halves for every 10 K above `max_c`, and ends at `fails_c` |

- With `DamageEffects(true)`: a warm motor has more resistance and weaker magnets. Worn gears rub more. A broken motor, or the
  link that it turns, leaves the joint limp; other broken parts are dead, like without power. A broken link with casters or
  rollers drags them. A servo above `shuts_off_c` lets go until it has cooled by 5 K.
- Without `limits` a part counts as follows: motors withstand 120 °C at their winding, which burns at 200 °C;
  batteries 60 °C, and fail at 130 °C; electronics 85 °C, and fail at 200 °C; anything else what its material does. Shocks: 150 g for 6 ms
  for batteries (UN 38.3), 1500 g for 0.5 ms for the rest (MIL-STD-883). Motors are rated for a quarter of their stall torque, or the
  drive's torque limit if they are brushless; their gears break at twice the stall or peak torque, and last 300 hours
  (`DcMotor`), 500 (`Servo`) or 5000 (brushless).
- Play in gears that grows with wear is an [imperfection](#imperfect-hardware-imperfect), `gear_play`.
- Not modelled: limbs that come off, worn tyres, fire, damage to what the robot hits, heat between links,
  and printed layers that come apart more easily than they tear.

### Visuals (`visual`)
- `ShapeVisual { shape: Shape, color }`: how an entity looks. Ignored when headless. Geoms
  get one automatically.
- `ViewerPlugin`: needs `DefaultPlugins`. Meshes for `ShapeVisual`s, the light of the scene, chase camera,
  range-sensor rays, wind as drifting lines and dust as fog, the followed robot's camera picture, its distance and motion sensors drawn as
  pictures, and a HUD with its circuit telemetry. `V` hides and shows the pictures. `H` colours robots by temperature (blue
  20 °C, red 100 °C), then by damage, then not (resource `HealthView`).
- Resource `Panels(Vec<Panel { title, width, height, rgb, marks }>)`: your own pictures below the
  camera's, with `Mark { area, label, color }` around what a program found in them.
- `CameraTarget`: marker; the viewer camera follows this entity. Add `ChaseCamera { distance_m,
  height_m }` next to it to change how far behind and above (default 4 m and 2.5 m).

## Conventions

- Units: meters, kilograms, seconds, radians. +Y is up, −Z is forward.

## Usage

```toml
[dependencies]
engine = { git = "https://github.com/timroboticus/engine", tag = "v0.23.0" }
bevy = { version = "0.20.1", default-features = false }
```

```sh
cargo run --release --example arena -- --seed 3
cargo run --release --example camera -- /tmp   # pictures in every kind of light
```

## Development

```sh
task check   # fmt, clippy, tests
```

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
