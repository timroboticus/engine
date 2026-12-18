//! Runs a validated [`Netlist`] on a physical body: power flow, sensors, motors and the
//! controller program on the microcontroller.

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::TAU;

use avian3d::prelude::*;
use bevy::prelude::*;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

use crate::assembly::{InputSource, Netlist, PinId};
use crate::catalog::{Model, Pin, PowerSource, interpolate};
use crate::wheel::{Wheels, apply_wheel_forces, step_wheels};

/// The program running on a robot's microcontroller.
pub trait Controller: Send + Sync + 'static {
    /// Called once per controller loop while the microcontroller is powered.
    fn tick(&mut self, io: &mut McuIo);
    /// Called when the microcontroller powers up (again).
    fn reset(&mut self) {}
}

/// Host input received by the microcontroller, like channels from an RC receiver.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Radio {
    pub channels: [f32; 8],
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImuReading {
    /// Specific force in the sensor frame (reads +9.81 on Y when level and still).
    pub accel_mps2: Vec3,
    pub gyro_rad_s: Vec3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MotorState {
    pub voltage_v: f32,
    pub current_a: f32,
    pub torque_nm: f32,
    pub speed_rad_s: f32,
    /// Current the driver draws from its motor supply for this motor.
    pub supply_current_a: f32,
}

/// Everything observable about a running circuit, per part index.
#[derive(Clone, Debug, Default)]
pub struct CircuitState {
    pub time_s: f32,
    pub powered: Vec<bool>,
    pub battery_soc: BTreeMap<usize, f32>,
    pub battery_voltage_v: BTreeMap<usize, f32>,
    pub battery_current_a: BTreeMap<usize, f32>,
    pub ranges_m: BTreeMap<usize, Option<f32>>,
    /// Rays of the last range measurement: (from, to, hit).
    pub rays: BTreeMap<usize, Vec<(Vec3, Vec3, bool)>>,
    pub imus: BTreeMap<usize, ImuReading>,
    pub encoder_counts: BTreeMap<usize, i64>,
    pub motors: BTreeMap<usize, MotorState>,
}

/// DC motor constants at the output shaft, derived from datasheet values.
#[derive(Clone, Copy, Debug)]
pub struct DcMotorParams {
    pub resistance_ohm: f32,
    pub torque_constant: f32,
    pub back_emf_constant: f32,
    pub friction_torque_nm: f32,
    /// Rotor inertia seen at the output shaft (rotor × ratio²).
    pub reflected_inertia_kg_m2: f32,
}

impl DcMotorParams {
    pub fn from_model(model: &Model) -> Option<Self> {
        let Model::DcMotor {
            rated_v,
            free_speed_rpm,
            free_current_a,
            stall_torque_nm,
            stall_current_a,
            gear_ratio,
            rotor_inertia_kg_m2,
        } = *model
        else {
            return None;
        };
        let resistance_ohm = rated_v / stall_current_a;
        let torque_constant = stall_torque_nm / (stall_current_a - free_current_a);
        let free_speed = free_speed_rpm * TAU / 60.0;
        Some(Self {
            resistance_ohm,
            torque_constant,
            back_emf_constant: (rated_v - free_current_a * resistance_ohm) / free_speed,
            friction_torque_nm: torque_constant * free_current_a,
            reflected_inertia_kg_m2: rotor_inertia_kg_m2 * gear_ratio * gear_ratio,
        })
    }
}

struct MotorMount {
    part: usize,
    shaft: Shaft,
    angle: f32,
}

enum Shaft {
    /// A separate body on a joint, spinning about `axis` (chassis frame).
    Body { wheel: Entity, axis: Vec3 },
    /// An entry of the chassis' [`Wheels`].
    Wheel(usize),
}

/// A robot's electronics. Put it on the chassis body.
#[derive(Component)]
pub struct Circuit {
    pub netlist: Netlist,
    pub state: CircuitState,
    /// Levels the controller writes to its pins (0..1).
    pub outputs: BTreeMap<String, f32>,
    controller: Box<dyn Controller>,
    range_mounts: Vec<(usize, Transform)>,
    imu_mounts: Vec<(usize, Transform)>,
    motors: Vec<MotorMount>,
    encoders: Vec<(usize, usize, f32)>,
    bodies: Vec<Entity>,
    next_sample_s: HashMap<usize, f32>,
    next_tick_s: f32,
    last_tick_s: f32,
    controller_was_on: bool,
    prev_velocity: Option<Vec3>,
    pending_torques: Vec<(Entity, Vec3)>,
}

impl Circuit {
    pub fn new(netlist: Netlist, controller: impl Controller) -> Self {
        let mut state = CircuitState {
            powered: vec![false; netlist.parts.len()],
            ..default()
        };
        for (i, (_, spec)) in netlist.parts.iter().enumerate() {
            if matches!(spec.model, Model::Battery { .. }) {
                state.battery_soc.insert(i, 1.0);
            }
        }
        Self {
            netlist,
            state,
            outputs: BTreeMap::new(),
            controller: Box::new(controller),
            range_mounts: Vec::new(),
            imu_mounts: Vec::new(),
            motors: Vec::new(),
            encoders: Vec::new(),
            bodies: Vec::new(),
            next_sample_s: HashMap::new(),
            next_tick_s: 0.0,
            last_tick_s: 0.0,
            controller_was_on: false,
            prev_velocity: None,
            pending_torques: Vec::new(),
        }
    }

    fn part_with(&self, name: &str, want: fn(&Model) -> bool) -> Result<usize, String> {
        match self.netlist.part(name) {
            Some((i, spec)) if want(&spec.model) => Ok(i),
            Some((_, spec)) => Err(format!("`{name}` ({}) can't be mounted that way", spec.id)),
            None => Err(format!("no part named `{name}`")),
        }
    }

    /// Places a range sensor relative to the chassis; it looks along its local −Z.
    pub fn mount_range_sensor(&mut self, name: &str, local: Transform) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::RangeSensor { .. }))?;
        self.range_mounts.push((part, local));
        Ok(())
    }

    pub fn mount_imu(&mut self, name: &str, local: Transform) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::Imu { .. }))?;
        self.imu_mounts.push((part, local));
        Ok(())
    }

    /// Couples a motor's output shaft to `wheel`, spinning about `axis` (chassis frame).
    pub fn mount_motor(&mut self, name: &str, wheel: Entity, axis: Vec3) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::DcMotor { .. }))?;
        self.motors.push(MotorMount {
            part,
            shaft: Shaft::Body {
                wheel,
                axis: axis.normalize(),
            },
            angle: 0.0,
        });
        self.bodies.push(wheel);
        Ok(())
    }

    /// Couples a motor's output shaft to wheel `index` of the chassis' [`Wheels`].
    pub fn mount_motor_on_wheel(&mut self, name: &str, index: usize) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::DcMotor { .. }))?;
        self.motors.push(MotorMount {
            part,
            shaft: Shaft::Wheel(index),
            angle: 0.0,
        });
        Ok(())
    }

    /// Puts an encoder on a mounted motor's shaft.
    pub fn mount_encoder(&mut self, name: &str, motor: &str) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::Encoder { .. }))?;
        let motor_part = self.part_with(motor, |m| matches!(m, Model::DcMotor { .. }))?;
        let mount = self
            .motors
            .iter()
            .position(|m| m.part == motor_part)
            .ok_or(format!("mount motor `{motor}` before its encoder"))?;
        self.encoders.push((part, mount, 0.0));
        Ok(())
    }

    /// Other bodies of the same robot, ignored by its range sensors.
    pub fn add_body(&mut self, body: Entity) {
        self.bodies.push(body);
    }

    pub fn set_battery_soc(&mut self, part: &str, soc: f32) {
        if let Some((i, _)) = self.netlist.part(part) {
            self.state.battery_soc.insert(i, soc.clamp(0.0, 1.0));
        }
    }

    /// Voltage at a pin right now (0 when unpowered).
    pub fn voltage(&self, id: &PinId) -> f32 {
        self.voltage_depth(id, 0)
    }

    fn voltage_depth(&self, id: &PinId, depth: usize) -> f32 {
        if depth > 32 {
            return 0.0;
        }
        match self.netlist.pin(id) {
            Pin::PowerIn => self
                .netlist
                .feeds
                .get(id)
                .map_or(0.0, |src| self.voltage_depth(src, depth + 1)),
            Pin::PowerOut(PowerSource::Battery) => self
                .state
                .battery_voltage_v
                .get(&id.0)
                .copied()
                .unwrap_or(0.0),
            Pin::PowerOut(PowerSource::Regulated {
                from,
                output_v,
                dropout_v,
                ..
            }) => {
                let from_id = (id.0, from.clone());
                let vin = self.voltage_depth(&from_id, depth + 1);
                let spec = &self.netlist.parts[id.0].1;
                let in_range = spec
                    .power
                    .iter()
                    .filter(|r| &r.pin == from)
                    .all(|r| vin >= r.min_v && vin <= r.max_v);
                if !in_range || vin <= *dropout_v {
                    0.0
                } else {
                    (vin - dropout_v).min(*output_v)
                }
            }
            _ => 0.0,
        }
    }

    fn input_high(&self, source: Option<&InputSource>) -> f32 {
        match source {
            Some(InputSource::High) => 1.0,
            Some(InputSource::Controller(pin)) => self.outputs.get(pin).copied().unwrap_or(0.0),
            None => 0.0,
        }
    }

    fn solve_power(&mut self, dt: f32) {
        let parts = self.netlist.parts.clone();
        for (i, (_, spec)) in parts.iter().enumerate() {
            if let Model::Battery {
                series,
                parallel,
                cell_internal_resistance_ohm,
                cell_cutoff_v,
                cell_ocv_curve,
                ..
            } = &spec.model
            {
                let soc = self.state.battery_soc.get(&i).copied().unwrap_or(0.0);
                let cell_ocv = interpolate(cell_ocv_curve, soc);
                let current = self.state.battery_current_a.get(&i).copied().unwrap_or(0.0);
                let resistance = cell_internal_resistance_ohm * *series as f32 / *parallel as f32;
                let terminal = *series as f32 * cell_ocv - current * resistance;
                // Pack protection disconnects an empty pack.
                let voltage = if cell_ocv <= *cell_cutoff_v || soc <= 0.0 {
                    0.0
                } else {
                    terminal.max(0.0)
                };
                self.state.battery_voltage_v.insert(i, voltage);
            }
        }
        for (i, (_, spec)) in parts.iter().enumerate() {
            let on = spec.power.iter().all(|r| {
                let v = self.voltage(&(i, r.pin.clone()));
                v >= r.min_v && v <= r.max_v
            });
            self.state.powered[i] = on;
        }
        for (i, (_, spec)) in parts.iter().enumerate() {
            if let Model::Battery {
                parallel,
                cell_capacity_ah,
                ..
            } = &spec.model
            {
                let out = spec
                    .pins
                    .iter()
                    .find(|(_, p)| matches!(p, Pin::PowerOut(PowerSource::Battery)))
                    .map(|(name, _)| (i, name.clone()));
                let current = out.map_or(0.0, |o| self.load(&o, 0));
                self.state.battery_current_a.insert(i, current);
                let capacity_as = cell_capacity_ah * *parallel as f32 * 3600.0;
                if let Some(soc) = self.state.battery_soc.get_mut(&i) {
                    *soc = (*soc - current * dt / capacity_as).max(0.0);
                }
            }
        }
    }

    /// Current drawn from a power output.
    fn load(&self, out: &PinId, depth: usize) -> f32 {
        if depth > 32 {
            return 0.0;
        }
        let mut total = 0.0;
        for (input, src) in &self.netlist.feeds {
            if src == out {
                total += self.input_load(input, depth + 1);
            }
        }
        // Loads inside the part itself on its own rail (e.g. a microcontroller core on 3V3).
        if self.state.powered[out.0] {
            total += self.netlist.parts[out.0]
                .1
                .power
                .iter()
                .filter(|r| r.pin == out.1)
                .map(|r| r.current_a)
                .sum::<f32>();
        }
        total
    }

    fn input_load(&self, input: &PinId, depth: usize) -> f32 {
        let (part, spec) = (input.0, &self.netlist.parts[input.0].1);
        let mut total = 0.0;
        if self.state.powered[part] {
            total += spec
                .power
                .iter()
                .filter(|r| r.pin == input.1)
                .map(|r| r.current_a)
                .sum::<f32>();
        }
        let vin = self.voltage(input);
        for (pin, def) in &spec.pins {
            if let Pin::PowerOut(PowerSource::Regulated {
                from,
                quiescent_a,
                efficiency,
                ..
            }) = def
                && from == &input.1
                && vin > 0.0
            {
                let out_id = (part, pin.clone());
                let out_current = self.load(&out_id, depth + 1);
                let vout = self.voltage(&out_id);
                total += quiescent_a
                    + match efficiency {
                        Some(eff) => vout * out_current / (eff * vin),
                        None => out_current,
                    };
            }
        }
        if let Model::MotorDriver { motor_supply, .. } = &spec.model
            && motor_supply == &input.1
        {
            for (motor, state) in &self.state.motors {
                if self.netlist.motor_channel.get(motor).map(|c| c.0) == Some(part) {
                    total += state.supply_current_a;
                }
            }
        }
        total
    }
}

/// Simulation RNG for sensor noise, seeded from `SimSeed`.
#[derive(Resource)]
pub struct SimRng(pub ChaCha8Rng);

pub(crate) struct CircuitPlugin;

impl Plugin for CircuitPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            FixedUpdate,
            (
                sense,
                control,
                drive_motors,
                step_wheels,
                apply_torques,
                apply_wheel_forces,
                power,
            )
                .chain(),
        );
    }
}

/// Microcontroller view of the robot: what the program can read and write.
pub struct McuIo<'a> {
    pub time_s: f32,
    /// Time since the previous tick.
    pub dt_s: f32,
    netlist: &'a Netlist,
    state: &'a CircuitState,
    outputs: &'a mut BTreeMap<String, f32>,
    radio: Radio,
}

impl McuIo<'_> {
    fn device(&self, name: &str) -> Option<usize> {
        let (i, _) = self.netlist.part(name)?;
        (self.netlist.readable.contains(&i) && self.state.powered[i]).then_some(i)
    }

    /// Latest distance, or `None` when out of range, unpowered or not wired.
    pub fn range_m(&self, device: &str) -> Option<f32> {
        self.device(device)
            .and_then(|i| self.state.ranges_m.get(&i).copied().flatten())
    }

    pub fn imu(&self, device: &str) -> Option<ImuReading> {
        self.device(device)
            .and_then(|i| self.state.imus.get(&i).copied())
    }

    pub fn encoder_count(&self, device: &str) -> Option<i64> {
        self.device(device)
            .and_then(|i| self.state.encoder_counts.get(&i).copied())
    }

    pub fn digital_write(&mut self, pin: &str, high: bool) {
        self.outputs
            .insert(pin.to_string(), if high { 1.0 } else { 0.0 });
    }

    /// Duty cycle 0..1.
    pub fn pwm_write(&mut self, pin: &str, duty: f32) {
        self.outputs.insert(pin.to_string(), duty.clamp(0.0, 1.0));
    }

    pub fn radio(&self, channel: usize) -> f32 {
        self.radio.channels.get(channel).copied().unwrap_or(0.0)
    }
}

type ChassisQuery<'a> = (
    Entity,
    &'a mut Circuit,
    &'a Position,
    &'a Rotation,
    &'a LinearVelocity,
    &'a AngularVelocity,
);

fn sense(
    time: Res<Time>,
    spatial: SpatialQuery,
    colliders: Query<&ColliderOf>,
    mut rng: ResMut<SimRng>,
    gravity: Res<Gravity>,
    mut circuits: Query<ChassisQuery>,
) {
    let dt = time.delta_secs();
    for (entity, mut circuit, position, rotation, velocity, angular) in &mut circuits {
        let circuit = &mut *circuit;
        let now = circuit.state.time_s;
        let mut own = circuit.bodies.clone();
        own.push(entity);
        let not_own = |e: Entity| colliders.get(e).is_ok_and(|c| !own.contains(&c.body));

        for (part, local) in circuit.range_mounts.clone() {
            let Model::RangeSensor {
                min_range_m,
                max_range_m,
                fov_deg,
                rate_hz,
                noise_fraction,
                resolution_m,
                ..
            } = circuit.netlist.parts[part].1.model
            else {
                continue;
            };
            if !due(&mut circuit.next_sample_s, part, now, rate_hz) {
                continue;
            }
            if !circuit.state.powered[part] {
                circuit.state.ranges_m.insert(part, None);
                circuit.state.rays.remove(&part);
                continue;
            }
            let origin = position.0 + rotation.0 * local.translation;
            let facing = rotation.0 * local.rotation;
            let half = (fov_deg / 2.0).to_radians();
            let mut nearest: Option<f32> = None;
            let mut rays = Vec::new();
            for (yaw, pitch) in cone_offsets(half) {
                let dir = facing * Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0) * Vec3::NEG_Z;
                let Ok(dir) = Dir3::new(dir) else { continue };
                let hit = spatial.cast_ray_predicate(
                    origin,
                    dir,
                    max_range_m,
                    true,
                    &SpatialQueryFilter::default(),
                    &not_own,
                );
                let distance = hit.map(|h| h.distance);
                rays.push((
                    origin,
                    origin + dir * distance.unwrap_or(max_range_m),
                    hit.is_some(),
                ));
                if let Some(d) = distance {
                    nearest = Some(nearest.map_or(d, |n: f32| n.min(d)));
                }
            }
            let reading = nearest.map(|d| {
                let noise: f32 = rng.0.sample(StandardNormal);
                let noisy = d * (1.0 + noise_fraction * noise);
                ((noisy / resolution_m).round() * resolution_m).clamp(min_range_m, max_range_m)
            });
            circuit.state.ranges_m.insert(part, reading);
            circuit.state.rays.insert(part, rays);
        }

        let accel_world = circuit
            .prev_velocity
            .map_or(Vec3::ZERO, |prev| (velocity.0 - prev) / dt.max(1e-6))
            - gravity.0;
        circuit.prev_velocity = Some(velocity.0);
        for (part, local) in circuit.imu_mounts.clone() {
            let Model::Imu {
                rate_hz,
                accel_range_g,
                gyro_range_dps,
                accel_noise_g_per_sqrt_hz,
                gyro_noise_dps_per_sqrt_hz,
                ..
            } = circuit.netlist.parts[part].1.model
            else {
                continue;
            };
            if !due(&mut circuit.next_sample_s, part, now, rate_hz) || !circuit.state.powered[part]
            {
                continue;
            }
            let to_sensor = (rotation.0 * local.rotation).inverse();
            let bandwidth = (rate_hz / 2.0).sqrt();
            let mut noise = || {
                Vec3::new(
                    rng.0.sample(StandardNormal),
                    rng.0.sample(StandardNormal),
                    rng.0.sample(StandardNormal),
                )
            };
            let g = 9.81;
            let accel = (to_sensor * accel_world
                + noise() * accel_noise_g_per_sqrt_hz * g * bandwidth)
                .clamp(
                    Vec3::splat(-accel_range_g * g),
                    Vec3::splat(accel_range_g * g),
                );
            let gyro_limit = gyro_range_dps.to_radians();
            let gyro = (to_sensor * angular.0
                + noise() * gyro_noise_dps_per_sqrt_hz.to_radians() * bandwidth)
                .clamp(Vec3::splat(-gyro_limit), Vec3::splat(gyro_limit));
            circuit.state.imus.insert(
                part,
                ImuReading {
                    accel_mps2: accel,
                    gyro_rad_s: gyro,
                },
            );
        }

        for (part, mount, last_angle) in circuit.encoders.iter_mut() {
            let angle = circuit.motors[*mount].angle;
            if circuit.state.powered[*part] {
                let (
                    Model::Encoder {
                        counts_per_motor_rev,
                        ..
                    },
                    Model::DcMotor { gear_ratio, .. },
                ) = (
                    &circuit.netlist.parts[*part].1.model,
                    &circuit.netlist.parts[circuit.motors[*mount].part].1.model,
                )
                else {
                    continue;
                };
                let counts_per_rad = counts_per_motor_rev * gear_ratio / TAU;
                let total = circuit.state.encoder_counts.entry(*part).or_insert(0);
                let before = (*last_angle * counts_per_rad).floor() as i64;
                let after = (angle * counts_per_rad).floor() as i64;
                *total += after - before;
            }
            *last_angle = angle;
        }
    }
}

fn due(next: &mut HashMap<usize, f32>, part: usize, now: f32, rate_hz: f32) -> bool {
    let at = next.entry(part).or_insert(0.0);
    if now + 1e-6 < *at {
        return false;
    }
    *at = (*at + 1.0 / rate_hz).max(now);
    true
}

/// Ray directions covering a cone: the axis plus two rings.
fn cone_offsets(half_angle: f32) -> Vec<(f32, f32)> {
    let mut offsets = vec![(0.0, 0.0)];
    for (ring, count) in [(0.5, 6), (1.0, 10)] {
        for k in 0..count {
            let a = TAU * k as f32 / count as f32;
            offsets.push((half_angle * ring * a.cos(), half_angle * ring * a.sin()));
        }
    }
    offsets
}

fn control(time: Res<Time>, mut circuits: Query<(&mut Circuit, Option<&Radio>)>) {
    let dt = time.delta_secs();
    for (mut circuit, radio) in &mut circuits {
        let circuit = &mut *circuit;
        circuit.state.time_s += dt;
        let Some(mcu) = circuit.netlist.controller else {
            continue;
        };
        if !circuit.state.powered[mcu] {
            circuit.outputs.clear();
            circuit.controller_was_on = false;
            continue;
        }
        let now = circuit.state.time_s;
        if !circuit.controller_was_on {
            circuit.controller.reset();
            circuit.controller_was_on = true;
            circuit.next_tick_s = now;
            circuit.last_tick_s = now;
        }
        if now + 1e-6 < circuit.next_tick_s {
            continue;
        }
        let Model::Microcontroller { loop_rate_hz, .. } = circuit.netlist.parts[mcu].1.model else {
            continue;
        };
        circuit.next_tick_s = (circuit.next_tick_s + 1.0 / loop_rate_hz).max(now);
        let mut io = McuIo {
            time_s: now,
            dt_s: now - circuit.last_tick_s,
            netlist: &circuit.netlist,
            state: &circuit.state,
            outputs: &mut circuit.outputs,
            radio: radio.copied().unwrap_or_default(),
        };
        circuit.controller.tick(&mut io);
        circuit.last_tick_s = now;
    }
}

fn drive_motors(
    time: Res<Time>,
    mut circuits: Query<(
        Entity,
        &mut Circuit,
        &Rotation,
        &AngularVelocity,
        Option<&mut Wheels>,
    )>,
    wheel_bodies: Query<&AngularVelocity, Without<Circuit>>,
) {
    let dt = time.delta_secs();
    for (chassis, mut circuit, rotation, chassis_spin, mut sim_wheels) in &mut circuits {
        let circuit = &mut *circuit;
        circuit.pending_torques.clear();
        for m in 0..circuit.motors.len() {
            let part = circuit.motors[m].part;
            let speed = match &circuit.motors[m].shaft {
                Shaft::Body { wheel, axis } => {
                    let Ok(wheel_spin) = wheel_bodies.get(*wheel) else {
                        continue;
                    };
                    (wheel_spin.0 - chassis_spin.0).dot(rotation.0 * *axis)
                }
                Shaft::Wheel(i) => match sim_wheels.as_ref().and_then(|w| w.wheels.get(*i)) {
                    Some(wheel) => wheel.spin_rad_s,
                    None => continue,
                },
            };
            circuit.motors[m].angle += speed * dt;
            let Some(params) = DcMotorParams::from_model(&circuit.netlist.parts[part].1.model)
            else {
                continue;
            };
            let Some(&(driver, channel)) = circuit.netlist.motor_channel.get(&part) else {
                continue;
            };
            let Model::MotorDriver {
                motor_supply,
                channels,
                standby,
                peak_current_a,
                ..
            } = circuit.netlist.parts[driver].1.model.clone()
            else {
                continue;
            };
            let ch = &channels[channel];
            let input = |pin: &str| {
                circuit.input_high(
                    circuit
                        .netlist
                        .driver_inputs
                        .get(&(driver, pin.to_string())),
                )
            };
            let enabled =
                circuit.state.powered[driver] && standby.as_ref().is_none_or(|s| input(s) > 0.5);
            let (in1, in2, duty) = (input(&ch.in1) > 0.5, input(&ch.in2) > 0.5, input(&ch.pwm));
            let supply = circuit.voltage(&(driver, motor_supply));
            // TB6612-style truth table: one input high drives, both high brakes, both low coasts.
            let voltage = match (enabled, in1, in2) {
                (true, true, false) => Some(duty * supply),
                (true, false, true) => Some(-duty * supply),
                (true, true, true) => Some(0.0),
                _ => None,
            };
            let current = voltage.map_or(0.0, |v| {
                ((v - params.back_emf_constant * speed) / params.resistance_ohm)
                    .clamp(-peak_current_a, peak_current_a)
            });
            let torque =
                params.torque_constant * current - params.friction_torque_nm * (speed / 0.5).tanh();
            let supply_current = match voltage {
                Some(v) if v != 0.0 => (duty * current * v.signum()).max(0.0),
                _ => 0.0,
            };
            circuit.state.motors.insert(
                part,
                MotorState {
                    voltage_v: voltage.unwrap_or(0.0),
                    current_a: current,
                    torque_nm: torque,
                    speed_rad_s: speed,
                    supply_current_a: supply_current,
                },
            );
            match &circuit.motors[m].shaft {
                Shaft::Body { wheel, axis } => {
                    let axis = rotation.0 * *axis;
                    let wheel = *wheel;
                    circuit.pending_torques.push((wheel, axis * torque));
                    circuit.pending_torques.push((chassis, -axis * torque));
                }
                Shaft::Wheel(i) => {
                    if let Some(w) = sim_wheels.as_mut().and_then(|w| w.wheels.get_mut(*i)) {
                        w.drive_torque_nm += torque;
                    }
                }
            }
        }
    }
}

fn apply_torques(mut circuits: Query<&mut Circuit>, mut forces: Query<Forces>) {
    for mut circuit in &mut circuits {
        for (body, torque) in circuit.pending_torques.drain(..) {
            if let Ok(mut f) = forces.get_mut(body) {
                f.apply_torque(torque);
            }
        }
    }
}

fn power(time: Res<Time>, mut circuits: Query<&mut Circuit>) {
    let dt = time.delta_secs();
    for mut circuit in &mut circuits {
        circuit.solve_power(dt);
    }
}
