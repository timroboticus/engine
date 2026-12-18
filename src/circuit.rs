//! Runs a validated [`Netlist`] on a physical body: power flow, sensors, motors and the
//! controller program on the microcontroller.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f32::consts::TAU;

use bevy::prelude::*;
use mujoco_rs::prelude::*;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

use crate::assembly::{InputSource, Netlist, PinId};
use crate::catalog::{Model, PartSpec, Pin, PowerSource, interpolate};
use crate::computer::{ComputerSpec, ComputerState, PolicyCommand, Workload};
use crate::mj::{quat_from_mj, quat_to_mj, vec_from_mj, vec_to_mj};
use crate::sim::{Data, JointExtras, ModelIds};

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
    pub computers: BTreeMap<usize, ComputerState>,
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
    /// The body whose hinge joint the motor drives (relative to its parent).
    body: String,
}

struct SensorMount {
    part: usize,
    body: String,
    local: Transform,
}

/// Model ids of the mounts, resolved when the scene compiles.
#[derive(Default)]
struct Links {
    /// Per motor: actuator, qpos address, dof address.
    motors: Vec<Option<(usize, usize, usize)>>,
    range_bodies: Vec<Option<usize>>,
    /// Per IMU: accelerometer and gyro sensor addresses.
    imus: Vec<Option<(usize, usize)>>,
    own_bodies: HashSet<usize>,
}

/// A robot's electronics. Put it on the root entity of the robot's
/// [`BodyTree`](crate::scene::BodyTree); mounts name bodies of that tree.
#[derive(Component)]
pub struct Circuit {
    pub netlist: Netlist,
    pub state: CircuitState,
    /// Levels the controller writes to its pins (0..1).
    pub outputs: BTreeMap<String, f32>,
    controller: Box<dyn Controller>,
    range_mounts: Vec<SensorMount>,
    imu_mounts: Vec<SensorMount>,
    motors: Vec<MotorMount>,
    /// Encoder part, motor mount index, shaft angle at the last count.
    encoders: Vec<(usize, usize, f32)>,
    next_sample_s: HashMap<usize, f32>,
    next_tick_s: f32,
    last_tick_s: f32,
    controller_was_on: bool,
    workload: Workload,
    links: Links,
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
            if matches!(spec.model, Model::Computer { .. }) {
                state
                    .computers
                    .insert(i, ComputerState::new(AmbientTemperature::default().0));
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
            next_sample_s: HashMap::new(),
            next_tick_s: 0.0,
            last_tick_s: 0.0,
            controller_was_on: false,
            workload: Workload::default(),
            links: Links::default(),
        }
    }

    fn part_with(&self, name: &str, want: fn(&Model) -> bool) -> Result<usize, String> {
        match self.netlist.part(name) {
            Some((i, spec)) if want(&spec.model) => Ok(i),
            Some((_, spec)) => Err(format!("`{name}` ({}) can't be mounted that way", spec.id)),
            None => Err(format!("no part named `{name}`")),
        }
    }

    /// Places a range sensor on `body` at `local`; it looks along its local −Z.
    pub fn mount_range_sensor(
        &mut self,
        name: &str,
        body: &str,
        local: Transform,
    ) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::RangeSensor { .. }))?;
        self.range_mounts.push(SensorMount {
            part,
            body: body.into(),
            local,
        });
        Ok(())
    }

    pub fn mount_imu(&mut self, name: &str, body: &str, local: Transform) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::Imu { .. }))?;
        self.imu_mounts.push(SensorMount {
            part,
            body: body.into(),
            local,
        });
        Ok(())
    }

    /// Couples a motor's output shaft to the hinge joint of `body` (its housing sits on the
    /// parent). Its rotor inertia (× gear ratio²) and friction are added to the joint.
    pub fn mount_motor(&mut self, name: &str, body: &str) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::DcMotor { .. }))?;
        self.motors.push(MotorMount {
            part,
            body: body.into(),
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

    pub(crate) fn joint_extras(&self) -> JointExtras {
        self.motors
            .iter()
            .filter_map(|m| {
                let p = DcMotorParams::from_model(&self.netlist.parts[m.part].1.model)?;
                Some((
                    m.body.clone(),
                    (p.reflected_inertia_kg_m2, p.friction_torque_nm),
                ))
            })
            .collect()
    }

    fn name(&self, part: usize) -> &str {
        &self.netlist.parts[part].0
    }

    pub(crate) fn add_to_spec(&self, spec: &mut MjSpec, prefix: &str) {
        for m in &self.motors {
            spec.add_actuator()
                .with_name(&format!("{prefix}{}", self.name(m.part)))
                .with_trntype(MjtTrn::mjTRN_JOINT)
                .with_target(&format!("{prefix}{}", m.body));
        }
        for imu in &self.imu_mounts {
            let site = format!("{prefix}{}", self.name(imu.part));
            let Some(body) = spec.body_mut(&format!("{prefix}{}", imu.body)) else {
                continue;
            };
            body.add_site()
                .with_name(&site)
                .with_pos(vec_to_mj(imu.local.translation))
                .with_quat(quat_to_mj(imu.local.rotation));
            spec.add_sensor()
                .with_name(&format!("{site} accel"))
                .with_type(MjtSensor::mjSENS_ACCELEROMETER)
                .with_objtype(MjtObjBase::mjOBJ_SITE)
                .with_objname(&site);
            spec.add_sensor()
                .with_name(&format!("{site} gyro"))
                .with_type(MjtSensor::mjSENS_GYRO)
                .with_objtype(MjtObjBase::mjOBJ_SITE)
                .with_objname(&site);
        }
    }

    pub(crate) fn link(&mut self, ids: &ModelIds, own_bodies: HashSet<usize>) {
        let model = ids.model;
        let motors: Vec<_> = self
            .motors
            .iter()
            .map(|m| {
                let joint = ids.joint_of(&m.body)?;
                let actuator = ids.actuator(self.name(m.part))?;
                Some((
                    actuator,
                    model.jnt_qposadr()[joint] as usize,
                    model.jnt_dofadr()[joint] as usize,
                ))
            })
            .collect();
        for (m, link) in self.motors.iter().zip(&motors) {
            if link.is_none() {
                warn!(
                    "motor `{}`: body `{}` has no hinge joint",
                    self.name(m.part),
                    m.body
                );
            }
        }
        let sensor_adr = |name: String| ids.sensor(&name).map(|s| model.sensor_adr()[s] as usize);
        let imus = self
            .imu_mounts
            .iter()
            .map(|imu| {
                let site = self.name(imu.part).to_string();
                Some((
                    sensor_adr(format!("{site} accel"))?,
                    sensor_adr(format!("{site} gyro"))?,
                ))
            })
            .collect();
        let range_bodies = self
            .range_mounts
            .iter()
            .map(|r| ids.body(&r.body))
            .collect();
        self.links = Links {
            motors,
            range_bodies,
            imus,
            own_bodies,
        };
    }

    pub fn set_battery_soc(&mut self, part: &str, soc: f32) {
        if let Some((i, _)) = self.netlist.part(part) {
            self.state.battery_soc.insert(i, soc.clamp(0.0, 1.0));
        }
    }

    /// The model that the onboard computers run.
    pub fn set_workload(&mut self, workload: Workload) {
        self.workload = workload;
    }

    /// Asks the onboard computers for a decision: `command` reaches the firmware once the
    /// inference that computes it is done. While one is running, only the newest request waits.
    pub fn send_command(&mut self, command: PolicyCommand) {
        for (&i, computer) in &mut self.state.computers {
            if self.state.powered[i] {
                computer.request(command);
            }
        }
    }

    /// Sets the computers to the temperature they reach when the workload has been running at
    /// `rate_hz` for an hour, instead of starting cold.
    pub fn warm_up(&mut self, rate_hz: f32, ambient: AmbientTemperature) {
        for (&i, computer) in &mut self.state.computers {
            let part = &self.netlist.parts[i].1;
            let (Some(spec), Model::Computer { supply, .. }) =
                (ComputerSpec::from_model(&part.model), &part.model)
            else {
                continue;
            };
            if let Some(Pin::PowerIn) = part.pins.get(supply)
                && let Some((_, volts)) = self.netlist.voltage_range(&(i, supply.clone()))
            {
                let idle_a = idle_current(part, supply);
                computer.warm_up(&spec, self.workload, rate_hz, ambient.0, volts, idle_a);
            }
        }
    }

    fn run_computers(&mut self, ambient_c: f32, dt: f32) {
        let mut computers = std::mem::take(&mut self.state.computers);
        for (&i, computer) in &mut computers {
            let part = &self.netlist.parts[i].1;
            let (Some(spec), Model::Computer { supply, .. }) =
                (ComputerSpec::from_model(&part.model), &part.model)
            else {
                continue;
            };
            let volts = self.voltage(&(i, supply.clone()));
            if volts == 0.0 {
                computer.shut_down = false;
            }
            let mut power_w = 0.0;
            if self.state.powered[i] {
                computer.compute(&spec, self.workload, self.state.time_s, dt);
                power_w = volts * (idle_current(part, supply) + computer.load_current_a);
            } else {
                computer.stop();
            }
            computer.heat(&spec, power_w, ambient_c, dt);
        }
        self.state.computers = computers;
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
            }) && !self.state.computers.get(&i).is_some_and(|c| c.shut_down);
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
        if let Model::Computer { supply, .. } = &spec.model
            && supply == &input.1
            && let Some(computer) = self.state.computers.get(&part)
        {
            total += computer.load_current_a;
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

fn idle_current(part: &PartSpec, supply: &str) -> f32 {
    part.power
        .iter()
        .filter(|r| r.pin == supply)
        .map(|r| r.current_a)
        .sum()
}

/// Temperature of the air around the robots, °C.
#[derive(Resource, Clone, Copy, Debug)]
pub struct AmbientTemperature(pub f32);

impl Default for AmbientTemperature {
    fn default() -> Self {
        Self(25.0)
    }
}

/// Simulation RNG for sensor noise, seeded from `SimSeed`.
#[derive(Resource)]
pub struct SimRng(pub ChaCha8Rng);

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

    /// Latest command from an onboard computer and its age in seconds. `None` before the first
    /// one, and when the computer is off or not wired.
    pub fn command(&self, device: &str) -> Option<(PolicyCommand, f32)> {
        let i = self.device(device)?;
        let (command, at) = self.state.computers.get(&i)?.command?;
        Some((command, self.time_s - at))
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

impl Circuit {
    /// Sensors, the controller and motor torques, before a physics step.
    pub(crate) fn before_step(
        &mut self,
        data: &mut Data,
        radio: Option<Radio>,
        rng: &mut ChaCha8Rng,
    ) {
        self.sense(data, rng);
        self.control(radio.unwrap_or_default());
        self.drive_motors(data);
    }

    /// Encoders, computers and the power net, after a physics step of `dt`.
    pub(crate) fn after_step(&mut self, data: &Data, ambient: AmbientTemperature, dt: f32) {
        self.state.time_s += dt;
        self.count_encoders(data);
        self.run_computers(ambient.0, dt);
        self.solve_power(dt);
    }

    fn body_pose(data: &Data, body: usize) -> Transform {
        Transform::from_translation(vec_from_mj(&data.xpos()[body]))
            .with_rotation(quat_from_mj(&data.xquat()[body]))
    }

    fn sense(&mut self, data: &mut Data, rng: &mut ChaCha8Rng) {
        let now = self.state.time_s;
        for k in 0..self.range_mounts.len() {
            let (part, local) = (self.range_mounts[k].part, self.range_mounts[k].local);
            let Model::RangeSensor {
                min_range_m,
                max_range_m,
                fov_deg,
                rate_hz,
                noise_fraction,
                resolution_m,
                ..
            } = self.netlist.parts[part].1.model
            else {
                continue;
            };
            if !due(&mut self.next_sample_s, part, now, rate_hz) {
                continue;
            }
            let Some(Some(body)) = self.links.range_bodies.get(k).copied() else {
                continue;
            };
            if !self.state.powered[part] {
                self.state.ranges_m.insert(part, None);
                self.state.rays.remove(&part);
                continue;
            }
            let pose = Self::body_pose(data, body) * local;
            let half = (fov_deg / 2.0).to_radians();
            let mut nearest: Option<f32> = None;
            let mut rays = Vec::new();
            for (yaw, pitch) in cone_offsets(half) {
                let dir =
                    pose.rotation * Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0) * Vec3::NEG_Z;
                let distance = cast(
                    data,
                    pose.translation,
                    dir,
                    max_range_m,
                    &self.links.own_bodies,
                );
                rays.push((
                    pose.translation,
                    pose.translation + dir * distance.unwrap_or(max_range_m),
                    distance.is_some(),
                ));
                if let Some(d) = distance {
                    nearest = Some(nearest.map_or(d, |n: f32| n.min(d)));
                }
            }
            let reading = nearest.map(|d| {
                let noise: f32 = rng.sample(StandardNormal);
                let noisy = d * (1.0 + noise_fraction * noise);
                ((noisy / resolution_m).round() * resolution_m).clamp(min_range_m, max_range_m)
            });
            self.state.ranges_m.insert(part, reading);
            self.state.rays.insert(part, rays);
        }

        for k in 0..self.imu_mounts.len() {
            let part = self.imu_mounts[k].part;
            let Model::Imu {
                rate_hz,
                accel_range_g,
                gyro_range_dps,
                accel_noise_g_per_sqrt_hz,
                gyro_noise_dps_per_sqrt_hz,
                ..
            } = self.netlist.parts[part].1.model
            else {
                continue;
            };
            let Some(Some((accel_adr, gyro_adr))) = self.links.imus.get(k).copied() else {
                continue;
            };
            if !due(&mut self.next_sample_s, part, now, rate_hz) || !self.state.powered[part] {
                continue;
            }
            let read = |adr: usize| {
                let s = &data.sensordata()[adr..adr + 3];
                vec_from_mj(&[s[0], s[1], s[2]])
            };
            // Noise density × sqrt(bandwidth), with the bandwidth at half the output rate.
            let bandwidth = (rate_hz / 2.0).sqrt();
            let mut noise = || {
                Vec3::new(
                    rng.sample(StandardNormal),
                    rng.sample(StandardNormal),
                    rng.sample(StandardNormal),
                )
            };
            let g = 9.81;
            let accel = (read(accel_adr) + noise() * accel_noise_g_per_sqrt_hz * g * bandwidth)
                .clamp(
                    Vec3::splat(-accel_range_g * g),
                    Vec3::splat(accel_range_g * g),
                );
            let gyro_limit = gyro_range_dps.to_radians();
            let gyro = (read(gyro_adr)
                + noise() * gyro_noise_dps_per_sqrt_hz.to_radians() * bandwidth)
                .clamp(Vec3::splat(-gyro_limit), Vec3::splat(gyro_limit));
            self.state.imus.insert(
                part,
                ImuReading {
                    accel_mps2: accel,
                    gyro_rad_s: gyro,
                },
            );
        }
    }

    fn control(&mut self, radio: Radio) {
        let Some(mcu) = self.netlist.controller else {
            return;
        };
        if !self.state.powered[mcu] {
            self.outputs.clear();
            self.controller_was_on = false;
            return;
        }
        let now = self.state.time_s;
        if !self.controller_was_on {
            self.controller.reset();
            self.controller_was_on = true;
            self.next_tick_s = now;
            self.last_tick_s = now;
        }
        if now + 1e-6 < self.next_tick_s {
            return;
        }
        let Model::Microcontroller { loop_rate_hz, .. } = self.netlist.parts[mcu].1.model else {
            return;
        };
        self.next_tick_s = (self.next_tick_s + 1.0 / loop_rate_hz).max(now);
        let mut io = McuIo {
            time_s: now,
            dt_s: now - self.last_tick_s,
            netlist: &self.netlist,
            state: &self.state,
            outputs: &mut self.outputs,
            radio,
        };
        self.controller.tick(&mut io);
        self.last_tick_s = now;
    }

    fn drive_motors(&mut self, data: &mut Data) {
        for m in 0..self.motors.len() {
            let part = self.motors[m].part;
            let Some(Some((actuator, _, dof))) = self.links.motors.get(m).copied() else {
                continue;
            };
            let speed = data.qvel()[dof] as f32;
            let Some(params) = DcMotorParams::from_model(&self.netlist.parts[part].1.model) else {
                continue;
            };
            let Some(&(driver, channel)) = self.netlist.motor_channel.get(&part) else {
                continue;
            };
            let Model::MotorDriver {
                motor_supply,
                channels,
                standby,
                peak_current_a,
                ..
            } = self.netlist.parts[driver].1.model.clone()
            else {
                continue;
            };
            let ch = &channels[channel];
            let input = |pin: &str| {
                self.input_high(self.netlist.driver_inputs.get(&(driver, pin.to_string())))
            };
            let enabled =
                self.state.powered[driver] && standby.as_ref().is_none_or(|s| input(s) > 0.5);
            let (in1, in2, duty) = (input(&ch.in1) > 0.5, input(&ch.in2) > 0.5, input(&ch.pwm));
            let supply = self.voltage(&(driver, motor_supply));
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
            // Gearbox and brush friction is the joint's frictionloss (see `joint_extras`).
            let torque = params.torque_constant * current;
            let supply_current = match voltage {
                Some(v) if v != 0.0 => (duty * current * v.signum()).max(0.0),
                _ => 0.0,
            };
            self.state.motors.insert(
                part,
                MotorState {
                    voltage_v: voltage.unwrap_or(0.0),
                    current_a: current,
                    torque_nm: torque,
                    speed_rad_s: speed,
                    supply_current_a: supply_current,
                },
            );
            data.ctrl_mut()[actuator] = torque as f64;
        }
    }

    fn count_encoders(&mut self, data: &Data) {
        for (part, mount, last_angle) in self.encoders.iter_mut() {
            let Some(Some((_, qpos, _))) = self.links.motors.get(*mount).copied() else {
                continue;
            };
            let angle = data.qpos()[qpos] as f32;
            if self.state.powered[*part] {
                let (
                    Model::Encoder {
                        counts_per_motor_rev,
                        ..
                    },
                    Model::DcMotor { gear_ratio, .. },
                ) = (
                    &self.netlist.parts[*part].1.model,
                    &self.netlist.parts[self.motors[*mount].part].1.model,
                )
                else {
                    continue;
                };
                let counts_per_rad = counts_per_motor_rev * gear_ratio / TAU;
                let total = self.state.encoder_counts.entry(*part).or_insert(0);
                let before = (*last_angle * counts_per_rad).floor() as i64;
                let after = (angle * counts_per_rad).floor() as i64;
                *total += after - before;
            }
            *last_angle = angle;
        }
    }
}

/// Distance along a ray to the first geom not in `own` bodies, within `max`.
fn cast(data: &mut Data, origin: Vec3, dir: Vec3, max: f32, own: &HashSet<usize>) -> Option<f32> {
    let mut travelled = 0.0;
    for _ in 0..8 {
        let from = origin + dir * travelled;
        let (geom, distance) = data.ray(&vec_to_mj(from), &vec_to_mj(dir), None, true, None, None);
        let geom = geom?;
        let reach = travelled + distance as f32;
        if reach > max {
            return None;
        }
        let body = data.model().geom_bodyid()[geom] as usize;
        if !own.contains(&body) {
            return Some(reach);
        }
        travelled = reach + 1e-4;
    }
    None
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
