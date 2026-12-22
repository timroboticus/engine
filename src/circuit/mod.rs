//! Runs a validated [`Netlist`] on a physical body: power flow, sensors, motors and the
//! controller program on the microcontroller.

mod joints;
mod mcu;
mod motors;
mod optics;
mod power;
mod program;
mod sensors;
mod tags;

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use bevy::prelude::*;
use mujoco_rs::prelude::*;
use rand_chacha::ChaCha8Rng;

pub use joints::{Clutch, JointControl, JointReading};
pub use mcu::{Controller, McuIo, Radio};
pub use motors::DcMotorParams;
pub use program::{Program, ProgramIo};
pub use sensors::encoder_counts_per_rad;
pub use tags::{Tag, TagFormat, TagPicture, TagSeen};

use crate::assembly::Netlist;
use crate::camera::{CameraMount, CameraState};
use crate::catalog::Model;
use crate::computer::{ComputerState, PolicyCommand, Vision, Workload};
use crate::health::{Cause, GearSpec, Health};
use crate::imperfect::{ImperfectRng, Imperfections};
use crate::mj::{quat_to_mj, vec_to_mj};
use crate::scene::BodyDef;
use crate::sim::{
    Data, HARD_S, JointExtra, JointExtras, ModelIds, PHYSICS_HZ, clutch_name, horn, play_name,
};
use crate::weather::Weather;
use joints::{Bus, JointMount};
use motors::Drive;
use mujoco_rs::wrappers::mj_editing::MjtLimited;
use optics::LampMount;
use power::PowerNet;
use program::Running;
pub(crate) use sensors::SampleClock;
use sensors::{EncoderMount, ImuBias, cone};
use tags::TagReader;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImuReading {
    /// Specific force in the sensor frame (reads +9.81 on Y when level and still).
    pub accel_mps2: Vec3,
    pub gyro_rad_s: Vec3,
    /// Direction away from the ground in the sensor frame, from sensors that work it out.
    pub up: Option<Vec3>,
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
    /// `f64`, since one step uses less charge than an `f32` can tell apart.
    pub battery_soc: BTreeMap<usize, f64>,
    pub battery_voltage_v: BTreeMap<usize, f32>,
    pub battery_current_a: BTreeMap<usize, f32>,
    pub ranges_m: BTreeMap<usize, Option<f32>>,
    /// Rays of the last range measurement: (from, to, hit).
    pub rays: BTreeMap<usize, Vec<(Vec3, Vec3, bool)>>,
    pub imus: BTreeMap<usize, ImuReading>,
    /// Whether each switch is closed.
    pub switches: BTreeMap<usize, bool>,
    pub encoder_counts: BTreeMap<usize, i64>,
    pub motors: BTreeMap<usize, MotorState>,
    /// What each joint drive measures, while it is on.
    pub joints: BTreeMap<usize, JointReading>,
    /// With [`Imperfections::bus`]: how old the command that each joint drive follows was when it got there.
    pub command_age_s: BTreeMap<usize, f32>,
    pub computers: BTreeMap<usize, ComputerState>,
    pub cameras: BTreeMap<usize, CameraState>,
    /// Brightness of the robot's lamps, 0..1.
    pub lamps: BTreeMap<usize, f32>,
    /// Which parts no longer work. Empty without [`DamageEffects`](crate::health::DamageEffects).
    pub broken: Vec<bool>,
}

struct MotorMount {
    part: usize,
    /// The body whose hinge joint the motor drives (relative to its parent).
    body: String,
    /// `None` without a driver: the motor turns freely.
    drive: Option<Drive>,
    params: Option<DcMotorParams>,
}

struct SensorMount {
    part: usize,
    body: String,
    local: Transform,
    clock: SampleClock,
    /// Rays of a range sensor.
    cone: Vec<Quat>,
    /// Error of an IMU's idea of up, once drawn.
    tilt: Option<Quat>,
    /// With [`Imperfections::sensor_bias`], once drawn.
    bias: Option<ImuBias>,
    offset_m: Option<f32>,
}

/// Model ids of the mounts, resolved when the scene compiles.
#[derive(Default)]
struct Links {
    /// Per motor: actuator, qpos address, dof address.
    motors: Vec<Option<(usize, usize, usize)>>,
    joints: Vec<Option<(usize, usize, usize)>>,
    range_bodies: Vec<Option<usize>>,
    camera_bodies: Vec<Option<usize>>,
    /// Per IMU: accelerometer and gyro sensor addresses, and its body.
    imus: Vec<Option<(usize, usize, usize)>>,
    switch_bodies: Vec<Option<usize>>,
    own_bodies: HashSet<usize>,
}

/// A robot's electronics. Put it on the root entity of the robot's
/// [`BodyTree`](crate::scene::BodyTree); mounts name bodies of that tree.
#[derive(Component)]
pub struct Circuit {
    pub netlist: Netlist,
    pub state: CircuitState,
    /// Heat and damage.
    pub health: Health,
    /// Bodies that parts sit on.
    places: BTreeMap<usize, String>,
    /// Levels the controller writes to its pins (0..1).
    pub outputs: BTreeMap<String, f32>,
    controller: Box<dyn Controller>,
    range_mounts: Vec<SensorMount>,
    imu_mounts: Vec<SensorMount>,
    /// Parts and the bodies that they are built into.
    switches: Vec<(usize, String)>,
    motors: Vec<MotorMount>,
    joints: Vec<JointMount>,
    program: Option<Running>,
    /// What [`Circuit::send_command`] told the program.
    operator: PolicyCommand,
    encoders: Vec<EncoderMount>,
    pub(crate) cameras: Vec<CameraMount>,
    tags: TagReader,
    films: bool,
    lamps: Vec<LampMount>,
    power: PowerNet,
    next_tick_s: f32,
    last_tick_s: f32,
    controller_was_on: bool,
    workload: Workload,
    vision: Option<Vision>,
    airflow_mps: f32,
    haze_per_m: f32,
    imperfect: Imperfections,
    buses: BTreeMap<usize, Bus>,
    /// As the model has it, by tendon name.
    play: Vec<(String, f32)>,
    /// With [`Imperfections::lens_dust`], per camera and optical range sensor: middle (x and y as shares of the
    /// picture's width), radius (the same) and cover (0..1) of the dust on its lens or window.
    dust: BTreeMap<usize, [f32; 4]>,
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
            health: Health::new(&netlist),
            places: BTreeMap::new(),
            power: PowerNet::new(&netlist),
            netlist,
            state,
            outputs: BTreeMap::new(),
            controller: Box::new(controller),
            range_mounts: Vec::new(),
            imu_mounts: Vec::new(),
            switches: Vec::new(),
            motors: Vec::new(),
            joints: Vec::new(),
            program: None,
            operator: PolicyCommand::default(),
            encoders: Vec::new(),
            cameras: Vec::new(),
            tags: TagReader::default(),
            films: true,
            lamps: Vec::new(),
            next_tick_s: 0.0,
            last_tick_s: 0.0,
            controller_was_on: false,
            workload: Workload::default(),
            vision: None,
            airflow_mps: 0.0,
            haze_per_m: 0.0,
            imperfect: Imperfections::default(),
            buses: BTreeMap::new(),
            play: Vec::new(),
            dust: BTreeMap::new(),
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

    /// Connects a part whose center is at `center` on `body` to the simulation, whatever kind it is.
    /// What looks or shines does so out of the middle of the part's front (−Z). Does nothing for
    /// parts that don't sense their surroundings or shine; motors and encoders have mounts of
    /// their own.
    pub fn mount(&mut self, name: &str, body: &str, center: Transform) -> Result<(), String> {
        self.place(name, body)?;
        let (_, spec) = self.netlist.part(name).expect("just found");
        let front = center * Transform::from_xyz(0.0, 0.0, -spec.size_m.2 / 2.0);
        match spec.model {
            Model::RangeSensor { .. } => self.mount_range_sensor(name, body, front),
            Model::Imu { .. } => self.mount_imu(name, body, center),
            Model::Switch { .. } => self.mount_switch(name, body),
            Model::Camera(_) => self.mount_camera(name, body, front),
            Model::Lamp { .. } => self.mount_lamp(name, body, front),
            _ => Ok(()),
        }
    }

    /// Says which body a part sits on, whose shocks it feels and which it warms. Motors sit on what holds the joint
    /// that they turn, with their drives and encoders. Parts that nobody places are on the trunk.
    pub fn place(&mut self, name: &str, body: &str) -> Result<(), String> {
        let found = self.netlist.part(name);
        let (part, _) = found.ok_or_else(|| format!("no part named `{name}`"))?;
        self.places.insert(part, body.into());
        Ok(())
    }

    /// Places a range sensor on `body` at `local`; it looks along its local −Z.
    pub fn mount_range_sensor(
        &mut self,
        name: &str,
        body: &str,
        local: Transform,
    ) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::RangeSensor { .. }))?;
        let Model::RangeSensor { fov_deg, .. } = self.netlist.parts[part].1.model else {
            unreachable!()
        };
        self.range_mounts.push(SensorMount {
            part,
            body: body.into(),
            local,
            clock: SampleClock::default(),
            cone: cone(fov_deg),
            tilt: None,
            bias: None,
            offset_m: None,
        });
        Ok(())
    }

    pub fn mount_imu(&mut self, name: &str, body: &str, local: Transform) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::Imu { .. }))?;
        self.imu_mounts.push(SensorMount {
            part,
            body: body.into(),
            local,
            clock: SampleClock::default(),
            cone: Vec::new(),
            tilt: None,
            bias: None,
            offset_m: None,
        });
        Ok(())
    }

    /// Builds a switch into `body`, where it feels everything that presses on that body.
    pub fn mount_switch(&mut self, name: &str, body: &str) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::Switch { .. }))?;
        self.switches.push((part, body.into()));
        Ok(())
    }

    /// Couples a motor's output shaft to the hinge joint of `body` (its housing sits on the
    /// parent). Its rotor inertia (× gear ratio²) and friction are added to the joint.
    pub fn mount_motor(&mut self, name: &str, body: &str) -> Result<(), String> {
        let part = self.part_with(name, |m| matches!(m, Model::DcMotor { .. }))?;
        self.motors.push(MotorMount {
            part,
            body: body.into(),
            drive: Drive::new(&self.netlist, &self.power, part),
            params: DcMotorParams::from_model(&self.netlist.parts[part].1.model),
        });
        Ok(())
    }

    /// Couples the motor of a joint drive, or a servo, to the hinge joint of `body`, through gears. The rotor's
    /// inertia and drag are added to the joint.
    pub fn mount_joint(
        &mut self,
        drive: &str,
        body: &str,
        control: JointControl,
    ) -> Result<(), String> {
        let part = self.part_with(drive, |m| {
            matches!(m, Model::JointDrive { .. } | Model::Servo { .. })
        })?;
        let mount = JointMount::new(&self.netlist, &self.power, part, body, control)
            .ok_or_else(|| format!("`{drive}` needs a brushless motor and an encoder"))?;
        self.joints.push(mount);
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
        let model = |part: usize| &self.netlist.parts[part].1.model;
        self.encoders.push(EncoderMount {
            part,
            motor: mount,
            counts_per_rad: encoder_counts_per_rad(model(part), model(motor_part))
                .expect("checked above"),
            last_angle: 0.0,
            zero: None,
        });
        Ok(())
    }

    pub(crate) fn joint_extras(&self) -> JointExtras {
        self.motors
            .iter()
            .filter_map(|m| {
                let p = m.params?;
                let extras = JointExtra {
                    armature: p.reflected_inertia_kg_m2,
                    friction: p.friction_torque_nm,
                    ..default()
                };
                Some((m.body.clone(), extras))
            })
            .chain(self.joints.iter().map(|j| {
                let (armature, friction, damping) = j.extras();
                let extras = JointExtra {
                    armature,
                    friction,
                    damping,
                    clutch_nm: j.clutch().map(|c| c.slip_nm),
                    play_rad: j.play_rad(&self.netlist, self.imperfect.gear_play),
                };
                (j.body.clone(), extras)
            }))
            .collect()
    }

    fn name(&self, part: usize) -> &str {
        &self.netlist.parts[part].0
    }

    pub(crate) fn add_to_spec(&self, spec: &mut MjSpec, prefix: &str) {
        let motors = self.motors.iter().map(|m| (m.part, m.body.clone()));
        let gear_play = self.imperfect.gear_play;
        let joints = self.joints.iter().map(|j| {
            let body = if j.horned(&self.netlist, gear_play) {
                horn(&j.body)
            } else {
                j.body.clone()
            };
            (j.motor, body)
        });
        for (part, body) in motors.chain(joints) {
            spec.add_actuator()
                .with_name(&format!("{prefix}{}", self.name(part)))
                .with_trntype(MjtTrn::mjTRN_JOINT)
                .with_target(&format!("{prefix}{body}"));
        }
        for mount in &self.joints {
            let Some(clutch) = mount.clutch() else {
                continue;
            };
            // Its plates hold as dry friction on the turn of the joint against the gears' side.
            let tendon = spec
                .add_tendon()
                .with_name(&format!("{prefix}{}", clutch_name(&mount.body)))
                .with_frictionloss(f64::from(clutch.slip_nm))
                .with_solref_friction([2.0 / PHYSICS_HZ, 1.0])
                .with_solimp_friction([0.9999, 0.9999, 0.001, 0.5, 2.0]);
            tendon.wrap_joint(&format!("{prefix}{}", mount.body), 1.0);
            tendon.wrap_joint(&format!("{prefix}{}", horn(&mount.body)), -1.0);
        }
        for mount in &self.joints {
            let Some(play) = mount.play_rad(&self.netlist, gear_play) else {
                continue;
            };
            // The teeth meet at either end of the play, as hard as things that touch.
            let half = f64::from(play / 2.0);
            let tendon = spec
                .add_tendon()
                .with_name(&format!("{prefix}{}", play_name(&mount.body)))
                .with_limited(MjtLimited::mjLIMITED_TRUE)
                .with_range([-half, half])
                .with_solref_limit([HARD_S, 1.0])
                .with_solimp_limit([0.95, 0.99, 0.001, 0.5, 2.0]);
            tendon.wrap_joint(&format!("{prefix}{}", mount.body), 1.0);
            tendon.wrap_joint(&format!("{prefix}{}", horn(&mount.body)), -1.0);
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

    /// Bodies whose hinges have a motor.
    pub fn driven_bodies(&self) -> BTreeSet<String> {
        let motors = self.motors.iter().map(|m| m.body.clone());
        motors
            .chain(self.joints.iter().map(|j| j.body.clone()))
            .collect()
    }

    fn gears(&self) -> Vec<GearSpec> {
        let motors = self.motors.iter().filter_map(|m| {
            let spec = &self.netlist.parts[m.part].1;
            let params = m.params?;
            let Model::DcMotor {
                stall_torque_nm,
                stall_current_a,
                free_speed_rpm,
                free_current_a,
                ..
            } = spec.model
            else {
                return None;
            };
            let encoders = self.encoders.iter();
            let limits = &spec.limits;
            let by_torque = |nm: f32| nm / params.torque_constant + free_current_a;
            Some(GearSpec {
                motor: m.part,
                with: encoders
                    .filter(|e| self.motors[e.motor].part == m.part)
                    .map(|e| e.part)
                    .collect(),
                body: m.body.clone(),
                // The common advice for motors with brushes: a quarter of the stall current for long.
                rated_nm: limits.rated_torque_nm.unwrap_or(0.25 * stall_torque_nm),
                breaking_nm: limits.breaking_torque_nm.unwrap_or(2.0 * stall_torque_nm),
                full_speed: free_speed_rpm * std::f32::consts::TAU / 60.0,
                life_h: limits.life_h.unwrap_or(300.0),
                resistance_ohm: params.resistance_ohm,
                phases: 1.0,
                continuous_a: Some(
                    limits
                        .rated_torque_nm
                        .map_or(0.25 * stall_current_a, by_torque),
                ),
                clutch: None,
            })
        });
        motors
            .chain(self.joints.iter().map(|j| j.gear(&self.netlist)))
            .collect()
    }

    pub(crate) fn link(&mut self, ids: &ModelIds, own_bodies: HashSet<usize>, root: &BodyDef) {
        let accelerometer = |s: &MjtSensor| *s == MjtSensor::mjSENS_ACCELEROMETER;
        let forces_known = ids.model.sensor_type().iter().any(accelerometer);
        let gears = self.gears();
        self.health
            .link(ids, &self.netlist, root, &self.places, gears, forces_known);
        let model = ids.model;
        let actuated = |part: usize, body: &str| {
            let joint = ids.joint_of(body)?;
            Some((
                ids.actuator(self.name(part))?,
                model.jnt_qposadr()[joint] as usize,
                model.jnt_dofadr()[joint] as usize,
            ))
        };
        let motors: Vec<_> = self
            .motors
            .iter()
            .map(|m| actuated(m.part, &m.body))
            .collect();
        let gear_play = self.imperfect.gear_play;
        let joints = self
            .joints
            .iter()
            .map(|j| {
                if j.horned(&self.netlist, gear_play) {
                    actuated(j.motor, &horn(&j.body))
                } else {
                    actuated(j.motor, &j.body)
                }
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
                    ids.body(&imu.body)?,
                ))
            })
            .collect();
        let range_bodies = self
            .range_mounts
            .iter()
            .map(|r| ids.body(&r.body))
            .collect();
        self.play.clear();
        self.links = Links {
            motors,
            joints,
            range_bodies,
            camera_bodies: self.cameras.iter().map(|c| ids.body(&c.body)).collect(),
            imus,
            switch_bodies: self.switches.iter().map(|s| ids.body(&s.1)).collect(),
            own_bodies,
        };
    }

    /// Builds this robot as one of many: every motor, drive and battery as it turned out, within the tolerance
    /// of its part times `amount` (0 to 1), drawn from `seed`. Call it after mounting, before the scene
    /// compiles. Without it, or with `amount` 0, every part is as its datasheet says.
    pub fn vary(&mut self, amount: f32, seed: u64) {
        if amount == 0.0 {
            return;
        }
        let draws = crate::spread::draw(&self.netlist.parts, amount, seed);
        for mount in &mut self.joints {
            mount.vary(&draws[mount.motor], &draws[mount.drive]);
        }
        for mount in &mut self.motors {
            let draw = &draws[mount.part];
            if let Some(params) = &mut mount.params {
                params.vary(draw);
            }
            if let Some(drive) = &mut mount.drive {
                drive.params.vary(draw);
            }
        }
        let parts = Arc::make_mut(&mut self.netlist.parts);
        for ((_, spec), draw) in parts.iter_mut().zip(&draws) {
            if let Model::Battery {
                cell_capacity_ah,
                cell_internal_resistance_ohm,
                ..
            } = &mut spec.model
            {
                *cell_capacity_ah *= draw.capacity;
                *cell_internal_resistance_ohm *= draw.internal_resistance;
            }
        }
    }

    pub fn set_battery_soc(&mut self, part: &str, soc: f32) {
        if let Some((i, _)) = self.netlist.part(part) {
            self.state
                .battery_soc
                .insert(i, f64::from(soc.clamp(0.0, 1.0)));
        }
    }

    /// Puts the robot into this weather. The simulation does so before every step; only
    /// [`Circuit::warm_up`] needs to know it earlier.
    pub fn expose(&mut self, weather: &Weather) {
        self.set_air(weather.wind_mps.length(), weather.haze_per_m());
    }

    /// Whether heat and damage change what the robot does.
    pub(crate) fn set_damage_effects(&mut self, on: bool) {
        self.health.set_effects(on);
        self.state.broken.clear();
        if on {
            let parts = 0..self.netlist.parts.len();
            let broken = parts.map(|i| self.health.out_of_order(i));
            self.state.broken.extend(broken);
        }
    }

    pub(crate) fn set_imperfections(&mut self, imperfect: Imperfections) {
        self.imperfect = imperfect;
    }

    /// Play of the gears as they wear, by tendon name: half of it either way, if that has changed. In steps of a
    /// tenth of their wear, since a change means a new model.
    pub(crate) fn new_play(&mut self) -> Option<Vec<(String, f32)>> {
        let gear_play = self.imperfect.gear_play;
        let mut play = Vec::new();
        for mount in &self.joints {
            let Some(new) = mount.play_rad(&self.netlist, gear_play) else {
                continue;
            };
            let wear = self.health.items[mount.motor].damage[Cause::Wear as usize].min(1.0) as f32;
            let worn = (wear * 10.0).floor() / 10.0;
            play.push((play_name(&mount.body), new * (1.0 + 3.0 * worn) / 2.0));
        }
        if play == self.play {
            return None;
        }
        self.play = play;
        Some(self.play.clone())
    }

    pub(crate) fn set_air(&mut self, airflow_mps: f32, haze_per_m: f32) {
        self.airflow_mps = airflow_mps;
        self.haze_per_m = haze_per_m;
    }

    /// The model that the onboard computers run.
    pub fn set_workload(&mut self, workload: Workload) {
        self.workload = workload;
    }

    /// The model that the onboard computers run on pictures.
    pub fn set_vision(&mut self, vision: Option<Vision>) {
        self.vision = vision;
    }

    /// Hands a picture to the vision model. `picture` is any number; it turns up in
    /// [`ComputerState::seen`] once the inference is done. While one is running, only the newest
    /// picture waits.
    pub fn look_at(&mut self, picture: u64) {
        for (&i, computer) in &mut self.state.computers {
            if self.state.powered[i] {
                computer.look_at(picture);
            }
        }
    }

    /// Asks the onboard computers for a decision: `command` reaches the firmware once the
    /// inference that computes it is done. While one is running, only the newest request waits.
    /// With a [`Program`], `command` is what its operator wants, and the program decides.
    pub fn send_command(&mut self, command: PolicyCommand) {
        if self.program.is_some() {
            self.operator = command;
            return;
        }
        for (&i, computer) in &mut self.state.computers {
            if self.state.powered[i] {
                computer.request(command);
            }
        }
    }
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

impl Circuit {
    /// Sensors, the controller and motor torques, before a physics step.
    pub(crate) fn before_step(
        &mut self,
        data: &mut Data,
        radio: Option<Radio>,
        rng: &mut ChaCha8Rng,
        imperfect: &mut ImperfectRng,
    ) {
        if self.imperfect.lens_dust {
            let dt = data.model().ffi().opt.timestep as f32;
            self.gather_dust(dt, &mut imperfect.dust);
        }
        self.sense(data, rng, imperfect);
        self.control(radio.unwrap_or_default());
        self.run_program();
        self.drive_motors(data);
        self.drive_joints(data, &mut imperfect.bus);
        self.drive_lamps();
    }

    /// Encoders, computers and the power net, after a physics step of `dt`.
    pub(crate) fn after_step(&mut self, data: &mut Data, ambient: AmbientTemperature, dt: f32) {
        self.state.time_s += dt;
        self.count_encoders(data);
        self.run_computers(ambient.0, dt);
        self.health.feel(data, dt);
        self.solve_power(dt);
    }
}
