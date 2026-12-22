//! Brushless motors on joint drives, and servos: each drive keeps its joint at the angle it was last told.

use std::f32::consts::TAU;

use serde::Deserialize;

use super::power::PowerNet;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use super::{Circuit, MotorState};
use crate::assembly::Netlist;
use crate::catalog::Model;
use crate::computer::PolicyCommand;
use crate::health::GearSpec;
use crate::sim::Data;
use crate::spread::PartDraw;

/// How a motor is geared to its joint, and the settings stored in its drive.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct JointControl {
    /// Turns of the motor per turn of the joint.
    pub gear_ratio: f32,
    /// Share of the torque that gets through the gears.
    pub gear_efficiency: f32,
    pub stiffness_nm_per_rad: f32,
    pub damping_nm_s_per_rad: f32,
    pub torque_limit_nm: f32,
    /// The limit instead while the computer asks for it.
    pub peak_torque_nm: f32,
    /// Which number of the computer's command asks for the peak, by being above 0. Joints may
    /// share it.
    pub peak_channel: Option<usize>,
    /// Which number of the computer's command is this joint's angle.
    pub channel: usize,
    /// For a servo in its wheel mode: the command is a speed (rad/s) and the joint turns without end. The
    /// stiffness then makes up for what it lags behind, as the integral part of a speed control does.
    #[serde(default)]
    pub by_speed: bool,
    /// Between the servo's output and the joint, such as a slip-clutch horn. None: geared straight to it.
    #[serde(default)]
    pub clutch: Option<Clutch>,
}

/// A friction clutch between a motor's gears and its joint. It turns the joint with up to `slip_nm` and slips
/// above, so that a blow that turns the joint harder doesn't reach the gears. While it slips it warms the motor
/// and wears; the drive's encoder measures the gears' side, so a slip shifts the joint against its command.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Clutch {
    /// At the joint.
    pub slip_nm: f32,
    /// Turns that it slips before its plates are worn out, as the maker gives them.
    pub life_turns: f32,
}

/// What a drive measures of its joint.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointReading {
    pub angle_rad: f32,
    pub velocity_rad_s: f32,
    /// Inside a servo that tells.
    pub temperature_c: Option<f32>,
}

#[derive(Clone, Copy)]
struct Motor {
    torque_constant: f32,
    resistance_ohm: f32,
    /// Volts across one winding per rad/s.
    induced: f32,
    /// Torque at the rotor per rad/s that iron losses and air cost.
    drag: f32,
    /// Torque at the rotor that it takes to turn at all.
    friction: f32,
    rotor_inertia: f32,
    /// Power in volts times amperes: amplitudes of three phases give 3/2 of their product.
    phases: f32,
    /// Share of the supply that reaches a winding: 1/√3 with space vector modulation.
    reach: f32,
}

impl Motor {
    fn from_model(model: &Model) -> Option<Self> {
        match *model {
            Model::BrushlessMotor {
                kv_rpm_per_v,
                torque_constant_nm_per_a,
                phase_resistance_ohm,
                no_load: (volts, amps),
                rotor_inertia_kg_m2,
            } => {
                let no_load_speed = kv_rpm_per_v * volts * TAU / 60.0;
                Some(Self {
                    torque_constant: torque_constant_nm_per_a,
                    resistance_ohm: phase_resistance_ohm,
                    induced: torque_constant_nm_per_a / 1.5,
                    drag: volts * amps / (no_load_speed * no_load_speed),
                    friction: 0.0,
                    rotor_inertia: rotor_inertia_kg_m2,
                    phases: 1.5,
                    reach: 1.0 / 3f32.sqrt(),
                })
            }
            Model::Servo {
                rated_v,
                free_speed_rpm,
                stall_torque_nm,
                stall_current_a,
                free_current_a,
                inertia_kg_m2,
                ..
            } => {
                let resistance = rated_v / stall_current_a;
                let free_speed = free_speed_rpm * TAU / 60.0;
                let torque_constant = stall_torque_nm / (stall_current_a - free_current_a);
                Some(Self {
                    torque_constant,
                    resistance_ohm: resistance,
                    induced: (rated_v - free_current_a * resistance) / free_speed,
                    drag: 0.0,
                    friction: free_current_a * torque_constant,
                    rotor_inertia: inertia_kg_m2,
                    phases: 1.0,
                    reach: 1.0,
                })
            }
            _ => None,
        }
    }
}

pub(super) struct JointMount {
    pub drive: usize,
    pub motor: usize,
    pub body: String,
    control: JointControl,
    encoder: usize,
    computer: usize,
    params: Motor,
    supply: Option<usize>,
    peak_current_a: f32,
    /// Of the joint, per step of the encoder.
    resolution_rad: f32,
    /// By speed: where the joint would be without a load.
    aim_rad: Option<f32>,
    thermometer: bool,
    /// Where its encoder reads 0, off the joint's zero.
    zero_rad: f32,
    pub(super) bus: BusLink,
    /// With [`Imperfections::bus`](crate::imperfect::Imperfections): the command that has got through, the one on
    /// its way with when it arrives and whether it is lost, and the same for its reading.
    delivered: Option<PolicyCommand>,
    incoming: Option<(f32, PolicyCommand, f32, bool)>,
    reading: Option<JointReading>,
    reply_at: Option<(f32, bool)>,
}

/// Where a drive's messages go, and how long each takes there.
#[derive(Clone, Copy, Debug)]
pub(super) struct BusLink {
    /// Its USB adapter.
    pub adapter: usize,
    pub command_s: f32,
    pub reading_s: f32,
}

/// A classic CAN data frame of 8 bytes, with its stuff bits and the gap after it (ISO 11898-1): about 130 bits.
const CAN_FRAME_BITS: f32 = 130.0;
/// A UART byte: start bit, 8 data bits, stop bit.
const UART_BYTE_BITS: f32 = 10.0;

impl BusLink {
    fn new(netlist: &Netlist, drive: usize, adapter: usize) -> Self {
        let model = |part: usize| &netlist.parts[part].1.model;
        let (command_s, reading_s) = match (model(drive), model(adapter)) {
            (
                Model::Servo {
                    baud, bus_bytes, ..
                },
                adapter,
            ) => {
                let most = match adapter {
                    Model::ServoAdapter { baud, .. } => baud.unwrap_or(f32::INFINITY),
                    _ => f32::INFINITY,
                };
                let baud = baud.unwrap_or(1e6).min(most);
                let (command, reading) = bus_bytes.unwrap_or((13.0, 16.0));
                let s = |bytes: f32| bytes * UART_BYTE_BITS / baud;
                (s(command), s(reading))
            }
            (_, Model::CanAdapter { bitrate, .. }) => {
                // A command frame, and the drive's answer with its angle.
                let frame = CAN_FRAME_BITS / bitrate.unwrap_or(1e6);
                (frame, frame)
            }
            _ => (0.0, 0.0),
        };
        Self {
            adapter,
            command_s,
            reading_s,
        }
    }
}

/// A servo or CAN bus as the computer uses it: for each new command it writes every drive its share, then reads
/// every drive's angle. A command that comes while it is busy waits; a newer one takes its place.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Bus {
    free_at: f32,
    /// When the last command that it carried was finished.
    sent: Option<f32>,
}

impl JointMount {
    pub fn new(
        netlist: &Netlist,
        power: &PowerNet,
        drive: usize,
        body: &str,
        control: JointControl,
    ) -> Option<Self> {
        let link = netlist.drives.get(&drive)?;
        let model = |part: usize| &netlist.parts[part].1.model;
        let (supply, peak_current_a) = match model(drive) {
            Model::JointDrive {
                motor_supply,
                peak_current_a,
                ..
            } => (motor_supply, *peak_current_a),
            Model::Servo {
                supply,
                stall_current_a,
                ..
            } => (supply, *stall_current_a),
            _ => return None,
        };
        let counts_per_motor_rev = match *model(link.encoder) {
            Model::Encoder {
                counts_per_motor_rev,
                ..
            } => counts_per_motor_rev,
            Model::Servo { counts_per_rev, .. } => counts_per_rev,
            _ => return None,
        };
        Some(Self {
            drive,
            motor: link.motor,
            body: body.into(),
            control,
            encoder: link.encoder,
            computer: link.computer,
            params: Motor::from_model(model(link.motor))?,
            supply: power.id(&(drive, supply.clone())),
            peak_current_a,
            resolution_rad: TAU / (counts_per_motor_rev * control.gear_ratio),
            aim_rad: None,
            bus: BusLink::new(netlist, drive, link.adapter),
            delivered: None,
            incoming: None,
            reading: None,
            reply_at: None,
            thermometer: matches!(
                model(drive),
                Model::Servo {
                    thermometer: true,
                    ..
                }
            ),
            zero_rad: 0.0,
        })
    }

    /// Makes it as its motor and its drive turned out.
    pub fn vary(&mut self, motor: &PartDraw, drive: &PartDraw) {
        let params = &mut self.params;
        params.torque_constant *= motor.torque_constant;
        params.induced *= motor.torque_constant;
        params.resistance_ohm *= motor.winding_resistance;
        params.friction *= motor.friction;
        params.drag *= motor.friction;
        let efficiency = self.control.gear_efficiency * drive.gear_efficiency;
        self.control.gear_efficiency = efficiency.min(1.0);
        self.zero_rad = drive.zero_offset_rad;
    }

    pub fn clutch(&self) -> Option<Clutch> {
        self.control.clutch
    }

    /// Play of the gears when new, with [`Imperfections::gear_play`](crate::imperfect::Imperfections). A clutch
    /// takes the place of the horn that it needs, so clutched joints have none.
    pub fn play_rad(&self, netlist: &Netlist, gear_play: bool) -> Option<f32> {
        if !gear_play || self.clutch().is_some() {
            return None;
        }
        match netlist.parts[self.drive].1.model {
            Model::Servo { backlash_deg, .. } => Some(backlash_deg.unwrap_or(1.0).to_radians()),
            _ => None,
        }
    }

    /// Whether the motor turns a horn of its own, beside the joint.
    pub fn horned(&self, netlist: &Netlist, gear_play: bool) -> bool {
        self.clutch().is_some() || self.play_rad(netlist, gear_play).is_some()
    }

    /// What the motor and its gears withstand.
    pub fn gear(&self, netlist: &Netlist) -> GearSpec {
        let spec = &netlist.parts[self.motor].1;
        let ratio = self.control.gear_ratio * self.control.gear_efficiency;
        let limits = &spec.limits;
        let Motor {
            torque_constant,
            resistance_ohm,
            friction,
            phases,
            ..
        } = self.params;
        // A bare motor runs its whole life, servos have small metal gears and brushes. All estimates.
        let (stall_nm, full_speed, life_h) = match spec.model {
            Model::Servo {
                stall_torque_nm,
                free_speed_rpm,
                ..
            } => (stall_torque_nm, free_speed_rpm * TAU / 60.0, 500.0),
            Model::BrushlessMotor {
                kv_rpm_per_v,
                no_load,
                ..
            } => (
                self.control.peak_torque_nm / ratio,
                kv_rpm_per_v * no_load.0 * TAU / 60.0,
                5000.0,
            ),
            _ => unreachable!("other motors have no drive"),
        };
        let rated = limits.rated_torque_nm;
        let usual = match spec.model {
            Model::Servo { .. } => 0.25 * stall_nm,
            _ => self.control.torque_limit_nm / ratio,
        };
        let continuous = rated.or(matches!(spec.model, Model::Servo { .. }).then_some(usual));
        GearSpec {
            motor: self.motor,
            with: vec![self.drive, self.encoder],
            body: self.body.clone(),
            rated_nm: rated.unwrap_or(usual) * ratio,
            breaking_nm: limits.breaking_torque_nm.unwrap_or(2.0 * stall_nm) * ratio,
            full_speed: full_speed / self.control.gear_ratio,
            life_h: limits.life_h.unwrap_or(life_h),
            resistance_ohm,
            phases,
            continuous_a: continuous.map(|nm| (nm + friction) / torque_constant),
            clutch: self.control.clutch,
        }
    }

    /// Armature, dry friction and damping that the motor adds to its joint.
    pub fn extras(&self) -> (f32, f32, f32) {
        let squared = self.control.gear_ratio * self.control.gear_ratio;
        let Motor {
            rotor_inertia,
            drag,
            friction,
            ..
        } = self.params;
        let friction = friction * self.control.gear_ratio;
        (rotor_inertia * squared, friction, drag * squared)
    }
}

impl Circuit {
    /// Starts the next round of messages on each bus that is free.
    fn use_buses(&mut self, lost: f32, rng: &mut ChaCha8Rng) {
        let now = self.state.time_s;
        for k in 0..self.joints.len() {
            let adapter = self.joints[k].bus.adapter;
            let bus = self.buses.entry(adapter).or_default();
            if now + 1e-6 < bus.free_at {
                continue;
            }
            let computer = self.state.computers.get(&self.joints[k].computer);
            let command = computer
                .and_then(|c| c.command)
                .filter(|c| Some(c.1) != bus.sent);
            let Some((command, made)) = command else {
                continue;
            };
            bus.sent = Some(made);
            let mut at = now;
            let on_bus = self.joints.iter_mut().filter(|j| j.bus.adapter == adapter);
            let mut on_bus: Vec<_> = on_bus.collect();
            for joint in &mut on_bus {
                at += joint.bus.command_s;
                joint.incoming = Some((at, command, made, rng.random::<f32>() < lost));
            }
            for joint in &mut on_bus {
                at += joint.bus.reading_s;
                joint.reply_at = Some((at, rng.random::<f32>() < lost));
            }
            self.buses.get_mut(&adapter).expect("just added").free_at = at;
        }
    }

    pub(super) fn drive_joints(&mut self, data: &mut Data, rng: &mut ChaCha8Rng) {
        let dt = data.model().ffi().opt.timestep as f32;
        let lost = self.imperfect.bus;
        if let Some(lost) = lost {
            self.use_buses(lost, rng);
        }
        let now = self.state.time_s;
        for (mount, link) in self.joints.iter_mut().zip(&self.links.joints) {
            let &Some((actuator, qpos, dof)) = link else {
                continue;
            };
            let (control, params) = (mount.control, mount.params);
            let speed = data.qvel()[dof] as f32;
            let counts =
                ((data.qpos()[qpos] as f32 - mount.zero_rad) / mount.resolution_rad).round();
            let on = self.state.powered[mount.drive]
                && self.state.powered[mount.encoder]
                && !self.health.out_of_order(mount.motor);
            let angle = counts * mount.resolution_rad;
            let reading = JointReading {
                angle_rad: angle,
                velocity_rad_s: speed,
                temperature_c: mount
                    .thermometer
                    .then(|| self.health.items[mount.drive].temperature_c),
            };
            let command = self.state.computers.get(&mount.computer);
            let mut command = command.and_then(|c| c.command).map(|(command, _)| command);
            let mut told = Some(reading);
            if lost.is_some() {
                if let Some((at, incoming, made, lost)) = mount.incoming
                    && at <= now + 1e-6
                {
                    mount.incoming = None;
                    if !lost {
                        mount.delivered = Some(incoming);
                        self.state.command_age_s.insert(mount.drive, now - made);
                    }
                }
                if let Some((at, lost)) = mount.reply_at
                    && at <= now + 1e-6
                {
                    mount.reply_at = None;
                    if !lost {
                        mount.reading = Some(reading);
                    }
                }
                command = mount.delivered;
                told = mount.reading;
            }
            match told.filter(|_| on) {
                Some(reading) => {
                    self.state
                        .encoder_counts
                        .insert(mount.encoder, counts as i64);
                    self.state.joints.insert(mount.drive, reading);
                }
                None => {
                    self.state.joints.remove(&mount.drive);
                }
            }
            let asked = |channel: usize| command.and_then(|c| c.get(channel).copied());
            let target = asked(control.channel);
            let peak = control
                .peak_channel
                .and_then(asked)
                .is_some_and(|p| p > 0.0);
            let limit = if peak {
                control.peak_torque_nm
            } else {
                control.torque_limit_nm
            };

            let volts = mount
                .supply
                .map_or(0.0, |pin| self.power.voltage(&self.state, pin));
            let mut motor = MotorState {
                speed_rad_s: speed,
                ..Default::default()
            };
            let rests = self.health.limp(mount.motor) || self.health.shut_off(mount.drive);
            let target = target.filter(|_| on && volts > 0.0 && !rests);
            let (resistance, magnets) = self.health.warm_motor(mount.motor);
            let resistance_ohm = params.resistance_ohm * resistance;
            let torque_constant = params.torque_constant * magnets;
            let goal = target.filter(|_| control.by_speed).map(|target| {
                let lag = mount.aim_rad.map_or(0.0, |aim| aim + target * dt - angle);
                let most = limit / control.stiffness_nm_per_rad.max(1e-6);
                (angle + lag.clamp(-most, most), target)
            });
            mount.aim_rad = goal.map(|(aim, _)| aim);
            if let Some(target) = target {
                let (aim, target_speed) = goal.unwrap_or((target, 0.0));
                let wanted = (control.stiffness_nm_per_rad * (aim - angle)
                    - control.damping_nm_s_per_rad * (speed - target_speed))
                    .clamp(-limit, limit);
                let induced = params.induced * magnets * speed * control.gear_ratio;
                let reach = volts * params.reach;
                let current = (wanted / (control.gear_ratio * torque_constant))
                    .clamp(-mount.peak_current_a, mount.peak_current_a)
                    .clamp(
                        (-reach - induced) / resistance_ohm,
                        (reach - induced) / resistance_ohm,
                    );
                motor.voltage_v = induced + current * resistance_ohm;
                motor.current_a = current;
                motor.torque_nm =
                    current * torque_constant * control.gear_ratio * control.gear_efficiency;
                motor.supply_current_a =
                    (params.phases * motor.voltage_v * current / volts).max(0.0);
            }
            let gears =
                motor.torque_nm.abs() / control.gear_efficiency * (1.0 - control.gear_efficiency);
            let turning = params.drag * (speed * control.gear_ratio).powi(2)
                + (gears + params.friction * control.gear_ratio) * speed.abs();
            self.health.run_motor(
                mount.motor,
                params.phases * motor.current_a * motor.current_a * params.resistance_ohm,
                turning,
                dt,
            );
            data.ctrl_mut()[actuator] = f64::from(motor.torque_nm);
            self.state.motors.insert(mount.motor, motor);
        }
    }
}
