//! Brushless motors on joint drives, and servos: each drive keeps its joint at the angle it was last told.

use std::f32::consts::TAU;

use serde::Deserialize;

use super::power::PowerNet;
use super::{Circuit, MotorState};
use crate::assembly::Netlist;
use crate::catalog::Model;
use crate::sim::Data;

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
}

/// What a drive measures of its joint.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointReading {
    pub angle_rad: f32,
    pub velocity_rad_s: f32,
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
        })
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
    pub(super) fn drive_joints(&mut self, data: &mut Data) {
        let dt = data.model().ffi().opt.timestep as f32;
        for (mount, link) in self.joints.iter_mut().zip(&self.links.joints) {
            let &Some((actuator, qpos, dof)) = link else {
                continue;
            };
            let (control, params) = (mount.control, mount.params);
            let speed = data.qvel()[dof] as f32;
            let counts = (data.qpos()[qpos] as f32 / mount.resolution_rad).round();
            let on = self.state.powered[mount.drive] && self.state.powered[mount.encoder];
            let angle = counts * mount.resolution_rad;
            if on {
                self.state
                    .encoder_counts
                    .insert(mount.encoder, counts as i64);
                self.state.joints.insert(
                    mount.drive,
                    JointReading {
                        angle_rad: angle,
                        velocity_rad_s: speed,
                    },
                );
            } else {
                self.state.joints.remove(&mount.drive);
            }
            let command = self.state.computers.get(&mount.computer);
            let command = command.and_then(|c| c.command).map(|(command, _)| command);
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
            let target = target.filter(|_| on && volts > 0.0);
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
                let induced = params.induced * speed * control.gear_ratio;
                let reach = volts * params.reach;
                let current = (wanted / (control.gear_ratio * params.torque_constant))
                    .clamp(-mount.peak_current_a, mount.peak_current_a)
                    .clamp(
                        (-reach - induced) / params.resistance_ohm,
                        (reach - induced) / params.resistance_ohm,
                    );
                motor.voltage_v = induced + current * params.resistance_ohm;
                motor.current_a = current;
                motor.torque_nm =
                    current * params.torque_constant * control.gear_ratio * control.gear_efficiency;
                motor.supply_current_a =
                    (params.phases * motor.voltage_v * current / volts).max(0.0);
            }
            data.ctrl_mut()[actuator] = f64::from(motor.torque_nm);
            self.state.motors.insert(mount.motor, motor);
        }
    }
}
