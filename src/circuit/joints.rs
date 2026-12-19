//! Brushless motors on joint drives: each drive keeps its joint at the angle it was last told.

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
    /// Torque at the rotor per rad/s that iron losses and air cost.
    drag: f32,
    rotor_inertia: f32,
}

impl Motor {
    fn from_model(model: &Model) -> Option<Self> {
        let Model::BrushlessMotor {
            kv_rpm_per_v,
            torque_constant_nm_per_a,
            phase_resistance_ohm,
            no_load: (volts, amps),
            rotor_inertia_kg_m2,
        } = *model
        else {
            return None;
        };
        let no_load_speed = kv_rpm_per_v * volts * TAU / 60.0;
        Some(Self {
            torque_constant: torque_constant_nm_per_a,
            resistance_ohm: phase_resistance_ohm,
            drag: volts * amps / (no_load_speed * no_load_speed),
            rotor_inertia: rotor_inertia_kg_m2,
        })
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
        let Model::JointDrive {
            motor_supply,
            peak_current_a,
            ..
        } = model(drive)
        else {
            return None;
        };
        let Model::Encoder {
            counts_per_motor_rev,
            ..
        } = model(link.encoder)
        else {
            return None;
        };
        Some(Self {
            drive,
            motor: link.motor,
            body: body.into(),
            control,
            encoder: link.encoder,
            computer: link.computer,
            params: Motor::from_model(model(link.motor))?,
            supply: power.id(&(drive, motor_supply.clone())),
            peak_current_a: *peak_current_a,
            resolution_rad: TAU / (counts_per_motor_rev * control.gear_ratio),
        })
    }

    /// Armature, dry friction and damping that the motor adds to its joint.
    pub fn extras(&self) -> (f32, f32, f32) {
        let squared = self.control.gear_ratio * self.control.gear_ratio;
        let Motor {
            rotor_inertia,
            drag,
            ..
        } = self.params;
        (rotor_inertia * squared, 0.0, drag * squared)
    }
}

impl Circuit {
    pub(super) fn drive_joints(&mut self, data: &mut Data) {
        for (mount, link) in self.joints.iter().zip(&self.links.joints) {
            let &Some((actuator, qpos, dof)) = link else {
                continue;
            };
            let JointMount {
                control, params, ..
            } = mount;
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
            if let Some(target) = target.filter(|_| on && volts > 0.0) {
                let wanted = (control.stiffness_nm_per_rad * (target - angle)
                    - control.damping_nm_s_per_rad * speed)
                    .clamp(-limit, limit);
                // Amplitudes per phase: 3/2 of their product is power, and space vector
                // modulation reaches 1/√3 of the supply.
                let induced = params.torque_constant / 1.5 * speed * control.gear_ratio;
                let reach = volts / 3f32.sqrt();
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
                motor.supply_current_a = (1.5 * motor.voltage_v * current / volts).max(0.0);
            }
            data.ctrl_mut()[actuator] = f64::from(motor.torque_nm);
            self.state.motors.insert(mount.motor, motor);
        }
    }
}
