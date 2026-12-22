//! DC motors and the drivers that switch them.

use std::f32::consts::TAU;

use super::power::PowerNet;
use super::{Circuit, MotorState};
use crate::assembly::{InputSource, Netlist};
use crate::catalog::Model;
use crate::sim::Data;
use crate::spread::PartDraw;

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
    /// As the motor turned out.
    pub(super) fn vary(&mut self, draw: &PartDraw) {
        self.torque_constant *= draw.torque_constant;
        self.back_emf_constant *= draw.torque_constant;
        self.resistance_ohm *= draw.winding_resistance;
        self.friction_torque_nm *= draw.friction;
    }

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

/// How a mounted motor is driven.
pub(super) struct Drive {
    pub params: DcMotorParams,
    driver: usize,
    supply: Option<usize>,
    in1: Option<InputSource>,
    in2: Option<InputSource>,
    pwm: Option<InputSource>,
    /// `None` if the driver has no standby input.
    standby: Option<Option<InputSource>>,
    peak_current_a: f32,
}

impl Drive {
    pub fn new(netlist: &Netlist, power: &PowerNet, motor: usize) -> Option<Self> {
        let &(driver, channel) = netlist.motor_channel.get(&motor)?;
        let Model::MotorDriver {
            motor_supply,
            channels,
            standby,
            peak_current_a,
            ..
        } = &netlist.parts[driver].1.model
        else {
            return None;
        };
        let input = |pin: &str| {
            netlist
                .driver_inputs
                .get(&(driver, pin.to_string()))
                .cloned()
        };
        let channel = &channels[channel];
        Some(Self {
            params: DcMotorParams::from_model(&netlist.parts[motor].1.model)?,
            driver,
            supply: power.id(&(driver, motor_supply.clone())),
            in1: input(&channel.in1),
            in2: input(&channel.in2),
            pwm: input(&channel.pwm),
            standby: standby.as_ref().map(|pin| input(pin)),
            peak_current_a: *peak_current_a,
        })
    }
}

impl Circuit {
    pub(super) fn drive_motors(&mut self, data: &mut Data) {
        let dt = data.model().ffi().opt.timestep as f32;
        for m in 0..self.motors.len() {
            let part = self.motors[m].part;
            let Some(Some((actuator, _, dof))) = self.links.motors.get(m).copied() else {
                continue;
            };
            let speed = data.qvel()[dof] as f32;
            let Some(drive) = &self.motors[m].drive else {
                continue;
            };
            let (params, peak_current_a) = (drive.params, drive.peak_current_a);
            let input = |source: &Option<InputSource>| match source {
                Some(InputSource::High) => 1.0,
                Some(InputSource::Controller(pin)) => self.outputs.get(pin).copied().unwrap_or(0.0),
                None => 0.0,
            };
            let enabled = self.state.powered[drive.driver]
                && drive.standby.as_ref().is_none_or(|s| input(s) > 0.5);
            let (in1, in2) = (input(&drive.in1) > 0.5, input(&drive.in2) > 0.5);
            let duty = input(&drive.pwm);
            let supply = drive
                .supply
                .map_or(0.0, |pin| self.power.voltage(&self.state, pin));
            // TB6612-style truth table: one input high drives, both high brakes, both low coasts.
            let voltage = match (enabled, in1, in2) {
                (true, true, false) => Some(duty * supply),
                (true, false, true) => Some(-duty * supply),
                (true, true, true) => Some(0.0),
                _ => None,
            };
            let voltage = voltage.filter(|_| !self.health.limp(part));
            let (resistance, magnets) = self.health.warm_motor(part);
            let current = voltage.map_or(0.0, |v| {
                ((v - params.back_emf_constant * magnets * speed)
                    / (params.resistance_ohm * resistance))
                    .clamp(-peak_current_a, peak_current_a)
            });
            // Gearbox and brush friction is the joint's frictionloss (see `joint_extras`).
            let torque = params.torque_constant * magnets * current;
            self.health.run_motor(
                part,
                current * current * params.resistance_ohm,
                params.friction_torque_nm * speed.abs(),
                dt,
            );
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
}
