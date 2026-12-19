//! The program on the microcontroller, and what it can read and write.

use std::collections::BTreeMap;

use bevy::prelude::*;

use super::{Circuit, CircuitState, ImuReading};
use crate::assembly::Netlist;
use crate::catalog::Model;
use crate::computer::PolicyCommand;

/// The program running on a robot's microcontroller.
pub trait Controller: Send + Sync + 'static {
    /// Called once per controller loop while the microcontroller is powered.
    fn tick(&mut self, io: &mut McuIo);
    /// Called when the microcontroller powers up (again).
    fn reset(&mut self) {}
}

/// No firmware, for robots without a microcontroller.
impl Controller for () {
    fn tick(&mut self, _: &mut McuIo) {}
}

/// Host input received by the microcontroller, like channels from an RC receiver.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Radio {
    pub channels: [f32; 8],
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

    /// Latest command from an onboard computer and its age in seconds. `None` before the first
    /// one, and when the computer is off or not wired.
    pub fn command(&self, device: &str) -> Option<(PolicyCommand, f32)> {
        let i = self.device(device)?;
        let (command, at) = self.state.computers.get(&i)?.command?;
        Some((command, self.time_s - at))
    }

    pub fn digital_write(&mut self, pin: &str, high: bool) {
        self.write(pin, if high { 1.0 } else { 0.0 });
    }

    /// Duty cycle 0..1.
    pub fn pwm_write(&mut self, pin: &str, duty: f32) {
        self.write(pin, duty.clamp(0.0, 1.0));
    }

    fn write(&mut self, pin: &str, level: f32) {
        if let Some(output) = self.outputs.get_mut(pin) {
            *output = level;
        } else {
            self.outputs.insert(pin.to_string(), level);
        }
    }

    pub fn radio(&self, channel: usize) -> f32 {
        self.radio.channels.get(channel).copied().unwrap_or(0.0)
    }
}

impl Circuit {
    pub(super) fn control(&mut self, radio: Radio) {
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
}
