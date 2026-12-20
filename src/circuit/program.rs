//! A program on the onboard computer, such as a policy that walks.

use super::{Circuit, CircuitState, ImuReading, JointReading, TagPicture};
use crate::assembly::Netlist;
use crate::camera::DepthPicture;
use crate::computer::PolicyCommand;

/// Runs on an onboard computer beside the simulation's steps, like
/// [`Controller`](super::Controller) on a microcontroller. What it returns reaches the robot once
/// the computer would have finished computing it.
pub trait Program: Send + Sync + 'static {
    fn rate_hz(&self) -> f32;
    fn tick(&mut self, io: &ProgramIo) -> PolicyCommand;
    /// Called when the computer powers up (again).
    fn reset(&mut self) {}
}

/// What the program can read: devices that reach its computer, and what its operator wants.
pub struct ProgramIo<'a> {
    pub time_s: f32,
    /// The newest [`Circuit::send_command`].
    pub operator: PolicyCommand,
    computer: usize,
    netlist: &'a Netlist,
    state: &'a CircuitState,
}

impl ProgramIo<'_> {
    pub fn imu(&self, device: &str) -> Option<ImuReading> {
        let (i, _) = self.netlist.part(device)?;
        let here = self.netlist.host(i) == Some(self.computer);
        self.state
            .imus
            .get(&i)
            .copied()
            .filter(|_| here && self.state.powered[i])
    }

    /// Whether a switch is closed.
    pub fn switch(&self, device: &str) -> Option<bool> {
        let (i, _) = self.netlist.part(device)?;
        let here = self.netlist.host(i) == Some(self.computer);
        self.state.switches.get(&i).copied().filter(|_| here)
    }

    /// The newest distances that a depth camera has delivered.
    pub fn depth(&self, device: &str) -> Option<&DepthPicture> {
        let (i, _) = self.netlist.part(device)?;
        let here = self.netlist.camera_host.get(&i) == Some(&self.computer);
        let depth = self.state.cameras.get(&i)?.depth.as_deref();
        depth.filter(|_| here && self.state.powered[i])
    }

    /// The tags in the newest picture that was searched for them, see
    /// [`Circuit::look_for_tags`].
    pub fn tags(&self, device: &str) -> Option<&TagPicture> {
        let (i, _) = self.netlist.part(device)?;
        let here = self.netlist.camera_host.get(&i) == Some(&self.computer);
        let tags = self.state.cameras.get(&i)?.tags.as_ref();
        tags.filter(|_| here && self.state.powered[i])
    }

    /// What the named drive measures of its joint.
    pub fn joint(&self, drive: &str) -> Option<JointReading> {
        let (i, _) = self.netlist.part(drive)?;
        let here = self.netlist.drives.get(&i)?.computer == self.computer;
        self.state.joints.get(&i).copied().filter(|_| here)
    }
}

pub(super) struct Running {
    program: Box<dyn Program>,
    computer: usize,
    on: bool,
    next_tick_s: f32,
}

impl Circuit {
    /// Runs `program` on a computer. [`Circuit::send_command`] then reaches the program instead of
    /// the robot's devices.
    pub fn set_program(&mut self, computer: &str, program: impl Program) -> Result<(), String> {
        let computer = self.part_with(computer, |m| {
            matches!(m, crate::catalog::Model::Computer { .. })
        })?;
        self.program = Some(Running {
            program: Box::new(program),
            computer,
            on: false,
            next_tick_s: 0.0,
        });
        Ok(())
    }

    pub(super) fn run_program(&mut self) {
        let Some(running) = &mut self.program else {
            return;
        };
        let now = self.state.time_s;
        if !self.state.powered[running.computer] {
            running.on = false;
            return;
        }
        if !running.on {
            running.program.reset();
            running.on = true;
            running.next_tick_s = now;
        }
        if now + 1e-6 < running.next_tick_s {
            return;
        }
        // From the planned time, so that the rate is right although steps don't divide it.
        running.next_tick_s += 1.0 / running.program.rate_hz();
        let command = running.program.tick(&ProgramIo {
            time_s: now,
            operator: self.operator,
            computer: running.computer,
            netlist: &self.netlist,
            state: &self.state,
        });
        if let Some(computer) = self.state.computers.get_mut(&running.computer) {
            computer.request(command);
        }
    }
}
