//! An onboard computer running a trained model. The computation itself is not simulated, only its
//! consequences: how long an inference takes, the power it draws and the heat that becomes.

use crate::catalog::{Model, Thermal};

/// What the computer runs: the cost of one inference.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Workload {
    /// Multiply-accumulate operations per inference.
    pub macs: f64,
}

/// Enough for one target per joint of a humanoid.
pub const COMMAND_CHANNELS: usize = 32;
pub type PolicyCommand = [f32; COMMAND_CHANNELS];

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ComputerState {
    pub temperature_c: f32,
    pub fan_on: bool,
    /// Clock speed relative to full (below 1 while throttled).
    pub speed: f32,
    /// Time one inference takes at the current speed.
    pub latency_s: f32,
    /// Fraction of time spent computing, averaged over about a second.
    pub utilisation: f32,
    /// Turned itself off because of heat; stays off until its supply is cut.
    pub shut_down: bool,
    /// Latest finished command and when it was finished.
    pub command: Option<(PolicyCommand, f32)>,
    /// Current drawn on top of idle.
    pub load_current_a: f32,
    /// The running inference and the time it still needs at full speed.
    running: Option<(PolicyCommand, f32)>,
    /// Requested while busy. Only the newest waits: a robot wants the latest decision.
    waiting: Option<PolicyCommand>,
}

/// The constants of a [`Model::Computer`].
#[derive(Clone, Copy)]
pub(crate) struct ComputerSpec<'a> {
    pub full_load_extra_a: f32,
    gflops: f32,
    inference_efficiency: f32,
    overhead_s: f32,
    thermal: &'a Thermal,
}

impl<'a> ComputerSpec<'a> {
    pub fn from_model(model: &'a Model) -> Option<Self> {
        let Model::Computer {
            full_load_extra_a,
            gflops,
            inference_efficiency,
            overhead_s,
            thermal,
            ..
        } = model
        else {
            return None;
        };
        Some(Self {
            full_load_extra_a: *full_load_extra_a,
            gflops: *gflops,
            inference_efficiency: *inference_efficiency,
            overhead_s: *overhead_s,
            thermal,
        })
    }

    /// Time per inference at full speed. A multiply-accumulate is two operations.
    pub fn inference_s(&self, workload: Workload) -> f32 {
        let flops = 2.0 * workload.macs;
        self.overhead_s + (flops / (self.gflops * self.inference_efficiency) as f64 / 1e9) as f32
    }
}

impl ComputerState {
    pub fn new(ambient_c: f32) -> Self {
        Self {
            temperature_c: ambient_c,
            speed: 1.0,
            ..Default::default()
        }
    }

    pub fn request(&mut self, command: PolicyCommand) {
        self.waiting = Some(command);
    }

    /// Loses its work, as when the power is cut.
    pub(crate) fn stop(&mut self) {
        self.running = None;
        self.waiting = None;
        self.command = None;
        self.load_current_a = 0.0;
        self.utilisation = 0.0;
    }

    /// Computes for `dt`; finished commands become available.
    pub(crate) fn compute(&mut self, spec: &ComputerSpec, workload: Workload, now_s: f32, dt: f32) {
        let inference_s = spec.inference_s(workload);
        self.latency_s = inference_s / self.speed;
        let mut left = dt;
        while left > 0.0 {
            if self.running.is_none() {
                self.running = self.waiting.take().map(|c| (c, inference_s));
            }
            let Some((command, work_s)) = self.running.as_mut() else {
                break;
            };
            let needed = *work_s / self.speed;
            if needed > left {
                *work_s -= left * self.speed;
                left = 0.0;
            } else {
                left -= needed;
                self.command = Some((*command, now_s + dt - left));
                self.running = None;
            }
        }
        let busy = 1.0 - left / dt;
        self.utilisation += (busy - self.utilisation) * dt.min(1.0);
        self.load_current_a = busy * self.speed * spec.full_load_extra_a;
    }

    /// All electrical power ends up as heat in one lump that cools toward the ambient air.
    pub(crate) fn heat(&mut self, spec: &ComputerSpec, power_w: f32, ambient_c: f32, dt: f32) {
        let t = spec.thermal;
        let mut resistance = t.resistance_k_per_w;
        if let Some(fan) = &t.fan {
            self.fan_on = power_w > 0.0
                && self.temperature_c > if self.fan_on { fan.off_c } else { fan.on_c };
            if self.fan_on {
                resistance = fan.resistance_k_per_w;
            }
        }
        // Exact for constant power, so it is stable for any `dt`.
        let settled = ambient_c + power_w * resistance;
        let decay = (-dt / (resistance * t.heat_capacity_j_per_k)).exp();
        self.temperature_c = settled + (self.temperature_c - settled) * decay;

        let over =
            (self.temperature_c - t.throttle_start_c) / (t.throttle_full_c - t.throttle_start_c);
        self.speed = 1.0 - over.clamp(0.0, 1.0) * (1.0 - t.throttled_speed);
        if self.temperature_c >= t.shutdown_c {
            self.shut_down = true;
        }
    }

    /// Jumps to the temperature reached after running at `rate_hz` for an hour.
    pub(crate) fn warm_up(
        &mut self,
        spec: &ComputerSpec,
        workload: Workload,
        rate_hz: f32,
        ambient_c: f32,
        supply_v: f32,
        idle_a: f32,
    ) {
        for _ in 0..3600 {
            let busy = (spec.inference_s(workload) / self.speed * rate_hz).min(1.0);
            let current = idle_a + busy * self.speed * spec.full_load_extra_a;
            self.utilisation = busy;
            self.heat(spec, supply_v * current, ambient_c, 1.0);
            if self.shut_down {
                return self.stop();
            }
        }
    }
}
