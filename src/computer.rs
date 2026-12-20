//! An onboard computer running a trained model. The computation itself is not simulated, only its
//! consequences: how long an inference takes, the power it draws and the heat that becomes.

use bevy::prelude::*;

use crate::catalog::{Model, PartSpec, Thermal};

/// What the computer runs: the cost of one inference.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Workload {
    /// Multiply-accumulate operations per inference.
    pub macs: f64,
    /// Time of one inference on this computer at full speed, if somebody measured it. Used instead
    /// of `macs`: large models use a processor better than the estimate for small ones assumes.
    pub measured_s: Option<f32>,
}

impl Workload {
    pub fn macs(macs: f64) -> Self {
        Self {
            macs,
            measured_s: None,
        }
    }

    pub fn measured(seconds: f32) -> Self {
        Self {
            macs: 0.0,
            measured_s: Some(seconds),
        }
    }
}

/// A model that looks at pictures beside the one that makes decisions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vision {
    pub workload: Workload,
    /// Pictures it gets per second. Only for [`crate::circuit::Circuit::warm_up`].
    pub rate_hz: f32,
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
    /// The last picture that the vision model finished, and when.
    pub seen: Option<(u64, f32)>,
    decisions: Job<PolicyCommand>,
    vision: Job<u64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Job<T> {
    /// The running inference and the time it still needs at full speed.
    running: Option<(T, f32)>,
    /// Requested while busy. Only the newest waits: a robot wants the latest decision.
    waiting: Option<T>,
}

impl<T: Copy> Job<T> {
    /// Computes for as long as there is work and time `left`. Returns the last finished one and
    /// the time that was left then.
    fn run(&mut self, inference_s: f32, speed: f32, left: &mut f32) -> Option<(T, f32)> {
        let mut finished = None;
        while *left > 0.0 {
            if self.running.is_none() {
                self.running = self.waiting.take().map(|input| (input, inference_s));
            }
            let Some((input, work_s)) = self.running.as_mut() else {
                break;
            };
            let needed = *work_s / speed;
            if needed > *left {
                *work_s -= *left * speed;
                *left = 0.0;
            } else {
                *left -= needed;
                finished = Some((*input, *left));
                self.running = None;
            }
        }
        finished
    }
}

/// The constants of a [`Model::Computer`].
#[derive(Clone, Copy)]
pub(crate) struct ComputerSpec<'a> {
    pub full_load_extra_a: f32,
    gflops: f32,
    inference_efficiency: f32,
    overhead_s: f32,
    thermal: &'a Thermal,
    size_m: Vec3,
}

impl<'a> ComputerSpec<'a> {
    pub fn from_part(part: &'a PartSpec) -> Option<Self> {
        let Model::Computer {
            full_load_extra_a,
            gflops,
            inference_efficiency,
            overhead_s,
            thermal,
            ..
        } = &part.model
        else {
            return None;
        };
        Some(Self {
            full_load_extra_a: *full_load_extra_a,
            gflops: *gflops,
            inference_efficiency: *inference_efficiency,
            overhead_s: *overhead_s,
            thermal,
            size_m: part.size_m.into(),
        })
    }

    /// Thermal resistance in wind: what it has anyway together with that of a flat plate, as large
    /// as its two largest sides (Incropera's correlations for laminar flow and mixed convection,
    /// air at 300 K).
    fn blown(&self, resistance: f32, airflow_mps: f32) -> f32 {
        const CONDUCTIVITY: f32 = 0.0263;
        const VISCOSITY: f32 = 1.589e-5;
        const PRANDTL: f32 = 0.707;
        let length = self.size_m.max_element();
        let area = 2.0 * self.size_m.element_product() / self.size_m.min_element();
        let reynolds = airflow_mps * length / VISCOSITY;
        let nusselt = 0.664 * reynolds.sqrt() * PRANDTL.cbrt();
        let wind = nusselt * CONDUCTIVITY / length * area;
        (resistance.powi(-3) + wind.powi(3)).cbrt().recip()
    }

    /// Time per inference at full speed. A multiply-accumulate is two operations.
    pub fn inference_s(&self, workload: Workload) -> f32 {
        if let Some(seconds) = workload.measured_s {
            return seconds;
        }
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
        self.decisions.waiting = Some(command);
    }

    /// The picture that the vision model is working on.
    pub fn looking_at(&self) -> Option<u64> {
        self.vision.running.map(|(picture, _)| picture)
    }

    pub fn look_at(&mut self, picture: u64) {
        self.vision.waiting = Some(picture);
    }

    /// Loses its work, as when the power is cut.
    pub(crate) fn stop(&mut self) {
        self.decisions = Job::default();
        self.vision = Job::default();
        self.command = None;
        self.seen = None;
        self.load_current_a = 0.0;
        self.utilisation = 0.0;
    }

    /// Computes for `dt`; finished commands and pictures become available. Decisions go first, as
    /// with a higher priority for that program.
    pub(crate) fn compute(
        &mut self,
        spec: &ComputerSpec,
        workload: Workload,
        vision: Option<Vision>,
        now_s: f32,
        dt: f32,
    ) {
        let inference_s = spec.inference_s(workload);
        self.latency_s = inference_s / self.speed;
        let mut left = dt;
        if let Some((command, rest)) = self.decisions.run(inference_s, self.speed, &mut left) {
            self.command = Some((command, now_s + dt - rest));
        }
        if let Some(v) = vision {
            let inference_s = spec.inference_s(v.workload);
            if let Some((picture, rest)) = self.vision.run(inference_s, self.speed, &mut left) {
                self.seen = Some((picture, now_s + dt - rest));
            }
        }
        let busy = 1.0 - left / dt;
        self.utilisation += (busy - self.utilisation) * dt.min(1.0);
        self.load_current_a = busy * self.speed * spec.full_load_extra_a;
    }

    /// All electrical power ends up as heat in one lump that cools toward the ambient air.
    pub(crate) fn heat(
        &mut self,
        spec: &ComputerSpec,
        power_w: f32,
        ambient_c: f32,
        airflow_mps: f32,
        dt: f32,
    ) {
        let t = spec.thermal;
        let mut resistance = t.resistance_k_per_w;
        if let Some(fan) = &t.fan {
            self.fan_on = power_w > 0.0
                && self.temperature_c > if self.fan_on { fan.off_c } else { fan.on_c };
            if self.fan_on {
                resistance = fan.resistance_k_per_w;
            }
        }
        if airflow_mps > 0.0 {
            resistance = spec.blown(resistance, airflow_mps);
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

    /// Jumps to the temperature reached after an hour with `work_s` of computing (at full speed) to
    /// do every second.
    pub(crate) fn warm_up(
        &mut self,
        spec: &ComputerSpec,
        work_s: f32,
        ambient_c: f32,
        airflow_mps: f32,
        supply_v: f32,
        idle_a: f32,
    ) {
        for _ in 0..3600 {
            let busy = (work_s / self.speed).min(1.0);
            let current = idle_a + busy * self.speed * spec.full_load_extra_a;
            self.utilisation = busy;
            self.heat(spec, supply_v * current, ambient_c, airflow_mps, 1.0);
            if self.shut_down {
                return self.stop();
            }
        }
    }
}
