//! Who feeds whom: supply voltages, currents and the heat of onboard computers.

use std::collections::BTreeMap;

use super::optics::full_lamp_current;
use super::{AmbientTemperature, Circuit, CircuitState};
use crate::assembly::{Netlist, PinId};
use crate::catalog::{Model, PartSpec, Pin, PowerSource, interpolate};
use crate::computer::ComputerSpec;

/// The netlist's power pins by index. It is solved in every physics step, so names are looked up
/// only once, here.
pub(super) struct PowerNet {
    ids: BTreeMap<PinId, usize>,
    pins: Vec<PowerPin>,
    /// Per part: what its supply pins need to run.
    needs: Vec<Vec<Need>>,
    /// Battery parts and their output pins.
    batteries: Vec<(usize, usize)>,
    /// Computer parts, their supply pins and idle currents.
    computers: Vec<(usize, usize, f32)>,
}

struct PowerPin {
    part: usize,
    /// Drawn by the part itself while it is powered.
    own_a: f32,
    kind: Kind,
}

enum Kind {
    Input {
        feed: Option<usize>,
        /// Regulator outputs of this part that convert from this pin.
        regulators: Vec<usize>,
        /// Motors driven from this pin.
        motors: Vec<usize>,
        computer: bool,
        /// Drawn by a lamp at full brightness.
        lamp_a: f32,
    },
    Battery {
        consumers: Vec<usize>,
    },
    Mains {
        output_v: f32,
    },
    Regulated {
        from: usize,
        output_v: f32,
        dropout_v: f32,
        quiescent_a: f32,
        efficiency: Option<f32>,
        input_range_v: Vec<(f32, f32)>,
        consumers: Vec<usize>,
    },
}

struct Need {
    pin: usize,
    min_v: f32,
    max_v: f32,
}

impl PowerNet {
    pub fn new(netlist: &Netlist) -> Self {
        let mut ids = BTreeMap::new();
        for (part, (_, spec)) in netlist.parts.iter().enumerate() {
            for (name, pin) in &spec.pins {
                if matches!(pin, Pin::PowerIn | Pin::PowerOut(_)) {
                    let next = ids.len();
                    ids.insert((part, name.clone()), next);
                }
            }
        }
        let id = |part: usize, pin: &str| ids.get(&(part, pin.to_string())).copied();
        // In the order of the netlist: adding currents in another order changes the last bit.
        let consumers = |out: &PinId| -> Vec<usize> {
            let fed = netlist.feeds.iter().filter(|(_, src)| *src == out);
            fed.filter_map(|(input, _)| ids.get(input).copied())
                .collect()
        };

        let mut pins = Vec::new();
        let mut needs = Vec::new();
        let mut batteries = Vec::new();
        let mut computers = Vec::new();
        for (part, (_, spec)) in netlist.parts.iter().enumerate() {
            for (name, pin) in &spec.pins {
                let pin_id = (part, name.clone());
                let kind = match pin {
                    Pin::PowerIn => Kind::Input {
                        feed: netlist
                            .feeds
                            .get(&pin_id)
                            .and_then(|src| ids.get(src).copied()),
                        regulators: regulators_from(spec, name)
                            .filter_map(|out| id(part, out))
                            .collect(),
                        motors: motors_on(netlist, part, name),
                        computer: matches!(&spec.model, Model::Computer { supply, .. } if supply == name),
                        lamp_a: full_lamp_current(&spec.model, name).unwrap_or(0.0),
                    },
                    Pin::PowerOut(PowerSource::Battery) => {
                        batteries.push((part, pins.len()));
                        Kind::Battery {
                            consumers: consumers(&pin_id),
                        }
                    }
                    Pin::PowerOut(PowerSource::Mains { output_v, .. }) => Kind::Mains {
                        output_v: *output_v,
                    },
                    Pin::PowerOut(PowerSource::Regulated {
                        from,
                        output_v,
                        dropout_v,
                        quiescent_a,
                        efficiency,
                        ..
                    }) => Kind::Regulated {
                        from: id(part, from).expect("regulators convert from a power pin"),
                        output_v: *output_v,
                        dropout_v: *dropout_v,
                        quiescent_a: *quiescent_a,
                        efficiency: *efficiency,
                        input_range_v: requirements(spec, from)
                            .map(|r| (r.min_v, r.max_v))
                            .collect(),
                        consumers: consumers(&pin_id),
                    },
                    _ => continue,
                };
                pins.push(PowerPin {
                    part,
                    own_a: own_current(spec, name),
                    kind,
                });
            }
            needs.push(
                spec.power
                    .iter()
                    .filter_map(|r| {
                        Some(Need {
                            pin: id(part, &r.pin)?,
                            min_v: r.min_v,
                            max_v: r.max_v,
                        })
                    })
                    .collect(),
            );
            if let Model::Computer { supply, .. } = &spec.model
                && let Some(pin) = id(part, supply)
            {
                computers.push((part, pin, own_current(spec, supply)));
            }
        }
        Self {
            ids,
            pins,
            needs,
            batteries,
            computers,
        }
    }

    pub fn id(&self, pin: &PinId) -> Option<usize> {
        self.ids.get(pin).copied()
    }

    pub fn voltage(&self, state: &CircuitState, pin: usize) -> f32 {
        let pin = &self.pins[pin];
        if state.broken.get(pin.part) == Some(&true) {
            return 0.0;
        }
        match &pin.kind {
            Kind::Input { feed, .. } => feed.map_or(0.0, |src| self.voltage(state, src)),
            Kind::Battery { .. } => state
                .battery_voltage_v
                .get(&pin.part)
                .copied()
                .unwrap_or(0.0),
            Kind::Mains { output_v } => *output_v,
            Kind::Regulated {
                from,
                output_v,
                dropout_v,
                input_range_v,
                ..
            } => {
                let vin = self.voltage(state, *from);
                let in_range = input_range_v
                    .iter()
                    .all(|&(min, max)| vin >= min && vin <= max);
                if !in_range || vin <= *dropout_v {
                    0.0
                } else {
                    (vin - dropout_v).min(*output_v)
                }
            }
        }
    }

    /// Current drawn through a pin: by everything an output feeds, or into an input.
    fn load(&self, state: &CircuitState, pin: usize) -> f32 {
        let PowerPin { part, own_a, kind } = &self.pins[pin];
        let own_a = if state.powered[*part] { *own_a } else { 0.0 };
        match kind {
            Kind::Battery { consumers } | Kind::Regulated { consumers, .. } => {
                let mut total = 0.0;
                for &consumer in consumers {
                    total += self.load(state, consumer);
                }
                // The part's own use of its rail (e.g. a microcontroller core on 3V3).
                total + own_a
            }
            // Nothing is worked out from what the grid delivers.
            Kind::Mains { .. } => 0.0,
            Kind::Input {
                regulators,
                motors,
                computer,
                lamp_a,
                ..
            } => {
                let mut total = own_a;
                let vin = self.voltage(state, pin);
                for &out in regulators {
                    let Kind::Regulated {
                        quiescent_a,
                        efficiency,
                        ..
                    } = self.pins[out].kind
                    else {
                        continue;
                    };
                    if vin > 0.0 {
                        let out_current = self.load(state, out);
                        let vout = self.voltage(state, out);
                        total += quiescent_a
                            + match efficiency {
                                Some(eff) => vout * out_current / (eff * vin),
                                None => out_current,
                            };
                    }
                }
                if *computer && let Some(computer) = state.computers.get(part) {
                    total += computer.load_current_a;
                }
                if *lamp_a > 0.0 {
                    total += lamp_a * state.lamps.get(part).copied().unwrap_or(0.0);
                }
                for motor in motors {
                    if let Some(motor) = state.motors.get(motor) {
                        total += motor.supply_current_a;
                    }
                }
                total
            }
        }
    }

    /// Watts that each part turns into heat, without those of motors and computers.
    fn losses(&self, netlist: &Netlist, state: &CircuitState) -> Vec<f32> {
        let mut losses = vec![0.0; netlist.parts.len()];
        for (i, pin) in self.pins.iter().enumerate() {
            let volts = self.voltage(state, i);
            losses[pin.part] += match &pin.kind {
                Kind::Input {
                    regulators, lamp_a, ..
                } => {
                    let lit = state.lamps.get(&pin.part).copied().unwrap_or(0.0);
                    let own_a = if state.powered[pin.part] {
                        pin.own_a
                    } else {
                        0.0
                    };
                    let own_w = volts * (own_a + lamp_a * lit);
                    let converting = regulators.iter().map(|&out| {
                        let Kind::Regulated {
                            quiescent_a,
                            efficiency,
                            ..
                        } = self.pins[out].kind
                        else {
                            return 0.0;
                        };
                        let out_a = self.load(state, out);
                        let out_w = out_a * self.voltage(state, out);
                        let lost_w = match efficiency {
                            Some(share) => out_w / share - out_w,
                            None => out_a * volts - out_w,
                        };
                        volts * quiescent_a + lost_w.max(0.0)
                    });
                    own_w + converting.sum::<f32>()
                }
                Kind::Battery { .. } => {
                    let Model::Battery {
                        series,
                        parallel,
                        cell_internal_resistance_ohm,
                        ..
                    } = netlist.parts[pin.part].1.model
                    else {
                        continue;
                    };
                    let amps = state.battery_current_a.get(&pin.part).unwrap_or(&0.0);
                    amps * amps * cell_internal_resistance_ohm * series as f32 / parallel as f32
                }
                // A chip that runs on its own regulator.
                Kind::Regulated { .. } if state.powered[pin.part] => volts * pin.own_a,
                _ => 0.0,
            };
        }
        for (&motor, &(driver, _)) in &netlist.motor_channel {
            let amps = state.motors.get(&motor).map_or(0.0, |m| m.current_a);
            losses[driver] += amps * amps * switch_resistance(&netlist.parts[driver].1);
        }
        losses
    }

    fn solve(&self, netlist: &Netlist, state: &mut CircuitState, dt: f32) {
        for &(part, _) in &self.batteries {
            let Model::Battery {
                series,
                parallel,
                cell_internal_resistance_ohm,
                cell_cutoff_v,
                cell_ocv_curve,
                ..
            } = &netlist.parts[part].1.model
            else {
                continue;
            };
            let soc = state.battery_soc.get(&part).copied().unwrap_or(0.0) as f32;
            let cell_ocv = interpolate(cell_ocv_curve, soc);
            let current = state.battery_current_a.get(&part).copied().unwrap_or(0.0);
            let resistance = cell_internal_resistance_ohm * *series as f32 / *parallel as f32;
            let terminal = *series as f32 * cell_ocv - current * resistance;
            // Pack protection disconnects an empty pack.
            let voltage = if cell_ocv <= *cell_cutoff_v || soc <= 0.0 {
                0.0
            } else {
                terminal.max(0.0)
            };
            state.battery_voltage_v.insert(part, voltage);
        }
        for (part, needs) in self.needs.iter().enumerate() {
            let supplied = needs.iter().all(|need| {
                let v = self.voltage(state, need.pin);
                v >= need.min_v && v <= need.max_v
            });
            let shut_down = state.computers.get(&part).is_some_and(|c| c.shut_down);
            let broken = state.broken.get(part) == Some(&true);
            state.powered[part] = supplied && !shut_down && !broken;
        }
        for &(part, out) in &self.batteries {
            let Model::Battery {
                parallel,
                cell_capacity_ah,
                ..
            } = &netlist.parts[part].1.model
            else {
                continue;
            };
            let current = self.load(state, out);
            state.battery_current_a.insert(part, current);
            let capacity_as = cell_capacity_ah * *parallel as f32 * 3600.0;
            if let Some(soc) = state.battery_soc.get_mut(&part) {
                *soc = (*soc - f64::from(current * dt / capacity_as)).max(0.0);
            }
        }
    }
}

fn requirements<'a>(
    spec: &'a PartSpec,
    pin: &'a str,
) -> impl Iterator<Item = &'a crate::catalog::PowerRequirement> {
    spec.power.iter().filter(move |r| r.pin == pin)
}

/// Of a driver's transistors, such that it gets as hot as it may with the current that it is rated for. Datasheets
/// of joint drives only have the peak, of which a third is taken here.
fn switch_resistance(spec: &PartSpec) -> f32 {
    let (amps, phases, channels) = match &spec.model {
        Model::MotorDriver {
            continuous_current_a,
            channels,
            ..
        } => (*continuous_current_a, 1.0, channels.len().max(1) as f32),
        Model::JointDrive { peak_current_a, .. } => (peak_current_a / 3.0, 1.5, 1.0),
        _ => return 0.0,
    };
    let (x, y, z) = spec.size_m;
    let surface = 2.0 * (x * y + y * z + z * x);
    let hotter = spec.limits.max_c.unwrap_or(85.0) - AmbientTemperature::default().0;
    let watts = hotter * crate::health::to_air(surface, x.max(y).max(z), 0.0);
    watts / (phases * channels * amps * amps)
}

fn own_current(spec: &PartSpec, pin: &str) -> f32 {
    requirements(spec, pin).map(|r| r.current_a).sum()
}

fn regulators_from<'a>(spec: &'a PartSpec, pin: &'a str) -> impl Iterator<Item = &'a str> {
    spec.pins.iter().filter_map(move |(name, def)| match def {
        Pin::PowerOut(PowerSource::Regulated { from, .. }) if from == pin => Some(name.as_str()),
        _ => None,
    })
}

fn motors_on(netlist: &Netlist, driver: usize, pin: &str) -> Vec<usize> {
    if matches!(&netlist.parts[driver].1.model, Model::Servo { supply, .. } if supply == pin) {
        return vec![driver];
    }
    let (Model::MotorDriver { motor_supply, .. } | Model::JointDrive { motor_supply, .. }) =
        &netlist.parts[driver].1.model
    else {
        return Vec::new();
    };
    if motor_supply != pin {
        return Vec::new();
    }
    netlist
        .motor_channel
        .iter()
        .filter(|(_, channel)| channel.0 == driver)
        .map(|(&motor, _)| motor)
        .collect()
}

impl Circuit {
    /// Voltage at a power pin right now (0 when unpowered).
    pub fn voltage(&self, pin: &PinId) -> f32 {
        self.power
            .id(pin)
            .map_or(0.0, |pin| self.power.voltage(&self.state, pin))
    }

    /// Lets heat flow for `dt`.
    pub(crate) fn settle_heat(&mut self, ambient: AmbientTemperature, dt: f32) {
        let losses = self.power.losses(&self.netlist, &self.state);
        let computers = &self.state.computers;
        let given = |part: usize| computers.get(&part).map(|c| c.temperature_c);
        self.health
            .settle(&losses, given, ambient.0, self.airflow_mps, dt);
    }

    pub(super) fn solve_power(&mut self, dt: f32) {
        self.power.solve(&self.netlist, &mut self.state, dt);
    }

    /// Sets the computers to the temperature they reach when the workload has been running at
    /// `rate_hz` for an hour, instead of starting cold.
    pub fn warm_up(&mut self, rate_hz: f32, ambient: AmbientTemperature) {
        for &(part, _, idle_a) in &self.power.computers {
            let part_spec = &self.netlist.parts[part].1;
            if let Model::Computer { supply, .. } = &part_spec.model
                && let Some(spec) = ComputerSpec::from_part(part_spec)
                && let Some((_, volts)) = self.netlist.voltage_range(&(part, supply.clone()))
                && let Some(computer) = self.state.computers.get_mut(&part)
            {
                let vision = self.vision;
                let looking = vision.map_or(0.0, |v| spec.inference_s(v.workload) * v.rate_hz);
                let work_s = spec.inference_s(self.workload) * rate_hz + looking;
                computer.warm_up(&spec, work_s, ambient.0, self.airflow_mps, volts, idle_a);
            }
        }
    }

    pub(super) fn run_computers(&mut self, ambient_c: f32, dt: f32) {
        for &(part, supply, idle_a) in &self.power.computers {
            let volts = self.power.voltage(&self.state, supply);
            let powered = self.state.powered[part];
            let (Some(spec), Some(computer)) = (
                ComputerSpec::from_part(&self.netlist.parts[part].1),
                self.state.computers.get_mut(&part),
            ) else {
                continue;
            };
            if volts == 0.0 {
                computer.shut_down = false;
            }
            let mut power_w = 0.0;
            if powered {
                computer.compute(&spec, self.workload, self.vision, self.state.time_s, dt);
                power_w = volts * (idle_a + computer.load_current_a);
            } else {
                computer.stop();
            }
            computer.heat(&spec, power_w, ambient_c, self.airflow_mps, dt);
        }
    }
}
