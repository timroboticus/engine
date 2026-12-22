//! Wiring parts together, and checking the result the way an electronics engineer would.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use serde::Deserialize;

use crate::catalog::{
    Dir, HeatSpec, Level, Model, PartCatalog, PartSpec, Pin, PowerSource, interpolate,
};

/// Parts by instance name, and wires between `"instance.pin"` endpoints.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Assembly {
    pub parts: Vec<PartInstance>,
    pub wires: Vec<(String, String)>,
    /// Highest PWM duty that the firmware gives motors, if it has a limit. Only used for warnings.
    #[serde(default)]
    pub max_duty: Option<f32>,
    /// Number of each joint drive or servo on its bus, by part name.
    #[serde(default)]
    pub can_ids: BTreeMap<String, u8>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PartInstance {
    pub name: String,
    pub part: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IssueSeverity {
    Warning,
    Error,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Issue {
    pub severity: IssueSeverity,
    pub message: String,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub issues: Vec<Issue>,
}

impl Report {
    pub fn has_errors(&self) -> bool {
        self.issues
            .iter()
            .any(|i| i.severity == IssueSeverity::Error)
    }

    fn error(&mut self, message: String) {
        self.issues.push(Issue {
            severity: IssueSeverity::Error,
            message,
        });
    }

    fn warn(&mut self, message: String) {
        self.issues.push(Issue {
            severity: IssueSeverity::Warning,
            message,
        });
    }
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for issue in &self.issues {
            let tag = match issue.severity {
                IssueSeverity::Error => "error",
                IssueSeverity::Warning => "warning",
            };
            writeln!(f, "{tag}: {}", issue.message)?;
        }
        Ok(())
    }
}

/// A pin of a part instance: (part index, pin name).
pub type PinId = (usize, String);

/// Where a driver input gets its level from.
#[derive(Clone, Debug, PartialEq)]
pub enum InputSource {
    /// An output pin of the controller.
    Controller(String),
    /// Tied to a power rail: always high.
    High,
}

/// What a joint drive is connected to, by part index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriveLink {
    pub motor: usize,
    pub encoder: usize,
    pub computer: usize,
    /// The USB adapter of its bus.
    pub adapter: usize,
}

/// A validated assembly, resolved for simulation.
#[derive(Clone, Debug)]
pub struct Netlist {
    pub parts: Arc<Vec<(String, PartSpec)>>,
    /// How the material of each part takes heat.
    pub heat: Arc<Vec<HeatSpec>>,
    pub index: BTreeMap<String, usize>,
    /// Each powered input pin and the output pin feeding it.
    pub feeds: BTreeMap<PinId, PinId>,
    pub controller: Option<usize>,
    /// Devices whose interface pins all reach the controller.
    pub readable: BTreeSet<usize>,
    /// Driver input pins and what drives them.
    pub driver_inputs: BTreeMap<PinId, InputSource>,
    /// Motor part -> (driver part, channel index).
    pub motor_channel: BTreeMap<usize, (usize, usize)>,
    /// Camera part -> computer part.
    pub camera_host: BTreeMap<usize, usize>,
    /// USB device -> computer part, also through hubs.
    pub usb_host: BTreeMap<usize, usize>,
    /// Sensor whose interface pins are wired to a computer -> that computer.
    pub wired_host: BTreeMap<usize, usize>,
    pub drives: BTreeMap<usize, DriveLink>,
}

impl Netlist {
    pub fn part(&self, name: &str) -> Option<(usize, &PartSpec)> {
        self.index.get(name).map(|&i| (i, &self.parts[i].1))
    }

    /// The computer that reads a sensor, over USB or its own pins.
    pub fn host(&self, sensor: usize) -> Option<usize> {
        let over_usb = self.usb_host.get(&sensor);
        over_usb.or(self.wired_host.get(&sensor)).copied()
    }

    pub fn name(&self, part: usize) -> &str {
        &self.parts[part].0
    }

    /// Validates the assembly. Returns the netlist when there are no errors; the report always.
    pub fn build(assembly: &Assembly, catalog: &PartCatalog) -> (Option<Netlist>, Report) {
        let mut report = Report::default();
        let mut parts = Vec::new();
        let mut heat = Vec::new();
        let mut index = BTreeMap::new();
        for instance in &assembly.parts {
            match catalog.parts.get(&instance.part) {
                Some(spec) => {
                    if index.insert(instance.name.clone(), parts.len()).is_some() {
                        report.error(format!("duplicate part name `{}`", instance.name));
                    }
                    parts.push((instance.name.clone(), spec.clone()));
                    let material = catalog.materials.get(&spec.material);
                    heat.push(material.and_then(|m| m.heat).unwrap_or_default());
                }
                None => report.error(format!(
                    "`{}` uses unknown part `{}`",
                    instance.name, instance.part
                )),
            }
        }
        let mut net = Netlist {
            heat: Arc::new(heat),
            parts: Arc::new(parts),
            index,
            feeds: BTreeMap::new(),
            controller: None,
            readable: BTreeSet::new(),
            driver_inputs: BTreeMap::new(),
            motor_channel: BTreeMap::new(),
            camera_host: BTreeMap::new(),
            usb_host: BTreeMap::new(),
            wired_host: BTreeMap::new(),
            drives: BTreeMap::new(),
        };
        let mut checker = Checker::new();
        for (a, b) in &assembly.wires {
            let (Some(a), Some(b)) = (net.resolve(a, &mut report), net.resolve(b, &mut report))
            else {
                continue;
            };
            checker.connect(&net, a, b, &mut report);
        }
        net.feeds = checker.feeds.clone();
        if report.has_errors() {
            return (None, report);
        }
        let max_duty = assembly.max_duty.unwrap_or(1.0);
        checker.finish(&mut net, max_duty, &assembly.can_ids, &mut report);
        if report.has_errors() {
            (None, report)
        } else {
            (Some(net), report)
        }
    }

    fn resolve(&self, endpoint: &str, report: &mut Report) -> Option<PinId> {
        let Some((part, pin)) = endpoint.split_once('.') else {
            report.error(format!("`{endpoint}` should look like `part.pin`"));
            return None;
        };
        let Some((i, spec)) = self.part(part) else {
            report.error(format!("wire to unknown part `{part}`"));
            return None;
        };
        if !spec.pins.contains_key(pin) {
            report.error(format!(
                "`{}` ({}) has no pin `{pin}`; it has {}",
                part,
                spec.id,
                spec.pins.keys().cloned().collect::<Vec<_>>().join(", ")
            ));
            return None;
        }
        Some((i, pin.to_string()))
    }

    pub fn pin(&self, id: &PinId) -> &Pin {
        &self.parts[id.0].1.pins[&id.1]
    }

    fn label(&self, id: &PinId) -> String {
        format!("{}.{}", self.parts[id.0].0, id.1)
    }

    /// Voltage range (empty battery .. full battery) at a pin, if it is powered.
    pub fn voltage_range(&self, id: &PinId) -> Option<(f32, f32)> {
        self.voltage_range_depth(id, 0)
    }

    fn voltage_range_depth(&self, id: &PinId, depth: usize) -> Option<(f32, f32)> {
        if depth > 32 {
            return None;
        }
        match self.pin(id) {
            Pin::PowerIn => self
                .feeds
                .get(id)
                .and_then(|src| self.voltage_range_depth(src, depth + 1)),
            Pin::PowerOut(PowerSource::Battery) => match &self.parts[id.0].1.model {
                Model::Battery {
                    series,
                    cell_ocv_curve,
                    cell_cutoff_v,
                    ..
                } => {
                    let s = *series as f32;
                    let low = interpolate(cell_ocv_curve, 0.1).max(*cell_cutoff_v);
                    Some((s * low, s * interpolate(cell_ocv_curve, 1.0)))
                }
                _ => None,
            },
            Pin::PowerOut(PowerSource::Mains { output_v, .. }) => Some((*output_v, *output_v)),
            Pin::PowerOut(PowerSource::Regulated {
                from,
                output_v,
                dropout_v,
                ..
            }) => {
                let (lo, hi) = self.voltage_range_depth(&(id.0, from.clone()), depth + 1)?;
                Some((
                    (lo - dropout_v).min(*output_v),
                    (hi - dropout_v).min(*output_v),
                ))
            }
            Pin::Signal { .. }
            | Pin::I2c { .. }
            | Pin::Can
            | Pin::ServoBus
            | Pin::Usb
            | Pin::Motor
            | Pin::Camera => None,
        }
    }

    /// Logic-high voltage of a signal pin (rail pins follow their rail's nominal voltage).
    fn level(&self, id: &PinId, level: &Level) -> Option<(f32, f32, f32)> {
        match level {
            Level::Fixed {
                high_v,
                max_in_v,
                min_high_v,
            } => Some((*high_v, *max_in_v, *min_high_v)),
            Level::Rail(rail) => {
                let (_, hi) = self.voltage_range(&(id.0, rail.clone()))?;
                Some((hi, hi + 0.5, 0.7 * hi))
            }
        }
    }
}

struct Checker {
    feeds: BTreeMap<PinId, PinId>,
    /// Union-find over signal pins.
    parent: BTreeMap<PinId, PinId>,
    ties: Vec<(PinId, PinId)>,
    motor_links: Vec<(PinId, PinId)>,
    camera_links: Vec<(PinId, PinId)>,
    usb_links: Vec<(PinId, PinId)>,
}

impl Checker {
    fn new() -> Self {
        Self {
            feeds: BTreeMap::new(),
            parent: BTreeMap::new(),
            ties: Vec::new(),
            motor_links: Vec::new(),
            camera_links: Vec::new(),
            usb_links: Vec::new(),
        }
    }

    fn find(&mut self, id: &PinId) -> PinId {
        let parent = self.parent.get(id).cloned().unwrap_or_else(|| id.clone());
        if &parent == id {
            return parent;
        }
        let root = self.find(&parent);
        self.parent.insert(id.clone(), root.clone());
        root
    }

    fn union(&mut self, a: &PinId, b: &PinId) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.parent.insert(ra, rb);
        }
    }

    fn connect(&mut self, net: &Netlist, a: PinId, b: PinId, report: &mut Report) {
        let (pa, pb) = (net.pin(&a).clone(), net.pin(&b).clone());
        let (a, b, pa, pb) = match (&pa, &pb) {
            (Pin::PowerIn, Pin::PowerOut(_)) | (Pin::Signal { .. }, Pin::PowerOut(_)) => {
                (b, a, pb, pa)
            }
            _ => (a, b, pa, pb),
        };
        match (&pa, &pb) {
            (Pin::PowerOut(_), Pin::PowerIn) => {
                if let Some(prev) = self.feeds.insert(b.clone(), a.clone()) {
                    report.error(format!(
                        "{} is fed by both {} and {}",
                        net.label(&b),
                        net.label(&prev),
                        net.label(&a)
                    ));
                }
            }
            (Pin::PowerOut(_), Pin::Signal { dir: Dir::In, .. }) => self.ties.push((a, b)),
            (Pin::Signal { .. }, Pin::Signal { .. })
            | (Pin::I2c { .. }, Pin::I2c { .. })
            | (Pin::Can, Pin::Can)
            | (Pin::ServoBus, Pin::ServoBus) => {
                self.parent.entry(a.clone()).or_insert(a.clone());
                self.parent.entry(b.clone()).or_insert(b.clone());
                self.union(&a, &b);
            }
            (Pin::Motor, Pin::Motor) => self.motor_links.push((a, b)),
            (Pin::Usb, Pin::Usb) => self.usb_links.push((a, b)),
            (Pin::Camera, Pin::Camera) => self.camera_links.push((a, b)),
            _ => {
                let hint = match (&pa, &pb) {
                    (Pin::Motor, _) | (_, Pin::Motor) => {
                        "; a motor needs a motor driver between it and the microcontroller"
                    }
                    _ => "",
                };
                report.error(format!(
                    "can't wire {} ({}) to {} ({}){hint}",
                    net.label(&a),
                    kind(&pa),
                    net.label(&b),
                    kind(&pb)
                ));
            }
        }
    }

    fn finish(
        &mut self,
        net: &mut Netlist,
        max_duty: f32,
        can_ids: &BTreeMap<String, u8>,
        report: &mut Report,
    ) {
        check_power(net, report);
        check_current(net, report);

        let controllers: Vec<usize> = (0..net.parts.len())
            .filter(|&i| matches!(net.parts[i].1.model, Model::Microcontroller { .. }))
            .collect();
        if controllers.len() > 1 {
            report.error("more than one microcontroller; only one is supported for now".into());
        }
        net.controller = controllers.first().copied();

        let pins: Vec<PinId> = self.parent.keys().cloned().collect();
        let mut nets: BTreeMap<PinId, Vec<PinId>> = BTreeMap::new();
        for pin in pins {
            let root = self.find(&pin);
            nets.entry(root).or_default().push(pin);
        }
        for members in nets.values() {
            check_signal_net(net, members, report);
        }
        let tied: BTreeMap<PinId, PinId> = self
            .ties
            .iter()
            .map(|(src, dst)| (dst.clone(), src.clone()))
            .collect();
        for (dst, src) in &tied {
            check_tie(net, src, dst, report);
        }

        // Signals cross level shifters between their paired pins.
        let mut shifter_links: Vec<(PinId, PinId)> = Vec::new();
        for (i, (_, spec)) in net.parts.iter().enumerate() {
            if let Model::LevelShifter { pairs } = &spec.model {
                for (lv, hv) in pairs {
                    shifter_links.push(((i, lv.clone()), (i, hv.clone())));
                }
            }
        }
        check_usb(net, &self.usb_links, report);
        check_motors(net, &self.motor_links, max_duty, report);
        check_drives(net, nets.values(), can_ids, report);

        let reach = |checker: &mut Checker, from: &PinId, to: usize| -> Option<PinId> {
            let mut seen = BTreeSet::new();
            let mut queue = VecDeque::from([from.clone()]);
            while let Some(pin) = queue.pop_front() {
                let root = checker.find(&pin);
                if !seen.insert(root.clone()) {
                    continue;
                }
                let members = nets
                    .get(&root)
                    .cloned()
                    .unwrap_or_else(|| vec![pin.clone()]);
                for member in &members {
                    if member.0 == to {
                        return Some(member.clone());
                    }
                    for (a, b) in &shifter_links {
                        if member == a {
                            queue.push_back(b.clone());
                        } else if member == b {
                            queue.push_back(a.clone());
                        }
                    }
                }
            }
            None
        };

        let computers: Vec<usize> = (0..net.parts.len())
            .filter(|&i| matches!(net.parts[i].1.model, Model::Computer { .. }))
            .collect();
        let mut pwm_pins = BTreeSet::new();
        for i in 0..net.parts.len() {
            let spec = net.parts[i].1.clone();
            if net.drives.values().any(|d| d.encoder == i) {
                continue;
            }
            match &spec.model {
                // Its devices are on USB, and nobody has to talk to it.
                Model::Computer { .. } if net.controller.is_none() => {}
                Model::Imu { interface, .. } | Model::Switch { interface, .. }
                    if let Some(&computer) = computers.iter().find(|&&computer| {
                        let mut pins = interface.iter();
                        pins.all(|pin| reach(self, &(i, pin.clone()), computer).is_some())
                    }) =>
                {
                    net.wired_host.insert(i, computer);
                }
                Model::RangeSensor { interface, .. }
                | Model::Computer { interface, .. }
                | Model::Imu { interface, .. }
                | Model::Switch { interface, .. }
                | Model::Encoder { interface, .. } => {
                    let mut ok = true;
                    for pin in interface {
                        if spec.pins.get(pin) == Some(&Pin::Usb) {
                            if !net.usb_host.contains_key(&i) {
                                ok = false;
                                let plug = net.label(&(i, pin.clone()));
                                report.error(format!("{plug} is not connected to a computer"));
                            }
                            continue;
                        }
                        let wired = net
                            .controller
                            .and_then(|c| reach(self, &(i, pin.clone()), c));
                        if wired.is_none() {
                            ok = false;
                            report.error(format!(
                                "{} is not connected to a microcontroller, so {} can't be read",
                                net.label(&(i, pin.clone())),
                                net.name(i)
                            ));
                        }
                    }
                    if ok {
                        net.readable.insert(i);
                    }
                }
                _ => {}
            }
            for (pin, needs_pwm) in control_inputs(&spec.model) {
                let id = (i, pin);
                if tied.contains_key(&id) {
                    net.driver_inputs.insert(id, InputSource::High);
                    continue;
                }
                match net.controller.and_then(|c| reach(self, &id, c)) {
                    Some(mcu_pin) => {
                        if matches!(net.pin(&mcu_pin), Pin::Signal { dir: Dir::In, .. }) {
                            report.error(format!(
                                "{} is driven by {}, which is input-only; use an output pin",
                                net.label(&id),
                                net.label(&mcu_pin)
                            ));
                        }
                        if needs_pwm {
                            let capable =
                                matches!(net.pin(&mcu_pin), Pin::Signal { pwm: true, .. });
                            if !capable {
                                report.error(format!(
                                    "{} needs a PWM-capable pin, but {} isn't one",
                                    net.label(&id),
                                    net.label(&mcu_pin)
                                ));
                            }
                            pwm_pins.insert(mcu_pin.1.clone());
                        }
                        net.driver_inputs
                            .insert(id, InputSource::Controller(mcu_pin.1));
                    }
                    None => report.error(format!(
                        "{} is not driven by the microcontroller or tied high",
                        net.label(&id)
                    )),
                }
            }
        }
        if let Some(c) = net.controller
            && let Model::Microcontroller { pwm_channels, .. } = net.parts[c].1.model
            && pwm_pins.len() as u32 > pwm_channels
        {
            report.error(format!(
                "{} PWM outputs used, but {} has only {pwm_channels} PWM channels",
                pwm_pins.len(),
                net.name(c)
            ));
        }

        check_cameras(net, &self.camera_links, report);
    }
}

/// Inputs that must be driven, and whether by PWM.
fn control_inputs(model: &Model) -> Vec<(String, bool)> {
    match model {
        Model::MotorDriver {
            channels, standby, ..
        } => channels
            .iter()
            .flat_map(|c| [(&c.in1, false), (&c.in2, false), (&c.pwm, true)])
            .chain(standby.iter().map(|s| (s, false)))
            .map(|(pin, pwm)| (pin.clone(), pwm))
            .collect(),
        Model::Lamp {
            control: Some(pin), ..
        } => vec![(pin.clone(), true)],
        _ => Vec::new(),
    }
}

fn kind(pin: &Pin) -> &'static str {
    match pin {
        Pin::PowerIn => "power input",
        Pin::PowerOut(_) => "power output",
        Pin::Signal { .. } => "signal",
        Pin::I2c { .. } => "I2C",
        Pin::Can => "CAN",
        Pin::ServoBus => "servo bus",
        Pin::Usb => "USB",
        Pin::Motor => "motor",
        Pin::Camera => "camera",
    }
}

fn check_power(net: &Netlist, report: &mut Report) {
    for (i, (name, spec)) in net.parts.iter().enumerate() {
        for req in &spec.power {
            let id = (i, req.pin.clone());
            match net.voltage_range(&id) {
                None => report.error(format!("{name}.{} is not powered", req.pin)),
                Some((lo, hi)) => {
                    if hi > req.max_v {
                        report.error(format!(
                            "{name}.{} gets up to {hi:.2} V, above its {:.2} V maximum",
                            req.pin, req.max_v
                        ));
                    } else if hi < req.min_v {
                        report.error(format!(
                            "{name}.{} gets {hi:.2} V, below its {:.2} V minimum",
                            req.pin, req.min_v
                        ));
                    } else if lo < req.min_v {
                        report.warn(format!(
                            "{name}.{} drops to {lo:.2} V on a low battery, below its {:.2} V minimum",
                            req.pin, req.min_v
                        ));
                    }
                }
            }
        }
    }
}

/// Worst-case current drawn from each power output, against its rating.
fn check_current(net: &Netlist, report: &mut Report) {
    for supply in net.supplies() {
        if supply.peak_a > supply.limit_a {
            let what = if supply.battery {
                "max discharge"
            } else {
                "rated"
            };
            report.warn(format!(
                "{} may need {:.2} A at peak (motors stalled, computer busy), above its {:.2} A {what} current",
                supply.output, supply.peak_a, supply.limit_a
            ));
        }
    }
}

/// A power output, and what may be drawn from it.
#[derive(Clone, Debug, PartialEq)]
pub struct Supply {
    /// As `part.pin`.
    pub output: String,
    /// What the parts it feeds draw while running, as their data sheets say.
    pub typical_a: f32,
    /// With motors stalled, computers busy and lamps on.
    pub peak_a: f32,
    /// Its rating, or a battery's max discharge.
    pub limit_a: f32,
    pub battery: bool,
}

impl Netlist {
    /// Every regulated, mains and battery output, in the order of the parts.
    pub fn supplies(&self) -> Vec<Supply> {
        let mut supplies = Vec::new();
        for (i, (name, spec)) in self.parts.iter().enumerate() {
            for (pin, def) in &spec.pins {
                let id = (i, pin.clone());
                let (limit_a, battery) = match def {
                    Pin::PowerOut(
                        PowerSource::Regulated { max_current_a, .. }
                        | PowerSource::Mains { max_current_a, .. },
                    ) => (*max_current_a, false),
                    Pin::PowerOut(PowerSource::Battery) => match &spec.model {
                        Model::Battery {
                            max_discharge_a,
                            parallel,
                            ..
                        } => (*max_discharge_a * *parallel as f32, true),
                        _ => continue,
                    },
                    _ => continue,
                };
                supplies.push(Supply {
                    output: format!("{name}.{pin}"),
                    typical_a: drawn(self, &id, false, 0),
                    peak_a: drawn(self, &id, true, 0),
                    limit_a,
                    battery,
                });
            }
        }
        supplies
    }
}

fn drawn(net: &Netlist, out: &PinId, peak: bool, depth: usize) -> f32 {
    if depth > 32 {
        return 0.0;
    }
    let mut total = 0.0;
    for (input, src) in &net.feeds {
        if src != out {
            continue;
        }
        total += drawn_by(net, input, peak, depth + 1);
    }
    if let Pin::PowerOut(PowerSource::Regulated { quiescent_a, .. }) = net.pin(out) {
        total += quiescent_a;
    }
    total
}

fn drawn_by(net: &Netlist, input: &PinId, peak: bool, depth: usize) -> f32 {
    let (part, spec) = (input.0, &net.parts[input.0].1);
    let mut total: f32 = spec
        .power
        .iter()
        .filter(|r| r.pin == input.1)
        .map(|r| r.current_a)
        .sum();
    for (pin, def) in &spec.pins {
        if let Pin::PowerOut(PowerSource::Regulated {
            from,
            output_v,
            efficiency,
            ..
        }) = def
            && from == &input.1
        {
            let out_current = drawn(net, &(part, pin.clone()), peak, depth + 1);
            total += match (efficiency, net.voltage_range(input)) {
                (Some(eff), Some((lo, _))) if lo > 0.0 => output_v * out_current / (eff * lo),
                _ => out_current,
            };
        }
    }
    if !peak {
        return total;
    }
    if let Model::Computer {
        supply,
        full_load_extra_a,
        ..
    } = &spec.model
        && supply == &input.1
    {
        total += full_load_extra_a;
    }
    if let Model::Lamp {
        supply,
        full_current_a,
        ..
    } = &spec.model
        && supply == &input.1
    {
        total += full_current_a;
    }
    if let Model::Servo {
        supply,
        stall_current_a,
        ..
    } = &spec.model
        && supply == &input.1
    {
        total += stall_current_a;
    }
    if let Model::MotorDriver {
        motor_supply,
        channels,
        ..
    } = &spec.model
        && motor_supply == &input.1
        && let Some((_, hi)) = net.voltage_range(input)
    {
        for (c, _) in channels.iter().enumerate() {
            for (motor, &(driver, channel)) in &net.motor_channel {
                if driver == part
                    && channel == c
                    && let Model::DcMotor {
                        rated_v,
                        stall_current_a,
                        ..
                    } = net.parts[*motor].1.model
                {
                    total += stall_current_a * hi / rated_v;
                }
            }
        }
    }
    total
}

fn check_signal_net(net: &Netlist, members: &[PinId], report: &mut Report) {
    let mut outputs = Vec::new();
    let mut inputs = Vec::new();
    let mut addresses: BTreeMap<u8, PinId> = BTreeMap::new();
    for id in members {
        match net.pin(id) {
            Pin::Signal { dir, level, .. } => {
                let Some(lv) = net.level(id, level) else {
                    continue;
                };
                if matches!(dir, Dir::Out | Dir::InOut) {
                    outputs.push((id.clone(), lv, *dir));
                }
                if matches!(dir, Dir::In | Dir::InOut) {
                    inputs.push((id.clone(), lv));
                }
            }
            Pin::I2c { address, level } => {
                if let Some(lv) = net.level(id, level) {
                    outputs.push((id.clone(), lv, Dir::InOut));
                    inputs.push((id.clone(), lv));
                }
                if let Some(addr) = address
                    && let Some(other) = addresses.insert(*addr, id.clone())
                {
                    report.error(format!(
                        "I2C address 0x{addr:02x} is used by both {} and {}",
                        net.label(&other),
                        net.label(id)
                    ));
                }
            }
            _ => {}
        }
    }
    let hard_outputs: Vec<_> = outputs.iter().filter(|o| o.2 == Dir::Out).collect();
    if hard_outputs.len() > 1 {
        report.error(format!(
            "outputs {} and {} are wired together",
            net.label(&hard_outputs[0].0),
            net.label(&hard_outputs[1].0)
        ));
    }
    for (out, (high_v, _, _), _) in &outputs {
        for (input, (_, max_in_v, min_high_v)) in &inputs {
            if out == input {
                continue;
            }
            if high_v > max_in_v {
                report.error(format!(
                    "{} drives {high_v:.1} V into {}, which tolerates only {max_in_v:.1} V (use a level shifter)",
                    net.label(out),
                    net.label(input)
                ));
            } else if high_v < min_high_v {
                report.warn(format!(
                    "{}'s {high_v:.1} V high may not register on {} (needs {min_high_v:.1} V)",
                    net.label(out),
                    net.label(input)
                ));
            }
        }
    }
}

fn check_tie(net: &Netlist, src: &PinId, dst: &PinId, report: &mut Report) {
    let (Some((_, hi)), Pin::Signal { level, .. }) = (net.voltage_range(src), net.pin(dst)) else {
        report.error(format!("{} is tied to an unpowered rail", net.label(dst)));
        return;
    };
    if let Some((_, max_in_v, _)) = net.level(dst, level)
        && hi > max_in_v
    {
        report.error(format!(
            "{} is tied to {hi:.1} V, above the {max_in_v:.1} V it tolerates",
            net.label(dst)
        ));
    }
}

/// Finds the computer behind every USB plug.
fn check_usb(net: &mut Netlist, links: &[(PinId, PinId)], report: &mut Report) {
    let is_port = |id: &PinId| match &net.parts[id.0].1.model {
        Model::Computer { .. } => true,
        Model::UsbHub { upstream } => *upstream != id.1,
        _ => false,
    };
    // Plugged-in part -> the part with the port.
    let mut plugs: BTreeMap<usize, usize> = BTreeMap::new();
    let mut ports = BTreeSet::new();
    for (a, b) in links {
        let (plug, port) = match (is_port(a), is_port(b)) {
            (false, true) => (a, b),
            (true, false) => (b, a),
            _ => {
                let (a, b) = (net.label(a), net.label(b));
                report.error(format!("{a} and {b} must be a USB device and a port"));
                continue;
            }
        };
        if !ports.insert(port) {
            report.error(format!("{} takes one USB device", net.label(port)));
        }
        if plugs.insert(plug.0, port.0).is_some() {
            report.error(format!("{} is plugged in twice", net.label(plug)));
        }
    }
    for &device in plugs.keys() {
        let mut at = device;
        // No further than there are parts: hubs may be wired in a circle.
        for _ in 0..net.parts.len() {
            match plugs.get(&at) {
                Some(&next) => at = next,
                None => break,
            }
        }
        if matches!(net.parts[at].1.model, Model::Computer { .. }) {
            net.usb_host.insert(device, at);
        }
    }
}

/// Every joint drive needs a motor, an encoder, and a number of its own on a bus with a computer. A
/// servo has its own motor and encoder.
fn check_drives<'a>(
    net: &mut Netlist,
    nets: impl Iterator<Item = &'a Vec<PinId>> + Clone,
    can_ids: &BTreeMap<String, u8>,
    report: &mut Report,
) {
    let mut used: BTreeMap<(PinId, u8), usize> = BTreeMap::new();
    for i in 0..net.parts.len() {
        let name = net.name(i).to_string();
        let (bus, port) = match &net.parts[i].1.model {
            Model::JointDrive { bus, encoder, .. } => (bus, Some(encoder)),
            Model::Servo { bus, .. } => (bus, None),
            _ => continue,
        };
        let on_same = |pin: &String| {
            let id = (i, pin.clone());
            nets.clone()
                .find(|members| members.contains(&id))
                .map_or(&[][..], Vec::as_slice)
        };
        let bus_members = on_same(bus);
        let (motor, encoder) = match port {
            None => (Some(i), Some(i)),
            Some(port) => {
                let turned = net.motor_channel.iter().find(|(_, c)| c.0 == i);
                let encoder = on_same(port).iter().find(|(part, pin)| {
                    let model = &net.parts[*part].1.model;
                    matches!(model, Model::Encoder { interface, .. } if interface.contains(pin))
                });
                (turned.map(|(&m, _)| m), encoder.map(|e| e.0))
            }
        };
        let computer = bus_members.iter().find_map(|(part, pin)| {
            let model = &net.parts[*part].1.model;
            let adapter = matches!(model,
                Model::CanAdapter { can: own, .. } | Model::ServoAdapter { bus: own, .. }
                    if own == pin);
            net.usb_host
                .get(part)
                .filter(|_| adapter)
                .map(|c| (*c, *part))
        });
        match can_ids.get(&name) {
            None => report.error(format!("can_ids has no number for {name}")),
            Some(&id) => {
                if let Some(first) = bus_members.first()
                    && let Some(other) = used.insert((first.clone(), id), i)
                {
                    let other = net.name(other);
                    report.error(format!(
                        "{other} and {name} are both number {id} on one bus"
                    ));
                }
            }
        }
        match (motor, encoder, computer) {
            (Some(motor), Some(encoder), Some((computer, adapter))) => {
                let link = DriveLink {
                    motor,
                    encoder,
                    computer,
                    adapter,
                };
                net.drives.insert(i, link);
            }
            _ => {
                let mut missing = Vec::new();
                missing.extend(motor.is_none().then_some("a brushless motor"));
                missing.extend(encoder.is_none().then_some("an encoder"));
                missing.extend(
                    computer
                        .is_none()
                        .then_some("a computer, through a USB adapter on its bus"),
                );
                report.error(format!(
                    "{name} isn't connected to {}",
                    missing.join(" or ")
                ));
            }
        }
    }
}

fn check_cameras(net: &mut Netlist, links: &[(PinId, PinId)], report: &mut Report) {
    let mut used = BTreeSet::new();
    for (a, b) in links {
        let (camera, port) = match (&net.parts[a.0].1.model, &net.parts[b.0].1.model) {
            (Model::Camera(_), Model::Computer { .. }) => (a, b),
            (Model::Computer { .. }, Model::Camera(_)) => (b, a),
            _ => {
                report.error(format!(
                    "{} and {} must be a camera and a computer's camera port",
                    net.label(a),
                    net.label(b)
                ));
                continue;
            }
        };
        if !used.insert(camera) || !used.insert(port) {
            report.error(format!(
                "a camera port takes one camera: {} and {} are connected more than once",
                net.label(camera),
                net.label(port)
            ));
        }
        net.camera_host.insert(camera.0, port.0);
    }
    for (i, (_, spec)) in net.parts.iter().enumerate() {
        if matches!(spec.model, Model::Camera(_))
            && let Some(&computer) = net.usb_host.get(&i)
        {
            net.camera_host.insert(i, computer);
        }
    }
    for (i, (name, spec)) in net.parts.iter().enumerate() {
        if let Model::Camera(camera) = &spec.model {
            if !net.camera_host.contains_key(&i) {
                report.error(format!(
                    "{name}.{} is not connected to a computer",
                    camera.interface
                ));
            }
            if let Err(problem) = camera.check() {
                report.error(format!("camera {name} {problem}"));
            }
        }
    }
}

fn check_motors(net: &mut Netlist, links: &[(PinId, PinId)], max_duty: f32, report: &mut Report) {
    for (a, b) in links {
        let (driver_pin, motor_pin) = match (&net.parts[a.0].1.model, &net.parts[b.0].1.model) {
            (Model::MotorDriver { .. }, Model::DcMotor { .. }) => (a, b),
            (Model::DcMotor { .. }, Model::MotorDriver { .. }) => (b, a),
            (Model::JointDrive { .. }, Model::BrushlessMotor { .. }) => (a, b),
            (Model::BrushlessMotor { .. }, Model::JointDrive { .. }) => (b, a),
            _ => {
                report.error(format!(
                    "{} and {} must be a driver output and a motor of the kind that it drives",
                    net.label(a),
                    net.label(b)
                ));
                continue;
            }
        };
        if matches!(net.parts[driver_pin.0].1.model, Model::JointDrive { .. }) {
            let taken = net.motor_channel.values().any(|c| c.0 == driver_pin.0);
            let again = net.motor_channel.insert(motor_pin.0, (driver_pin.0, 0));
            if taken || again.is_some() {
                let (drive, motor) = (net.label(driver_pin), net.name(motor_pin.0));
                report.error(format!(
                    "{drive} and {motor}: a joint drive turns one motor"
                ));
            }
            continue;
        }
        let Model::MotorDriver {
            channels,
            motor_supply,
            continuous_current_a,
            peak_current_a,
            ..
        } = net.parts[driver_pin.0].1.model.clone()
        else {
            continue;
        };
        let Some(channel) = channels.iter().position(|c| c.out == driver_pin.1) else {
            report.error(format!(
                "{} is not a motor output channel",
                net.label(driver_pin)
            ));
            continue;
        };
        if net
            .motor_channel
            .insert(motor_pin.0, (driver_pin.0, channel))
            .is_some()
        {
            report.error(format!(
                "{} is connected to two driver channels",
                net.name(motor_pin.0)
            ));
        }
        if let (
            Some((_, supply_hi)),
            Model::DcMotor {
                rated_v,
                stall_current_a,
                ..
            },
        ) = (
            net.voltage_range(&(driver_pin.0, motor_supply)),
            &net.parts[motor_pin.0].1.model,
        ) {
            let motor = net.name(motor_pin.0).to_string();
            if supply_hi * max_duty > rated_v * 1.05 {
                report.warn(format!(
                    "{motor} is rated {rated_v:.1} V but its driver supplies up to {supply_hi:.1} V; keep PWM below {:.0}%",
                    100.0 * rated_v / supply_hi
                ));
            }
            let stall = stall_current_a * supply_hi / rated_v;
            if stall > peak_current_a {
                report.warn(format!(
                    "{motor} can draw {stall:.2} A at stall, above the driver's {peak_current_a:.1} A peak"
                ));
            } else if stall > continuous_current_a {
                report.warn(format!(
                    "{motor} can draw {stall:.2} A at stall, above the driver's {continuous_current_a:.1} A continuous rating"
                ));
            }
        }
    }
    for (i, (name, spec)) in net.parts.iter().enumerate() {
        let motor = matches!(
            spec.model,
            Model::DcMotor { .. } | Model::BrushlessMotor { .. }
        );
        if motor && !net.motor_channel.contains_key(&i) {
            report.error(format!("motor {name} is not connected to a motor driver"));
        }
    }
}
