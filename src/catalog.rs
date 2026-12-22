//! Data schema for real-world parts and materials, loaded from RON files.
//! Units are in the field names: `_v` volts, `_a` amperes, `_kg`, `_m`, `_hz`, `_nm` newton-metres.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use crate::camera::CameraSpec;

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct MaterialSpec {
    pub id: String,
    pub density_kg_m3: f32,
    /// Sliding friction coefficient. In contact, the higher of the two surfaces' values applies.
    pub friction: f32,
    /// Kept for reference; contacts are soft (MuJoCo), so bounce is not modelled from it.
    #[serde(default)]
    pub restitution: f32,
    /// For cameras: how blurred its reflections are, from 0.1 (polished) to 1 (dull). `None` is
    /// fully matte. Its colour comes from the geom.
    #[serde(default)]
    pub roughness: Option<f32>,
    /// `None` counts as a common plastic, see [`HeatSpec::default`].
    #[serde(default)]
    pub heat: Option<HeatSpec>,
    /// `None` counts as a common plastic, see [`Strength::default`].
    #[serde(default)]
    pub strength: Option<Strength>,
    /// How much pieces of it differ. `None` takes [`MaterialSpec::friction_range`]'s and
    /// [`MaterialSpec::density_tolerance`]'s defaults.
    #[serde(default)]
    pub tolerance: Option<MaterialTolerance>,
    #[serde(default)]
    pub source: String,
}

/// How much two pieces of a material differ, such as two prints or two rubber soles.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct MaterialTolerance {
    /// Lowest and highest sliding friction.
    pub friction: (f32, f32),
    /// ± share of its density.
    pub density: f32,
    #[serde(default)]
    pub source: String,
}

/// Friction of a material without a tolerance: ± this share.
pub const DEFAULT_FRICTION_TOLERANCE: f32 = 0.15;
/// Density of a material without a tolerance: ± this share.
pub const DEFAULT_DENSITY_TOLERANCE: f32 = 0.03;

impl MaterialSpec {
    /// Lowest and highest friction that a piece of it has.
    pub fn friction_range(&self) -> (f32, f32) {
        match &self.tolerance {
            Some(t) => t.friction,
            None => (
                self.friction * (1.0 - DEFAULT_FRICTION_TOLERANCE),
                self.friction * (1.0 + DEFAULT_FRICTION_TOLERANCE),
            ),
        }
    }

    /// ± share of its density, and so of the mass of a piece of it.
    pub fn density_tolerance(&self) -> f32 {
        self.tolerance
            .as_ref()
            .map_or(DEFAULT_DENSITY_TOLERANCE, |t| t.density)
    }
}

/// How a material takes heat.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct HeatSpec {
    pub specific_heat_j_per_kg_k: f32,
    pub conductivity_w_per_m_k: f32,
    /// Where a tenth of its strength at 23 °C is left, such as the heat deflection temperature of a plastic.
    pub softens_c: f32,
    /// What it withstands for 20 000 hours.
    pub max_c: f32,
}

/// Like ABS, but a bit worse.
impl Default for HeatSpec {
    fn default() -> Self {
        Self {
            specific_heat_j_per_kg_k: 1400.0,
            conductivity_w_per_m_k: 0.2,
            softens_c: 80.0,
            max_c: 60.0,
        }
    }
}

/// What breaks a material, at 23 °C.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Strength {
    pub tensile_mpa: f32,
    /// Energy that a blow needs to break it, per area of the break (Charpy, without a notch).
    pub impact_kj_m2: f32,
    /// Share of its tensile strength that it withstands two million times.
    pub endurance: f32,
    /// How fast a higher load wears it out: the inverse slope `k` of its S-N curve.
    pub fatigue_exponent: f32,
}

/// Like ABS, but a bit worse.
impl Default for Strength {
    fn default() -> Self {
        Self {
            tensile_mpa: 30.0,
            impact_kj_m2: 20.0,
            endurance: 0.15,
            fatigue_exponent: 6.0,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct PartSpec {
    pub id: String,
    pub name: String,
    pub manufacturer: String,
    pub datasheet: String,
    #[serde(default)]
    pub notes: String,
    pub mass_kg: f32,
    /// Bounding box (x, y, z).
    pub size_m: (f32, f32, f32),
    pub material: String,
    #[serde(default)]
    pub pins: BTreeMap<String, Pin>,
    /// Voltage ranges the part needs on its supply pins, and what it draws there.
    #[serde(default)]
    pub power: Vec<PowerRequirement>,
    #[serde(default)]
    pub limits: Limits,
    /// How much two of it differ. What is `None` comes from [`PartSpec::tolerance`]'s defaults.
    #[serde(default)]
    pub tolerance: Option<PartTolerance>,
    pub model: Model,
}

/// How much two of a part differ, as the maker gives it. Shares are ± of the nominal value.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct PartTolerance {
    /// Of a motor: torque per ampere, and with it the voltage that turning induces.
    pub torque_constant: Option<f32>,
    pub winding_resistance: Option<f32>,
    /// Of a motor: what it takes to turn at all, and its drag.
    pub friction: Option<f32>,
    /// Of a joint drive's gears. A servo's stall torque already counts its own.
    pub gear_efficiency: Option<f32>,
    /// Of a servo or joint drive: how far off its zero is, in radians either way.
    pub zero_offset_rad: Option<f32>,
    /// Of a battery's cells.
    pub internal_resistance: Option<f32>,
    /// Of a battery: the share of its capacity that it may lack. It only lowers it.
    pub capacity_fade: Option<f32>,
    pub source: String,
}

/// [`PartTolerance`] with every default filled in. 0 where the kind of part has no such thing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tolerance {
    pub torque_constant: f32,
    pub winding_resistance: f32,
    pub friction: f32,
    pub gear_efficiency: f32,
    pub zero_offset_rad: f32,
    pub internal_resistance: f32,
    pub capacity_fade: f32,
}

impl PartSpec {
    /// What its maker gives, and else what is usual for its kind: motors of a series differ by about a tenth
    /// (Feetech gives ± 10 % on its no-load figures), cells by a fifth in resistance and a few percent in
    /// capacity, and a servo's horn sits within a degree or so of its zero.
    pub fn tolerance(&self) -> Tolerance {
        let usual = match self.model {
            Model::Servo { .. } => Tolerance {
                torque_constant: 0.1,
                winding_resistance: 0.1,
                friction: 0.2,
                zero_offset_rad: 0.02,
                ..Default::default()
            },
            Model::BrushlessMotor { .. } => Tolerance {
                torque_constant: 0.05,
                winding_resistance: 0.07,
                friction: 0.2,
                ..Default::default()
            },
            Model::JointDrive { .. } => Tolerance {
                gear_efficiency: 0.03,
                zero_offset_rad: 0.005,
                ..Default::default()
            },
            Model::DcMotor { .. } => Tolerance {
                torque_constant: 0.1,
                winding_resistance: 0.1,
                friction: 0.2,
                ..Default::default()
            },
            Model::Battery { .. } => Tolerance {
                internal_resistance: 0.2,
                capacity_fade: 0.05,
                ..Default::default()
            },
            _ => Tolerance::default(),
        };
        let Some(given) = &self.tolerance else {
            return usual;
        };
        Tolerance {
            torque_constant: given.torque_constant.unwrap_or(usual.torque_constant),
            winding_resistance: given.winding_resistance.unwrap_or(usual.winding_resistance),
            friction: given.friction.unwrap_or(usual.friction),
            gear_efficiency: given.gear_efficiency.unwrap_or(usual.gear_efficiency),
            zero_offset_rad: given.zero_offset_rad.unwrap_or(usual.zero_offset_rad),
            internal_resistance: given
                .internal_resistance
                .unwrap_or(usual.internal_resistance),
            capacity_fade: given.capacity_fade.unwrap_or(usual.capacity_fade),
        }
    }
}

/// What the part withstands. For what is `None`, [`crate::health`] assumes something by the kind of part.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct Limits {
    /// Withstood for 20 000 hours: by the winding of a motor, or else by all of the part.
    pub max_c: Option<f32>,
    /// Where it fails at once, measured as `max_c`.
    pub fails_c: Option<f32>,
    /// Where a servo lets go to protect itself.
    pub shuts_off_c: Option<f32>,
    /// A shock that it survives: peak (g) and length (ms) of a half sine.
    pub shock: Option<(f32, f32)>,
    /// Torque that a motor can give for long, at its shaft.
    pub rated_torque_nm: Option<f32>,
    /// Torque that breaks its gears.
    pub breaking_torque_nm: Option<f32>,
    /// Hours that a motor lasts at its rated torque and full speed.
    pub life_h: Option<f32>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub enum Pin {
    PowerIn,
    PowerOut(PowerSource),
    Signal {
        dir: Dir,
        level: Level,
        #[serde(default)]
        pwm: bool,
    },
    /// An I2C bus connection (SDA + SCL as one pin). Devices have an address; controllers don't.
    I2c {
        address: Option<u8>,
        level: Level,
    },
    /// A CAN bus connection (CAN-H + CAN-L as one pin).
    Can,
    /// The data line of a chain of servos.
    ServoBus,
    /// A USB port, on a computer, or the plug of a device.
    Usb,
    /// Motor terminals (on a motor) or a motor output channel (on a driver).
    Motor,
    /// The data lanes of a camera ribbon cable, on a camera or a computer.
    Camera,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub enum Dir {
    In,
    Out,
    InOut,
}

/// Voltage levels of a signal pin.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub enum Level {
    Fixed {
        high_v: f32,
        /// Highest voltage the pin tolerates as an input.
        max_in_v: f32,
        /// Lowest voltage read as logic high.
        min_high_v: f32,
    },
    /// Follows the voltage of one of the part's power pins (e.g. a breakout's VCC).
    Rail(String),
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub enum PowerSource {
    /// The pack terminal of a [`Model::Battery`].
    Battery,
    /// A wall adapter's plug. The grid behind it never runs out.
    Mains { output_v: f32, max_current_a: f32 },
    /// A regulator fed from another pin of the same part.
    Regulated {
        from: String,
        output_v: f32,
        dropout_v: f32,
        max_current_a: f32,
        quiescent_a: f32,
        /// `None` for a linear regulator (input current = output current).
        efficiency: Option<f32>,
    },
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct PowerRequirement {
    pub pin: String,
    pub min_v: f32,
    pub max_v: f32,
    /// Typical current drawn from this pin while running.
    pub current_a: f32,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub enum Model {
    /// No behaviour beyond its pins (regulator modules, passive parts).
    Passive,
    Battery {
        series: u32,
        parallel: u32,
        cell_capacity_ah: f32,
        cell_internal_resistance_ohm: f32,
        cell_cutoff_v: f32,
        max_discharge_a: f32,
        /// Open-circuit cell voltage against state of charge (0..1), ascending.
        cell_ocv_curve: Vec<(f32, f32)>,
    },
    Microcontroller {
        loop_rate_hz: f32,
        pwm_channels: u32,
    },
    RangeSensor {
        /// Pins that must reach the controller for it to read the sensor.
        interface: Vec<String>,
        min_range_m: f32,
        max_range_m: f32,
        /// Full cone angle.
        fov_deg: f32,
        rate_hz: f32,
        /// Standard deviation as a fraction of the distance.
        noise_fraction: f32,
        resolution_m: f32,
        /// Measures with light, which dust weakens.
        #[serde(default)]
        optical: bool,
        /// Standard deviation of what it adds to every distance, each part its own. With
        /// [`Imperfections::sensor_bias`](crate::imperfect::Imperfections).
        #[serde(default)]
        offset_m: f32,
    },
    Imu {
        interface: Vec<String>,
        rate_hz: f32,
        accel_range_g: f32,
        gyro_range_dps: f32,
        accel_noise_g_per_sqrt_hz: f32,
        gyro_noise_dps_per_sqrt_hz: f32,
        /// Typical error of the tilt that it works out by itself. `None` if it only measures.
        #[serde(default)]
        tilt_error_deg: Option<f32>,
        /// The rest only with [`Imperfections::sensor_bias`](crate::imperfect::Imperfections). Standard deviations of
        /// the bias that it has when it is switched on (zero-rate output, zero-g offset), each axis its own.
        #[serde(default)]
        gyro_bias_dps: f32,
        #[serde(default)]
        accel_bias_g: f32,
        /// How much the bias moves per kelvin away from 25 °C, either way.
        #[serde(default)]
        gyro_bias_dps_per_k: f32,
        #[serde(default)]
        accel_bias_g_per_k: f32,
        /// Bias instability: the floor of its Allan deviation, where the bias wanders.
        #[serde(default)]
        gyro_instability_dps: f32,
        #[serde(default)]
        accel_instability_g: f32,
    },
    /// Closes while enough force presses on what it is built into, such as a foot on the ground.
    Switch {
        interface: Vec<String>,
        /// Force at which it closes.
        operating_force_n: f32,
        /// Force below which it opens again.
        releasing_force_n: f32,
    },
    /// Quadrature encoder on a motor shaft.
    Encoder {
        interface: Vec<String>,
        counts_per_motor_rev: f32,
        /// Standard deviation of the count that it starts from, where the shaft is at 0. With
        /// [`Imperfections::sensor_bias`](crate::imperfect::Imperfections).
        #[serde(default)]
        zero_offset_counts: f32,
    },
    DcMotor {
        rated_v: f32,
        /// At the output shaft, at `rated_v`.
        free_speed_rpm: f32,
        free_current_a: f32,
        stall_torque_nm: f32,
        stall_current_a: f32,
        gear_ratio: f32,
        /// Rotor inertia before the gearbox.
        rotor_inertia_kg_m2: f32,
    },
    MotorDriver {
        /// Pin that powers the motors.
        motor_supply: String,
        channels: Vec<DriverChannel>,
        /// Driver is disabled while this input is low.
        standby: Option<String>,
        continuous_current_a: f32,
        peak_current_a: f32,
    },
    /// A bare three-phase motor. Any gearbox is part of how it is mounted.
    BrushlessMotor {
        /// Per ampere of q-axis current (amplitude of the phase current).
        torque_constant_nm_per_a: f32,
        kv_rpm_per_v: f32,
        phase_resistance_ohm: f32,
        /// Volts of a supply, and the amperes it delivers to the motor spinning freely.
        no_load: (f32, f32),
        rotor_inertia_kg_m2: f32,
    },
    /// A controller that keeps the joint of a brushless motor at an angle, as told over CAN.
    JointDrive {
        motor_supply: String,
        motor: String,
        bus: String,
        /// Port for the encoder on the motor's shaft.
        encoder: String,
        peak_current_a: f32,
    },
    /// Puts a computer on a CAN bus.
    CanAdapter {
        usb: String,
        can: String,
        /// Bits per second on the bus. `None`: 1 Mbit/s, the most of classic CAN.
        #[serde(default)]
        bitrate: Option<f32>,
    },
    /// Motor, gears, encoder and drive in one case, which keeps its shaft at an angle, as told over
    /// its bus. Everything is at its shaft.
    Servo {
        supply: String,
        bus: String,
        rated_v: f32,
        /// These three at `rated_v`.
        free_speed_rpm: f32,
        stall_torque_nm: f32,
        stall_current_a: f32,
        free_current_a: f32,
        counts_per_rev: f32,
        /// Of the rotor, as felt through the gears.
        inertia_kg_m2: f32,
        /// Tells its temperature over the bus.
        #[serde(default)]
        thermometer: bool,
        /// Bits per second on its bus, as it comes set. `None`: 1 Mbit/s. With
        /// [`Imperfections::bus`](crate::imperfect::Imperfections), as all after it.
        #[serde(default)]
        baud: Option<f32>,
        /// Bytes on the bus to give it an angle, and to read its angle back (the question and the answer). `None`:
        /// (13, 16), a write of angle, time and speed, and a read of two bytes, in Feetech's protocol.
        #[serde(default)]
        bus_bytes: Option<(f32, f32)>,
        /// Play of its gears at the shaft, new. `None`: 1°, an estimate. With
        /// [`Imperfections::gear_play`](crate::imperfect::Imperfections).
        #[serde(default)]
        backlash_deg: Option<f32>,
    },
    /// Puts a computer on a servo bus.
    ServoAdapter {
        usb: String,
        bus: String,
        /// The fastest that it talks, in bits per second. `None`: as fast as the servos.
        #[serde(default)]
        baud: Option<f32>,
    },
    /// Gives a computer more USB ports.
    UsbHub {
        upstream: String,
    },
    /// An onboard computer running a trained model. Its idle current is the `power` entry of
    /// `supply`.
    Computer {
        /// Pins that must reach the microcontroller for it to receive commands.
        interface: Vec<String>,
        supply: String,
        /// Drawn from `supply` on top of idle when fully busy.
        full_load_extra_a: f32,
        /// Sustained speed, such as its Linpack result.
        gflops: f32,
        /// Part of `gflops` that neural network inference reaches.
        inference_efficiency: f32,
        /// Time per inference that doesn't depend on the model's size.
        overhead_s: f32,
        thermal: Thermal,
    },
    /// Passes signals between paired pins, translating levels.
    LevelShifter {
        pairs: Vec<(String, String)>,
    },
    /// A ball rolling freely in a housing (`material` is the housing's).
    BallCaster {
        ball_diameter_m: f32,
        /// Mounting surface to ground, without spacers.
        height_m: f32,
        ball_material: String,
    },
    /// A wheel with free rollers around its rim, so that it also rolls along its axle (`material` is the hub's). Its
    /// plates lie side by side on the axle, each turned against the one before to fill the gaps.
    OmniWheel {
        /// Over the rollers.
        diameter_m: f32,
        plates: u32,
        /// Between the middles of two plates.
        plate_spacing_m: f32,
        rollers_per_plate: u32,
        roller_length_m: f32,
        /// In its middle, where it is thickest.
        roller_diameter_m: f32,
        roller_mass_kg: f32,
        roller_material: String,
    },
    Camera(Box<CameraSpec>),
    /// A lamp on a robot, such as a headlight.
    Lamp {
        supply: String,
        /// Input that switches it, and dims it by PWM. Always on without one.
        control: Option<String>,
        /// Lit while the input is low, also when nothing drives it.
        #[serde(default)]
        active_low: bool,
        lumens: f32,
        color_temperature_k: f32,
        beam_deg: f32,
        radius_m: f32,
        /// Drawn from `supply` at full brightness, on top of its `power` entry.
        full_current_a: f32,
    },
}

/// One lump of heat capacity, cooled by the ambient air.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Thermal {
    /// To ambient, with the fan off.
    pub resistance_k_per_w: f32,
    #[serde(default)]
    pub fan: Option<Fan>,
    pub heat_capacity_j_per_k: f32,
    /// The clock slows down linearly from `throttle_start_c` to `throttle_full_c`, where it runs
    /// at `throttled_speed` (a fraction of full speed).
    pub throttle_start_c: f32,
    pub throttle_full_c: f32,
    pub throttled_speed: f32,
    pub shutdown_c: f32,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Fan {
    pub on_c: f32,
    pub off_c: f32,
    /// To ambient, with the fan running.
    pub resistance_k_per_w: f32,
}

/// One H-bridge: `in1`/`in2` pick direction, `pwm` sets duty, `out` goes to the motor.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct DriverChannel {
    pub in1: String,
    pub in2: String,
    pub pwm: String,
    pub out: String,
}

#[derive(Clone, Debug, Default)]
pub struct PartCatalog {
    pub parts: BTreeMap<String, PartSpec>,
    pub materials: BTreeMap<String, MaterialSpec>,
}

#[derive(Debug)]
pub enum CatalogError {
    Io(std::io::Error),
    Parse { source: String, error: String },
    Duplicate(String),
}

impl std::fmt::Display for CatalogError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Parse { source, error } => write!(f, "{source}: {error}"),
            Self::Duplicate(id) => write!(f, "duplicate id `{id}`"),
        }
    }
}

impl std::error::Error for CatalogError {}

impl PartCatalog {
    pub fn add_part_ron(&mut self, source: &str, text: &str) -> Result<(), CatalogError> {
        let part: PartSpec = parse(source, text)?;
        if self.parts.contains_key(&part.id) {
            return Err(CatalogError::Duplicate(part.id));
        }
        self.parts.insert(part.id.clone(), part);
        Ok(())
    }

    /// A RON list of materials.
    pub fn add_materials_ron(&mut self, source: &str, text: &str) -> Result<(), CatalogError> {
        let materials: Vec<MaterialSpec> = parse(source, text)?;
        for material in materials {
            if self.materials.contains_key(&material.id) {
                return Err(CatalogError::Duplicate(material.id));
            }
            self.materials.insert(material.id.clone(), material);
        }
        Ok(())
    }

    /// Loads `dir/materials.ron` (if present) and every `dir/parts/*.ron`.
    pub fn load_dir(&mut self, dir: &Path) -> Result<(), CatalogError> {
        let materials = dir.join("materials.ron");
        if materials.exists() {
            let text = std::fs::read_to_string(&materials).map_err(CatalogError::Io)?;
            self.add_materials_ron(&materials.display().to_string(), &text)?;
        }
        let mut files: Vec<_> = std::fs::read_dir(dir.join("parts"))
            .map_err(CatalogError::Io)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "ron"))
            .collect();
        files.sort();
        for path in files {
            let text = std::fs::read_to_string(&path).map_err(CatalogError::Io)?;
            self.add_part_ron(&path.display().to_string(), &text)?;
        }
        Ok(())
    }

    pub fn merge(&mut self, other: PartCatalog) -> Result<(), CatalogError> {
        for (id, part) in other.parts {
            if self.parts.insert(id.clone(), part).is_some() {
                return Err(CatalogError::Duplicate(id));
            }
        }
        for (id, material) in other.materials {
            if self.materials.insert(id.clone(), material).is_some() {
                return Err(CatalogError::Duplicate(id));
            }
        }
        Ok(())
    }
}

fn parse<T: serde::de::DeserializeOwned>(source: &str, text: &str) -> Result<T, CatalogError> {
    ron::Options::default()
        .with_default_extension(ron::extensions::Extensions::IMPLICIT_SOME)
        .from_str(text)
        .map_err(|e| CatalogError::Parse {
            source: source.to_string(),
            error: e.to_string(),
        })
}

/// Linear interpolation in an ascending `(x, y)` table, clamped at the ends.
pub fn interpolate(table: &[(f32, f32)], x: f32) -> f32 {
    let Some(first) = table.first() else {
        return 0.0;
    };
    if x <= first.0 {
        return first.1;
    }
    for pair in table.windows(2) {
        let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
        if x <= x1 {
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
        }
    }
    table[table.len() - 1].1
}
