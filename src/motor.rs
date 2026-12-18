use avian3d::prelude::*;
use bevy::prelude::*;

/// Velocity motor for a [`RevoluteJoint`] on the same entity.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct WheelMotor {
    /// Target angular velocity about the hinge axis, rad/s.
    pub target_speed: f32,
    /// Torque limit, N·m. Zero or less disables the motor (avian would treat it as unlimited).
    pub max_torque: f32,
}

pub(crate) struct MotorPlugin;

impl Plugin for MotorPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(FixedUpdate, apply_wheel_motors);
    }
}

fn apply_wheel_motors(mut joints: Query<(&WheelMotor, &mut RevoluteJoint), Changed<WheelMotor>>) {
    for (motor, mut joint) in &mut joints {
        joint.motor = AngularMotor {
            enabled: motor.max_torque > 0.0,
            target_velocity: motor.target_speed,
            max_torque: motor.max_torque,
            motor_model: MotorModel::AccelerationBased {
                stiffness: 0.0,
                damping: 20.0,
            },
            ..joint.motor
        };
    }
}
