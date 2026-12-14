"""Data collection on the OAK-1 rig: sensors + motor only, NO controller_node.

The collector on the GPU machine (rig/collect_real.py) is the only publisher of /motor/command.
Copy this file to ~/Inverted_pendulum/ros2_ws/src/me130_pendulum/launch/ on the Pi, rebuild, then:
    ros2 launch me130_pendulum collect.launch.py

Safety that stays active without controller_node:
  * motor_node stops the motor if no /motor/command arrives for command_timeout_s
  * motor_node clips to max_duty
  * collect_real.py coasts (u = 0) past --theta-max and whenever its angle data goes stale
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # same values as balance.launch.py on this Pi
        DeclareLaunchArgument("deadband", default_value="0.033"),
        DeclareLaunchArgument("motor_sign", default_value="1.0"),
        DeclareLaunchArgument("max_duty", default_value="1.0"),
        # 0.2 s = 6 camera frames: a crashed collector or a pulled cable stops the motor quickly
        DeclareLaunchArgument("command_timeout_s", default_value="0.2"),
        # theta now comes from the encoder; the IMU is optional. use_imu:=false lets you unplug it
        # (with it unplugged, imu_node would crash and its on_exit=Shutdown would stop everything).
        DeclareLaunchArgument("use_imu", default_value="false"),

        Node(package="me130_pendulum", executable="imu_node", name="imu_node",
             output="screen", on_exit=Shutdown(), condition=IfCondition(LaunchConfiguration("use_imu"))),
        Node(package="me130_pendulum", executable="encoder_node", name="encoder_node",
             output="screen", on_exit=Shutdown()),
        Node(package="me130_pendulum", executable="motor_node", name="motor_node",
             output="screen",
             parameters=[{"deadband": LaunchConfiguration("deadband"),
                          "motor_sign": LaunchConfiguration("motor_sign"),
                          "max_duty": LaunchConfiguration("max_duty"),
                          "command_timeout_s": LaunchConfiguration("command_timeout_s")}],
             on_exit=Shutdown()),
    ])
