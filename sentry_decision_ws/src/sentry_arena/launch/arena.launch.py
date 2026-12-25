from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    defaults = {
        "arena_root": EnvironmentVariable("ARENA_ROOT", default_value="."),
        "map": "rmuc2027", "seed": "42", "duration": "420", "visualize": "true", "port": "8765",
        "output_dir": "", "own_team": "red",
        "red_strategy": "",
        "blue_strategy": "",
        "execution_mode": "native", "realtime": "false", "folding_practice_root": "",
    }
    types = {"seed": int, "duration": int, "port": int, "visualize": bool, "realtime": bool}
    state = Node(package="sentry_state", executable="state_node", output="screen")
    return LaunchDescription([
        *(DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()),
        state,
        RegisterEventHandler(OnProcessExit(target_action=state,
            on_exit=[EmitEvent(event=Shutdown(reason="sentry_state exited; restart the launch for a new session"))])),
        Node(package="sentry_arena", executable="arena_adapter", output="screen", sigterm_timeout="12",
             parameters=[{name: ParameterValue(LaunchConfiguration(name), value_type=types.get(name, str))
                          for name in defaults}]),
    ])
