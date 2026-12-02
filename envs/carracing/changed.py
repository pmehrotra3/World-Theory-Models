# What this file is for:
#   The changed worlds of Phase 2: one environment per change of the car.
#   Each one is the base environment with one setting changed, and info["world"]["name"] names the change.
# Which official file it ports:
#   None (the official World Models code has no changed worlds). It builds on envs/carracing/base.py.
# Which scripts use it:
#   envs/__init__.py registers each function below. scripts/07_adapt.py runs Phase 2 in these envs.
#
# Note on steering: car_dynamics.py limits the front wheel angle to +-0.4 (lines 131-132), so steering
# commands above 0.4 already saturate. WeakSteer (x0.5) therefore only weakens commands below 0.8.

# The base environment that applies gains, friction and the pedal swap.
from envs.carracing.base import CarRacingWorldEnv


# What it does:
#   Builds CarRacingWM-SwapPedals-v0: (steer, gas, brake) -> (steer, brake, gas). Repair edit: re-link.
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv with the gas and brake pedals swapped.
def make_swap_pedals_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the pedals swapped.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="SwapPedals", swap_pedals=True)
    # Give the environment back.
    return env


# What it does:
#   Builds CarRacingWM-WeakGas-v0: gas x 0.5. Repair edit: setting.
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv with half the gas.
def make_weak_gas_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the gas gain set to 0.5.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="WeakGas", gas_gain=0.5)
    # Give the environment back.
    return env


# What it does:
#   Builds CarRacingWM-NoBrake-v0: brake -> 0. Repair edit: unlink.
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv whose brake does nothing.
def make_no_brake_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the brake gain set to 0.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="NoBrake", brake_gain=0.0)
    # Give the environment back.
    return env


# What it does:
#   Builds CarRacingWM-NoGas-v0: gas -> 0. Repair edit: unlink.
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv whose gas does nothing.
def make_no_gas_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the gas gain set to 0.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="NoGas", gas_gain=0.0)
    # Give the environment back.
    return env


# What it does:
#   Builds CarRacingWM-FlipSteer-v0: steer x -1. Repair edit: new rule.
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv whose steering is mirrored.
def make_flip_steer_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the steering gain set to -1.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="FlipSteer", steer_gain=-1.0)
    # Give the environment back.
    return env


# What it does:
#   Builds CarRacingWM-WeakSteer-v0: steer x 0.5. Repair edit: setting.
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv with half the steering.
def make_weak_steer_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the steering gain set to 0.5.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="WeakSteer", steer_gain=0.5)
    # Give the environment back.
    return env


# What it does:
#   Builds CarRacingWM-LowGrip-v0: friction x 0.5. Repair edit: background setting.
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv with half the tyre/road friction.
def make_low_grip_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the friction scale set to 0.5.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="LowGrip", friction_scale=0.5)
    # Give the environment back.
    return env


# What it does:
#   Builds CarRacingWM-SwapPedalsWeakSteer-v0: a combined change (pedal swap AND steer x 0.5).
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv with both changes.
def make_swap_pedals_weak_steer_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the pedals swapped and the steering gain set to 0.5.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="SwapPedalsWeakSteer",
                            swap_pedals=True, steer_gain=0.5)
    # Give the environment back.
    return env


# What it does:
#   Builds CarRacingWM-StuckRight-v0: the steering is stuck at full right whatever the command (gain 0, offset 1).
#   Repair edit: unlink the steering and move the background setting.
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv that always steers right.
def make_stuck_right_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the steering gain 0 and the steering offset 1.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="StuckRight", steer_gain=0.0,
                            steer_offset=1.0)
    # Give the environment back.
    return env


# What it does:
#   Builds CarRacingWM-StuckLeft-v0: the steering is stuck at full left whatever the command (gain 0, offset -1).
#   Repair edit: unlink the steering and move the background setting.
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv that always steers left.
def make_stuck_left_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the steering gain 0 and the steering offset -1.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="StuckLeft", steer_gain=0.0,
                            steer_offset=-1.0)
    # Give the environment back.
    return env


# What it does:
#   Builds CarRacingWM-AlwaysGas-v0: the gas is stuck at full whatever the command (gain 0, offset 1).
#   Repair edit: unlink the gas and move the background setting.
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv that always accelerates.
def make_always_gas_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the gas gain 0 and the gas offset 1.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="AlwaysGas", gas_gain=0.0,
                            gas_offset=1.0)
    # Give the environment back.
    return env


# What it does:
#   Builds CarRacingWM-NoSteer-v0: the steering does nothing (gain 0). Repair edit: unlink.
# Inputs:
#   full_episode: bool. If True, termination is ignored.   render_mode: string or None.
# Returns:
#   A CarRacingWorldEnv whose steering is dead.
def make_no_steer_env(full_episode=False, render_mode="rgb_array"):
    # Build the base environment with the steering gain set to 0.
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="NoSteer", steer_gain=0.0)
    # Give the environment back.
    return env


# The settings of every change, by name. scripts/07_adapt.py uses this to switch the world in the middle of
# an episode. Each entry lists only the settings that differ from the standard car.
CHANGES = {
    "SwapPedals": {"swap_pedals": True},
    "WeakGas": {"gas_gain": 0.5},
    "NoBrake": {"brake_gain": 0.0},
    "NoGas": {"gas_gain": 0.0},
    "FlipSteer": {"steer_gain": -1.0},
    "WeakSteer": {"steer_gain": 0.5},
    "LowGrip": {"friction_scale": 0.5},
    "SwapPedalsWeakSteer": {"swap_pedals": True, "steer_gain": 0.5},
    "StuckRight": {"steer_gain": 0.0, "steer_offset": 1.0},
    "StuckLeft": {"steer_gain": 0.0, "steer_offset": -1.0},
    "AlwaysGas": {"gas_gain": 0.0, "gas_offset": 1.0},
    "NoSteer": {"steer_gain": 0.0},
}


# What it does:
#   Switches the world of a RUNNING environment to a changed world, without resetting the episode.
#   Phase 2 uses this so that the change happens in the middle of normal driving.
# Inputs:
#   env: an environment made with gymnasium.make("CarRacingWM-v0", ...).
#   change_name: string, a key of CHANGES (for example "SwapPedals").
# Returns: nothing (the environment is changed in place).
def apply_change_to_env(env, change_name):
    # gymnasium.make wraps our environment in other wrappers. Walk inwards until we find ours.
    world_env = env
    while not isinstance(world_env, CarRacingWorldEnv):
        # Go one wrapper deeper.
        world_env = world_env.env
    # Read the settings of this change.
    settings = CHANGES[change_name]
    # Set each setting that this change lists (the others keep the standard car's values).
    if "gas_gain" in settings:
        world_env.gas_gain = settings["gas_gain"]
    if "brake_gain" in settings:
        world_env.brake_gain = settings["brake_gain"]
    if "steer_gain" in settings:
        world_env.steer_gain = settings["steer_gain"]
    if "friction_scale" in settings:
        world_env.friction_scale = settings["friction_scale"]
    if "swap_pedals" in settings:
        world_env.swap_pedals = settings["swap_pedals"]
    # The offsets of the stuck-steering and stuck-gas worlds.
    if "steer_offset" in settings:
        world_env.steer_offset = settings["steer_offset"]
    if "gas_offset" in settings:
        world_env.gas_offset = settings["gas_offset"]
    # Name the world after the change, so info["world"]["name"] shows it.
    world_env.world_name = change_name
