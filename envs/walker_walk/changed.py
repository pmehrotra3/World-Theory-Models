# What this file is for:
#   The altered worlds of Walker walking (DMC task walker-walk): one environment per change, and the function that switches a running environment.
# Which official file it ports:
#   Port of our own .claude/neotm.py (CHANGES, make_env), with more changes. It builds on envs/walker_walk/base.py.
# Which scripts use it:
#   envs/__init__.py registers the environments. scripts/07_adapt.py uses apply_change_to_env.

# The environment this file builds on.
from envs.walker_walk.base import WalkerWalkEnv

# The settings of every change, by name. Each entry lists only what differs from the standard world. After each name:
# what changes, and the repair the World Theory Model should find.
CHANGES = {
    # Motor 0 (right hip) does nothing. Repair: unlink.
    "Disable0": {"motor_strength": {0: 0.0}},
    # Motor 3 (left hip) at half strength. Repair: setting.
    "Weak3": {"motor_strength": {3: 0.5}},
    # The commands of motors 0 and 3 (right hip, left hip) are crossed. Repair: re-link.
    "Swap03": {"swap": [0, 3]},
    # Motor 0 (right hip) is reversed. Repair: new rule.
    "Flip0": {"motor_strength": {0: -1.0}},
    # Every surface has 0.3 times the friction. Repair: background setting.
    "LowFriction": {"friction_scale": 0.3},
}


# What it does:
#   Builds one altered world. gymnasium.make("WalkerWalkWM-<change>-v0") calls this function.
# Inputs:
#   change_name: string, a key of CHANGES.   full_episode: bool.   render_mode: string.
# Returns:
#   A WalkerWalkEnv with the change.
def make_changed_env(change_name, full_episode=False, render_mode="rgb_array"):
    return WalkerWalkEnv(full_episode=full_episode, render_mode=render_mode, world_name=change_name, **CHANGES[change_name])


# What it does:
#   Switches the world of a RUNNING environment to a changed world, without resetting the episode.
# Inputs:
#   env: an environment made with gymnasium.make("WalkerWalkWM-v0", ...).   change_name: string, a key of CHANGES.
# Returns: nothing (the environment is changed in place).
def apply_change_to_env(env, change_name):
    env.unwrapped.set_world(change_name, **CHANGES[change_name])
