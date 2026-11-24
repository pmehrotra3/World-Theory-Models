# What this file is for:
#   The altered worlds of Reacher reaching a target (DMC task reacher-easy): one environment per change, and the function that switches a running environment.
# Which official file it ports:
#   Port of our own .claude/neotm.py (CHANGES, make_env), with more changes. It builds on envs/reacher_easy/base.py.
# Which scripts use it:
#   envs/__init__.py registers the environments. scripts/07_adapt.py uses apply_change_to_env.

# The environment this file builds on.
from envs.reacher_easy.base import ReacherEasyEnv

# The settings of every change, by name. Each entry lists only what differs from the standard world. After each name:
# what changes, and the repair the World Theory Model should find.
CHANGES = {
    # Motor 0 (shoulder) does nothing. Repair: unlink.
    "Disable0": {"motor_strength": {0: 0.0}},
    # Motor 1 (wrist) at half strength. Repair: setting.
    "Weak1": {"motor_strength": {1: 0.5}},
    # The commands of motors 0 and 1 (shoulder, wrist) are crossed. Repair: re-link.
    "Swap01": {"swap": [0, 1]},
    # Motor 0 (shoulder) is reversed. Repair: new rule.
    "Flip0": {"motor_strength": {0: -1.0}},
    # The joints are damped 5 times as much (the reacher touches nothing, so friction cannot change it). Repair: background setting.
    "HighDamping": {"damping_scale": 5.0},
}


# What it does:
#   Builds one altered world. gymnasium.make("ReacherEasyWM-<change>-v0") calls this function.
# Inputs:
#   change_name: string, a key of CHANGES.   full_episode: bool.   render_mode: string.
# Returns:
#   A ReacherEasyEnv with the change.
def make_changed_env(change_name, full_episode=False, render_mode="rgb_array"):
    return ReacherEasyEnv(full_episode=full_episode, render_mode=render_mode, world_name=change_name, **CHANGES[change_name])


# What it does:
#   Switches the world of a RUNNING environment to a changed world, without resetting the episode.
# Inputs:
#   env: an environment made with gymnasium.make("ReacherEasyWM-v0", ...).   change_name: string, a key of CHANGES.
# Returns: nothing (the environment is changed in place).
def apply_change_to_env(env, change_name):
    env.unwrapped.set_world(change_name, **CHANGES[change_name])
