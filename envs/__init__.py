# What this file is for:
#   Registers every environment ID with Gymnasium, so that gymnasium.make("CarRacingWM-v0") works.
#   Importing the package "envs" runs this file once.
# Which official file it ports:
#   None (the official code builds its env with make_env in env.py lines 29-42).
# Which scripts use it:
#   Every script and test that creates an environment starts with "import envs".

# os lets us set environment variables; sys tells which operating system this is.
import os
import sys
# gymnasium holds the registry of environment IDs.
import gymnasium

# Tell SDL (used by pygame inside CarRacing) to draw without a screen, for headless runs.
# setdefault keeps the user's own value if SDL_VIDEODRIVER is already set.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
# On Linux, tell MuJoCo to draw without a screen. This must be set BEFORE dm_control is imported,
# so scripts import "envs" first. The user's own value is kept.
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

# Every environment ID and the function that builds it ("module:function").
ENV_ENTRY_POINTS = [
    ["CarRacingWM-v0", "envs.carracing.base:make_standard_env"],
    ["CarRacingWM-Random-v0", "envs.carracing.randomized:make_random_env"],
    ["CarRacingWM-SwapPedals-v0", "envs.carracing.changed:make_swap_pedals_env"],
    ["CarRacingWM-WeakGas-v0", "envs.carracing.changed:make_weak_gas_env"],
    ["CarRacingWM-NoBrake-v0", "envs.carracing.changed:make_no_brake_env"],
    ["CarRacingWM-NoGas-v0", "envs.carracing.changed:make_no_gas_env"],
    ["CarRacingWM-FlipSteer-v0", "envs.carracing.changed:make_flip_steer_env"],
    ["CarRacingWM-WeakSteer-v0", "envs.carracing.changed:make_weak_steer_env"],
    ["CarRacingWM-LowGrip-v0", "envs.carracing.changed:make_low_grip_env"],
    ["CarRacingWM-SwapPedalsWeakSteer-v0", "envs.carracing.changed:make_swap_pedals_weak_steer_env"],
    ["CarRacingWM-StuckRight-v0", "envs.carracing.changed:make_stuck_right_env"],
    ["CarRacingWM-StuckLeft-v0", "envs.carracing.changed:make_stuck_left_env"],
    ["CarRacingWM-AlwaysGas-v0", "envs.carracing.changed:make_always_gas_env"],
    ["CarRacingWM-NoSteer-v0", "envs.carracing.changed:make_no_steer_env"],
]

# A plain list of just the IDs, which tests/test_envs.py loops over.
ALL_ENV_IDS = []

# Go through every (ID, entry point) pair.
for env_id_and_entry_point in ENV_ENTRY_POINTS:
    # The first item is the environment ID.
    env_id = env_id_and_entry_point[0]
    # The second item says which function builds the environment.
    entry_point = env_id_and_entry_point[1]
    # Remember the ID in the plain list.
    ALL_ENV_IDS.append(env_id)
    # Check that the ID is not registered yet (importing twice must not register twice).
    if env_id not in gymnasium.registry:
        # Register the ID. disable_env_checker=True because our inner env is already checked by Gymnasium.
        gymnasium.register(id=env_id, entry_point=entry_point, disable_env_checker=True)

# The MuJoCo environments, each in its own folder. Only names are written here, so "import envs" does not load MuJoCo;
# tests/test_mujoco_envs.py checks that the change names match each folder's changed.py.
# Each row: folder, ID prefix, names of the altered worlds.
MUJOCO_ENVIRONMENTS = [
    ["cheetah_run", "CheetahRunWM", ["Disable0", "Disable1", "Disable2", "Disable3", "Disable4", "Disable5", "Weak3", "Swap03", "Flip0", "LowFriction", "FlipAll", "SwapSides", "DisableHalf", "WeakAll", "StrongAll", "HeavyGravity", "HugeDamping"]],
    ["walker_walk", "WalkerWalkWM", ["Disable0", "Weak3", "Swap03", "Flip0", "LowFriction", "FlipAll", "SwapSides", "SwapHipKnee", "DisableHalf", "WeakAll", "StrongAll", "HeavyGravity", "HugeDamping"]],
    ["hopper_stand", "HopperStandWM", ["Disable0", "Weak2", "Swap02", "Flip0", "LowFriction", "FlipAll", "SwapSides", "DisableHalf", "WeakAll", "StrongAll", "HeavyGravity", "HugeDamping"]],
    ["finger_spin", "FingerSpinWM", ["Disable0", "Weak1", "Swap01", "Flip0", "LowFriction", "FlipAll", "SwapSides", "DisableHalf", "WeakAll", "StrongAll", "HugeDamping"]],
    ["reacher_easy", "ReacherEasyWM", ["Disable0", "Weak1", "Swap01", "Flip0", "HighDamping", "FlipAll", "SwapSides", "DisableHalf", "WeakAll", "StrongAll", "HugeDamping"]],
]

# A plain list of every MuJoCo environment ID.
ALL_MUJOCO_ENV_IDS = []
# Go through every folder and register its normal, randomized and altered worlds.
for mujoco_row in MUJOCO_ENVIRONMENTS:
    folder = "envs." + mujoco_row[0]
    prefix = mujoco_row[1]
    # Each entry: the ID, the function that builds the environment and its fixed inputs.
    mujoco_entries = [[prefix + "-v0", folder + ".base:make_standard_env", {}],
                      [prefix + "-Random-v0", folder + ".randomized:make_random_env", {}]]
    for change_name in mujoco_row[2]:
        mujoco_entries.append([prefix + "-" + change_name + "-v0", folder + ".changed:make_changed_env",
                               {"change_name": change_name}])
    for mujoco_entry in mujoco_entries:
        ALL_MUJOCO_ENV_IDS.append(mujoco_entry[0])
        if mujoco_entry[0] not in gymnasium.registry:
            gymnasium.register(id=mujoco_entry[0], entry_point=mujoco_entry[1], kwargs=mujoco_entry[2],
                               disable_env_checker=True)
