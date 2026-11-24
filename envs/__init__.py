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
# On Linux, tell MuJoCo (the DMC tasks) to draw without a screen. This must be set BEFORE dm_control is imported,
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

# The DeepMind Control Suite, from pixels. Only names are handled here: MuJoCo is loaded when an env is made.
from envs.dmc.tasks import DMC_TASKS, ALTERED_TASKS, ALTERED_CHANGES, dmc_env_id

# A plain list of every DMC environment ID, and the IDs of the altered worlds alone.
ALL_DMC_ENV_IDS = []
ALTERED_DMC_ENV_IDS = []
# The ID, entry point and fixed inputs of every DMC environment.
DMC_ENTRY_POINTS = []
# One standard environment per task of the suite.
for domain_and_tasks in DMC_TASKS:
    for task_name in domain_and_tasks[1]:
        task_inputs = {"domain": domain_and_tasks[0], "task": task_name}
        full_name = domain_and_tasks[0] + "-" + task_name
        # The tasks of the experiment use the class whose physics can be changed.
        if full_name in ALTERED_TASKS:
            DMC_ENTRY_POINTS.append([dmc_env_id(domain_and_tasks[0], task_name), "envs.dmc.worlds:make_world_env",
                                     task_inputs])
            # Their randomized training worlds.
            DMC_ENTRY_POINTS.append(["DMCWM-" + full_name + "-Random-v0", "envs.dmc.worlds:make_random_env", task_inputs])
            # Their altered worlds.
            for change_name in ALTERED_CHANGES[full_name]:
                altered_id = "DMCWM-" + full_name + "-" + change_name + "-v0"
                ALTERED_DMC_ENV_IDS.append(altered_id)
                DMC_ENTRY_POINTS.append([altered_id, "envs.dmc.worlds:make_world_env",
                                         {"domain": domain_and_tasks[0], "task": task_name, "change_name": change_name}])
        else:
            DMC_ENTRY_POINTS.append([dmc_env_id(domain_and_tasks[0], task_name), "envs.dmc.base:make_dmc_env",
                                     task_inputs])
# Register them all.
for dmc_entry in DMC_ENTRY_POINTS:
    ALL_DMC_ENV_IDS.append(dmc_entry[0])
    if dmc_entry[0] not in gymnasium.registry:
        gymnasium.register(id=dmc_entry[0], entry_point=dmc_entry[1], kwargs=dmc_entry[2], disable_env_checker=True)
