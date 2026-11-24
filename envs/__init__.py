# What this file is for:
#   Registers every environment ID with Gymnasium, so that gymnasium.make("CarRacingWM-v0") works.
#   Importing the package "envs" runs this file once.
# Which official file it ports:
#   None (the official code builds its env with make_env in env.py lines 29-42).
# Which scripts use it:
#   Every script and test that creates an environment starts with "import envs".

# os lets us set environment variables.
import os
# gymnasium holds the registry of environment IDs.
import gymnasium

# Tell SDL (used by pygame inside CarRacing) to draw without a screen, for headless runs.
# setdefault keeps the user's own value if SDL_VIDEODRIVER is already set.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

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
