# What this file is for:
#   Unit test of the environments: every registered ID resets and steps, and every changed env
#   applies its change to the action that reaches car_dynamics.
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly: python tests/test_envs.py   (it also works with pytest).

# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "tests").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import envs" works from any folder.
sys.path.insert(0, PROJECT_ROOT)

# numpy handles arrays of numbers.
import numpy as np
# gymnasium creates the environments.
import gymnasium
# Importing envs registers every environment ID.
import envs


# What it does:
#   Steps an env once with a fixed action and returns what reached car_dynamics.
# Inputs:
#   env_id: string, the registered environment ID.
#   action: float32 array of shape (3,): (steer, gas, brake).
# Returns:
#   applied_action: float32 array of shape (3,), the action passed to the inner CarRacing.
#   wheel_steer: float, the steering target stored on the front wheel by car_dynamics (-steer).
#   wheel_brake: float, the brake value stored on the wheels by car_dynamics.
#   info: the info dictionary of the step.
def step_once(env_id, action):
    # Create the environment.
    env = gymnasium.make(env_id, full_episode=False)
    # Start an episode with a fixed seed.
    env.reset(seed=123)
    # Take one step with the given action.
    observation, reward, terminated, truncated, info = env.step(action)
    # Read the action that our wrapper passed to the inner environment.
    applied_action = info["applied_action"]
    # Read the steering target that car_dynamics stored on the first front wheel.
    wheel_steer = env.unwrapped.car.wheels[0].steer
    # Read the brake value that car_dynamics stored on the first wheel.
    wheel_brake = env.unwrapped.car.wheels[0].brake
    # Close the environment to free its resources.
    env.close()
    # Give the measurements back.
    return applied_action, wheel_steer, wheel_brake, info


# What it does:
#   Checks that every registered ID resets and steps with the right shapes and info entries.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_every_env_resets_and_steps():
    # Go through every registered environment ID.
    for env_id in envs.ALL_ENV_IDS:
        # Create the environment.
        env = gymnasium.make(env_id, full_episode=False)
        # Start an episode; observation has shape (64, 64, 3).
        observation, info = env.reset(seed=0)
        # The first observation must be a 64x64x3 uint8 image.
        assert observation.shape == (64, 64, 3)
        assert observation.dtype == np.uint8
        # A simple action: steer right a little, half gas, no brake. Shape (3,).
        action = np.array([0.2, 0.5, 0.0], dtype=np.float32)
        # Take one step.
        observation, reward, terminated, truncated, info = env.step(action)
        # The next observation must also be a 64x64x3 uint8 image.
        assert observation.shape == (64, 64, 3)
        assert observation.dtype == np.uint8
        # info must hold the true car state with 11 numbers.
        assert info["true_state"].shape == (11,)
        # info must hold the world vector with 5 numbers and the world name.
        assert info["world_vector"].shape == (5,)
        assert "name" in info["world"]
        # Close the environment.
        env.close()
        # Report progress.
        print("ok: resets and steps:", env_id, "world:", info["world"]["name"])


# What it does:
#   Checks that each changed env changes the action that reaches car_dynamics in the right way.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_changed_envs_apply_their_change():
    # The test action: steer 0.3, gas 0.6, brake 0.2. Shape (3,).
    action = np.array([0.3, 0.6, 0.2], dtype=np.float32)
    # Each row: environment ID and the (steer, gas, brake) that must reach car_dynamics.
    expected_rows = [
        ["CarRacingWM-v0", [0.3, 0.6, 0.2]],
        ["CarRacingWM-SwapPedals-v0", [0.3, 0.2, 0.6]],
        ["CarRacingWM-WeakGas-v0", [0.3, 0.3, 0.2]],
        ["CarRacingWM-NoBrake-v0", [0.3, 0.6, 0.0]],
        ["CarRacingWM-NoGas-v0", [0.3, 0.0, 0.2]],
        ["CarRacingWM-FlipSteer-v0", [-0.3, 0.6, 0.2]],
        ["CarRacingWM-WeakSteer-v0", [0.15, 0.6, 0.2]],
        ["CarRacingWM-LowGrip-v0", [0.3, 0.6, 0.2]],
        ["CarRacingWM-SwapPedalsWeakSteer-v0", [0.15, 0.2, 0.6]],
    ]
    # Go through every row.
    for row in expected_rows:
        # The environment ID of this row.
        env_id = row[0]
        # The action that must reach car_dynamics, shape (3,).
        expected_action = np.array(row[1], dtype=np.float32)
        # Step the env once and read what reached car_dynamics.
        applied_action, wheel_steer, wheel_brake, info = step_once(env_id, action)
        # The action passed to the inner CarRacing must be the expected one.
        assert np.allclose(applied_action, expected_action, atol=1e-6), (env_id, applied_action)
        # car_racing.py line 545 calls car.steer(-action[0]), so the wheel stores minus the steering.
        assert abs(wheel_steer - (-expected_action[0])) < 1e-6, (env_id, wheel_steer)
        # car_dynamics.py line 161 stores the brake value on each wheel.
        assert abs(wheel_brake - expected_action[2]) < 1e-6, (env_id, wheel_brake)
        # Report progress.
        print("ok: change applied:", env_id, "applied action:", applied_action)
    # LowGrip must report its friction scale in info["world"].
    applied_action, wheel_steer, wheel_brake, info = step_once("CarRacingWM-LowGrip-v0", action)
    assert info["world"]["friction_scale"] == 0.5


# What it does:
#   Checks that low friction really changes the physics: the same actions give a different car state.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_low_grip_changes_the_physics():
    # A list that will hold the final true state of each of the two envs.
    final_states = []
    # Run the standard env and the low-grip env with the same seed and the same actions.
    for env_id in ["CarRacingWM-v0", "CarRacingWM-LowGrip-v0"]:
        # Create the environment.
        env = gymnasium.make(env_id, full_episode=False)
        # Start an episode with a fixed seed (same track for both).
        env.reset(seed=7)
        # Full gas and a hard right turn, which makes the tyres slip. Shape (3,).
        action = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        # Take 60 steps.
        for step_index in range(60):
            # Step the env with the same action.
            observation, reward, terminated, truncated, info = env.step(action)
        # Remember the final true state, shape (11,).
        final_states.append(info["true_state"])
        # Close the environment.
        env.close()
    # The difference between the two final states.
    state_difference = np.abs(final_states[0] - final_states[1]).max()
    # Report the difference.
    print("ok: low grip changes the state, largest difference:", state_difference)
    # The states must differ clearly.
    assert state_difference > 1e-3


# What it does:
#   Checks the randomized env: worlds are inside their ranges, differ between seeds, repeat for a seed.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_random_env_draws_worlds():
    # Create the randomized environment.
    env = gymnasium.make("CarRacingWM-Random-v0", full_episode=True)
    # Reset with seed 1 and read the world vector, shape (5,).
    observation, info = env.reset(seed=1)
    world_seed_1 = info["world_vector"]
    # Reset with seed 2 and read the world vector.
    observation, info = env.reset(seed=2)
    world_seed_2 = info["world_vector"]
    # Reset with seed 1 again and read the world vector.
    observation, info = env.reset(seed=1)
    world_seed_1_again = info["world_vector"]
    # Close the environment.
    env.close()
    # Report the two worlds.
    print("ok: random worlds:", world_seed_1, world_seed_2)
    # The three gains must be inside [0.3, 1.3].
    assert np.all(world_seed_1[0:3] >= 0.3) and np.all(world_seed_1[0:3] <= 1.3)
    # The friction scale must be inside [0.5, 1.5].
    assert world_seed_1[3] >= 0.5 and world_seed_1[3] <= 1.5
    # Different seeds must give different worlds.
    assert not np.allclose(world_seed_1, world_seed_2)
    # The same seed must give the same world.
    assert np.allclose(world_seed_1, world_seed_1_again)


# What it does:
#   Checks that full_episode=True hides termination and that the time limit ends the episode at 1000.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_full_episode_runs_1000_steps():
    # Create the standard env in full-episode mode.
    env = gymnasium.make("CarRacingWM-v0", full_episode=True)
    # Start an episode.
    env.reset(seed=3)
    # Count the steps until the episode ends.
    number_of_steps = 0
    # Keep stepping until the env says the episode is over.
    episode_over = False
    while not episode_over:
        # Do nothing: steer 0, gas 0, brake 0. Shape (3,).
        action = np.zeros(3, dtype=np.float32)
        # Take one step.
        observation, reward, terminated, truncated, info = env.step(action)
        # Count this step.
        number_of_steps = number_of_steps + 1
        # full_episode must never report termination.
        assert terminated is False
        # The episode is over when the time limit truncates it.
        episode_over = truncated
    # Close the environment.
    env.close()
    # Report the length.
    print("ok: full episode length:", number_of_steps)
    # The episode must run exactly 1000 steps.
    assert number_of_steps == 1000


# Run every test when this file is run directly.
if __name__ == "__main__":
    test_every_env_resets_and_steps()
    test_changed_envs_apply_their_change()
    test_low_grip_changes_the_physics()
    test_random_env_draws_worlds()
    test_full_episode_runs_1000_steps()
    print("DONE: all environment tests passed")
