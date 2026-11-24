# What this file is for:
#   Unit test of the MuJoCo pixel environments: every ID resets and steps, every altered world reaches the physics,
#   and a change in the middle of an episode takes effect from that step on.
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly: python tests/test_mujoco_envs.py   (it also works with pytest).

# importlib loads each environment folder's own module by name.
import importlib
# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "tests").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import envs" works from any folder.
sys.path.insert(0, PROJECT_ROOT)

# numpy handles arrays of numbers.
import numpy as np
# pytest skips this file if dm_control is not installed.
import pytest
# gymnasium creates the environments.
import gymnasium
# Importing envs registers every environment ID (and must come before dm_control is loaded).
import envs

# Without dm_control these tests cannot run.
pytest.importorskip("dm_control")


# What it does:
#   Drives an environment with fixed random actions and gives back the final physics state.
# Inputs:
#   env_id: string.   seed: integer.   num_steps: integer.   change: None or (step, change name, changed module).
#   action_order: None or a list, the order in which the action numbers are sent.
# Returns:
#   state: float array, the final true state.   frame: the last frame.   world: the world dictionary.
def drive(env_id, seed, num_steps, change=None, action_order=None):
    env = gymnasium.make(env_id)
    env.reset(seed=seed)
    random_generator = np.random.default_rng(123)
    for step_index in range(num_steps):
        if change is not None and step_index == change[0]:
            change[2].apply_change_to_env(env, change[1])
        action = random_generator.uniform(-1.0, 1.0, env.action_space.shape[0]).astype(np.float32)
        if action_order is not None:
            action = action[action_order]
        frame, reward, terminated, truncated, info = env.step(action)
    env.close()
    return info["true_state"], frame, info["world"]


# What it does:
#   Checks that the names written in envs/__init__.py are the changes of each folder, and the motors match.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_names_match_the_folders():
    for row in envs.MUJOCO_ENVIRONMENTS:
        changed = importlib.import_module("envs." + row[0] + ".changed")
        base = importlib.import_module("envs." + row[0] + ".base")
        assert list(changed.CHANGES.keys()) == row[2]
        env = gymnasium.make(row[1] + "-v0")
        assert env.unwrapped.inner_env.action_spec().shape == (base.NUM_MOTORS,)
        # Motor j must drive degree of freedom FIRST_JOINT + j.
        model = env.unwrapped.inner_env.physics.model
        for motor in range(base.NUM_MOTORS):
            joint = model.actuator_trnid[motor, 0]
            assert model.jnt_dofadr[joint] == base.FIRST_JOINT + motor, (row[0], motor)
        env.close()


# What it does:
#   Checks that every environment resets, steps and draws a frame that is not blank.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_every_env_resets_and_steps():
    for env_id in envs.ALL_MUJOCO_ENV_IDS:
        env = gymnasium.make(env_id, full_episode=False)
        observation, info = env.reset(seed=0)
        assert observation.shape == (64, 64, 3) and observation.dtype == np.uint8
        assert observation.std() > 1.0, env_id
        for step_index in range(3):
            observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(reward) and np.all(np.isfinite(info["true_state"]))
        assert "name" in info["world"]
        env.close()
        print("ok: resets and steps:", env_id)


# What it does:
#   Checks that an episode has exactly 500 actions and the same seed repeats it.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_episode_length_and_seed():
    for row in envs.MUJOCO_ENVIRONMENTS:
        env = gymnasium.make(row[1] + "-v0")
        env.reset(seed=0)
        num_steps = 0
        finished = False
        while not finished:
            frame, reward, terminated, truncated, info = env.step(env.action_space.sample())
            num_steps = num_steps + 1
            finished = terminated or truncated
        env.close()
        assert num_steps == 500 and not terminated, (row[0], num_steps)
        for env_id in [row[1] + "-v0", row[1] + "-Random-v0"]:
            state_a, frame_a, world_a = drive(env_id, 1, 20)
            state_b, frame_b, world_b = drive(env_id, 1, 20)
            state_c, frame_c, world_c = drive(env_id, 2, 20)
            assert np.array_equal(state_a, state_b) and np.array_equal(frame_a, frame_b)
            assert not np.array_equal(state_a, state_c)


# What it does:
#   Checks that every altered world reaches the physics, also after a reset, and moves the robot differently.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_altered_worlds_reach_the_physics():
    for row in envs.MUJOCO_ENVIRONMENTS:
        changes = importlib.import_module("envs." + row[0] + ".changed").CHANGES
        standard = gymnasium.make(row[1] + "-v0")
        standard_gear = standard.unwrapped.inner_env.physics.model.actuator_gear[:, 0].copy()
        standard.close()
        standard_state, frame, world = drive(row[1] + "-v0", 0, 60)
        for change_name in changes:
            env = gymnasium.make(row[1] + "-" + change_name + "-v0")
            env.reset(seed=0)
            gear = env.unwrapped.inner_env.physics.model.actuator_gear[:, 0].copy()
            env.close()
            expected = standard_gear.copy()
            if "motor_strength" in changes[change_name]:
                for motor in changes[change_name]["motor_strength"]:
                    expected[motor] = expected[motor] * changes[change_name]["motor_strength"][motor]
            assert np.allclose(gear, expected), (row[0], change_name)
            state, frame, world = drive(row[1] + "-" + change_name + "-v0", 0, 60)
            assert not np.allclose(state, standard_state), (row[0], change_name)
            assert world["name"] == change_name
            # Switching a fresh episode at step 0 must equal the altered environment itself. (Not for friction and
            # damping: they already act while the robot settles on the ground at the start of an episode.)
            if "motor_strength" in changes[change_name] or "swap" in changes[change_name]:
                module = importlib.import_module("envs." + row[0] + ".changed")
                switched, frame, world = drive(row[1] + "-v0", 0, 60, change=(0, change_name, module))
                assert np.array_equal(switched, state), (row[0], change_name)
            print("ok: altered world:", row[0], change_name)


# What it does:
#   Checks that crossing two motors is the same as crossing their commands.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_swap_equals_crossed_commands():
    for row in envs.MUJOCO_ENVIRONMENTS:
        module = importlib.import_module("envs." + row[0] + ".changed")
        base = importlib.import_module("envs." + row[0] + ".base")
        for change_name in module.CHANGES:
            if "swap" in module.CHANGES[change_name]:
                swap = module.CHANGES[change_name]["swap"]
                order = list(range(base.NUM_MOTORS))
                for pair_start in range(0, len(swap), 2):
                    order[swap[pair_start]] = swap[pair_start + 1]
                    order[swap[pair_start + 1]] = swap[pair_start]
                swapped, frame, world = drive(row[1] + "-" + change_name + "-v0", 0, 30)
                crossed, frame, world = drive(row[1] + "-v0", 0, 30, action_order=order)
                assert np.array_equal(swapped, crossed), row[0]


# What it does:
#   Checks that a change in the middle of an episode takes effect from that step on and not before, and that writing
#   the standard physics again changes nothing.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_change_in_the_middle_of_an_episode():
    for row in envs.MUJOCO_ENVIRONMENTS:
        module = importlib.import_module("envs." + row[0] + ".changed")
        untouched, frame, world = drive(row[1] + "-v0", 0, 30)
        before, frame, world = drive(row[1] + "-v0", 0, 30, change=(30, "Disable0", module))
        assert np.array_equal(untouched, before), row[0]
        changed, frame, world = drive(row[1] + "-v0", 0, 30, change=(10, "Disable0", module))
        assert not np.allclose(untouched, changed), row[0]
        env = gymnasium.make(row[1] + "-v0")
        env.reset(seed=0)
        random_generator = np.random.default_rng(123)
        for step_index in range(30):
            if step_index == 10:
                env.unwrapped.set_world("standard")
            action = random_generator.uniform(-1.0, 1.0, env.action_space.shape[0]).astype(np.float32)
            frame, reward, terminated, truncated, info = env.step(action)
        env.close()
        assert np.array_equal(untouched, info["true_state"]), row[0]


# What it does:
#   Checks the randomized worlds: values inside the ranges, and new ones at every reset.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_random_worlds():
    for row in envs.MUJOCO_ENVIRONMENTS:
        env = gymnasium.make(row[1] + "-Random-v0")
        observation, first = env.reset(seed=0)
        observation, second = env.reset()
        for info in [first, second]:
            assert np.all(info["world"]["motor_strength"] >= 0.3) and np.all(info["world"]["motor_strength"] <= 1.3)
            assert np.all(info["world"]["damping_scale"] >= 0.5) and np.all(info["world"]["damping_scale"] <= 2.0)
            assert 0.5 <= info["world"]["friction_scale"] <= 1.5
        assert not np.array_equal(first["world_vector"], second["world_vector"])
        env.close()


# Run every test when this file is run directly.
if __name__ == "__main__":
    test_names_match_the_folders()
    test_every_env_resets_and_steps()
    test_episode_length_and_seed()
    test_altered_worlds_reach_the_physics()
    test_swap_equals_crossed_commands()
    test_change_in_the_middle_of_an_episode()
    test_random_worlds()
    print("DONE: all MuJoCo environment tests passed")
