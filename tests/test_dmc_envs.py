# What this file is for:
#   Unit test of the DMC pixel environments: every task resets and steps, the task list matches dm_control, and
#   every cheetah change reaches the physics.
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly: python tests/test_dmc_envs.py   (it also works with pytest).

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
# Importing envs registers every environment ID.
import envs

# Without dm_control these tests cannot run.
pytest.importorskip("dm_control")


# What it does:
#   Checks that the written-out list of tasks is exactly the installed suite.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_task_list_matches_dm_control():
    from dm_control import suite
    from envs.dmc.tasks import DMC_TASKS
    written = []
    for domain_and_tasks in DMC_TASKS:
        for task in domain_and_tasks[1]:
            written.append((domain_and_tasks[0], task))
    assert sorted(written) == sorted(suite.ALL_TASKS)


# What it does:
#   Checks that every DMC environment resets, steps and draws a frame that is not blank.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_every_dmc_env_resets_and_steps():
    for env_id in envs.ALL_DMC_ENV_IDS:
        env = gymnasium.make(env_id, full_episode=False)
        observation, info = env.reset(seed=0)
        assert observation.shape == (64, 64, 3) and observation.dtype == np.uint8
        # A blank frame would have the same value everywhere.
        assert observation.std() > 1.0, env_id
        for step_index in range(3):
            observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert observation.shape == (64, 64, 3) and observation.dtype == np.uint8
        assert np.isfinite(reward) and np.all(np.isfinite(info["true_state"]))
        assert "name" in info["world"]
        env.close()
        print("ok: resets and steps:", env_id)


# What it does:
#   Drives a task with fixed random actions and gives back the final physics state.
# Inputs:
#   env_id: string.   seed: integer.   num_steps: integer.   change_at: None or (step, change name).
#   action_order: None or a list, the order in which the action numbers are sent.
# Returns:
#   state: float array, the final true state.   frame: the last frame.   world: the world dictionary.
def drive(env_id, seed, num_steps, change_at=None, action_order=None):
    from envs.dmc.worlds import apply_change_to_env
    env = gymnasium.make(env_id)
    env.reset(seed=seed)
    random_generator = np.random.default_rng(123)
    for step_index in range(num_steps):
        if change_at is not None and step_index == change_at[0]:
            apply_change_to_env(env, change_at[1])
        action = random_generator.uniform(-1.0, 1.0, env.action_space.shape[0]).astype(np.float32)
        if action_order is not None:
            action = action[action_order]
        frame, reward, terminated, truncated, info = env.step(action)
    env.close()
    return info["true_state"], frame, info["world"]


# What it does:
#   Checks that the same seed gives exactly the same episode, and another seed a different one.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_seed_repeats_the_episode():
    for env_id in ["DMCWM-cheetah-run-v0", "DMCWM-cheetah-run-Random-v0"]:
        state_a, frame_a, world_a = drive(env_id, 1, 20)
        state_b, frame_b, world_b = drive(env_id, 1, 20)
        state_c, frame_c, world_c = drive(env_id, 2, 20)
        assert np.array_equal(state_a, state_b) and np.array_equal(frame_a, frame_b)
        assert not np.array_equal(state_a, state_c)


# What it does:
#   Checks that every altered world reaches the physics, also after a reset, and moves the robot differently.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_altered_worlds_reach_the_physics():
    from envs.dmc.tasks import ALTERED_CHANGES
    for full_name in ALTERED_CHANGES:
        standard = gymnasium.make("DMCWM-" + full_name + "-v0")
        standard_gear = standard.unwrapped.inner_env.physics.model.actuator_gear[:, 0].copy()
        standard.close()
        standard_state, frame, world = drive("DMCWM-" + full_name + "-v0", 0, 100)
        for change_name in ALTERED_CHANGES[full_name]:
            settings = ALTERED_CHANGES[full_name][change_name]
            env = gymnasium.make("DMCWM-" + full_name + "-" + change_name + "-v0")
            env.reset(seed=0)
            gear = env.unwrapped.inner_env.physics.model.actuator_gear[:, 0].copy()
            env.close()
            # The gear must be exactly the standard one times the listed strengths.
            expected = standard_gear.copy()
            if "strength" in settings:
                for motor in settings["strength"]:
                    expected[motor] = expected[motor] * settings["strength"][motor]
            assert np.allclose(gear, expected), (full_name, change_name)
            # The same commands must now move the robot differently.
            state, frame, world = drive("DMCWM-" + full_name + "-" + change_name + "-v0", 0, 100)
            assert not np.allclose(state, standard_state), (full_name, change_name)
            assert world["name"] == change_name
            print("ok: altered world:", full_name, change_name)


# What it does:
#   Checks that crossing two motors is the same as crossing their commands.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_swap_equals_crossed_commands():
    rows = [["cheetah-run", "swap_0_3", [3, 1, 2, 0, 4, 5]], ["walker-walk", "swap_0_3", [3, 1, 2, 0, 4, 5]],
            ["hopper-stand", "swap_0_2", [2, 1, 0, 3]], ["finger-spin", "swap_0_1", [1, 0]],
            ["reacher-easy", "swap_0_1", [1, 0]]]
    for row in rows:
        swapped, frame, world = drive("DMCWM-" + row[0] + "-" + row[1] + "-v0", 0, 30)
        crossed, frame, world = drive("DMCWM-" + row[0] + "-v0", 0, 30, action_order=row[2])
        assert np.array_equal(swapped, crossed), row[0]


# What it does:
#   Checks that a change in the middle of an episode takes effect from that step on, and not before, and that it is
#   the only thing that changes (some tasks set physics values themselves at the start of an episode).
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_change_in_the_middle_of_an_episode():
    from envs.dmc.tasks import ALTERED_CHANGES
    for full_name in ALTERED_CHANGES:
        env_id = "DMCWM-" + full_name + "-v0"
        untouched, frame, world = drive(env_id, 0, 30)
        before, frame, world = drive(env_id, 0, 30, change_at=(30, "disable_0"))
        assert np.array_equal(untouched, before), full_name
        changed, frame, world = drive(env_id, 0, 30, change_at=(10, "disable_0"))
        assert not np.allclose(untouched, changed), full_name
        # Writing the STANDARD settings in the middle of an episode must change nothing.
        env = gymnasium.make(env_id)
        env.reset(seed=0)
        random_generator = np.random.default_rng(123)
        for step_index in range(30):
            if step_index == 10:
                env.unwrapped.write_physics()
            action = random_generator.uniform(-1.0, 1.0, env.action_space.shape[0]).astype(np.float32)
            frame, reward, terminated, truncated, info = env.step(action)
        env.close()
        assert np.array_equal(untouched, info["true_state"]), full_name


# What it does:
#   Checks the randomized worlds: values inside the ranges, and new ones at every reset.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_random_worlds():
    from envs.dmc.tasks import ALTERED_TASKS
    for full_name in ALTERED_TASKS:
        env = gymnasium.make("DMCWM-" + full_name + "-Random-v0")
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
    test_task_list_matches_dm_control()
    test_every_dmc_env_resets_and_steps()
    test_seed_repeats_the_episode()
    test_altered_worlds_reach_the_physics()
    test_swap_equals_crossed_commands()
    test_change_in_the_middle_of_an_episode()
    test_random_worlds()
    print("DONE: all DMC environment tests passed")
