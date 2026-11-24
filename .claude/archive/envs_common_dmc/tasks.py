# What this file is for:
#   The list of every task of the DeepMind Control Suite (dm_control.suite): 19 domains and 51 tasks.
#   The list is written out here, so "import envs" can register the IDs without loading MuJoCo.
#   tests/test_dmc_envs.py checks that it matches the installed dm_control.
#   It also lists the five tasks of the experiment and their altered worlds.
# Which official file it ports:
#   None (the names come from dm_control.suite.ALL_TASKS).
# Which scripts use it:
#   envs/__init__.py (registration), envs/dmc/worlds.py and tests/test_dmc_envs.py.

# Every domain and its tasks, in the order of the suite.
DMC_TASKS = [
    ["acrobot", ["swingup", "swingup_sparse"]],
    ["ball_in_cup", ["catch"]],
    ["cartpole", ["balance", "balance_sparse", "swingup", "swingup_sparse", "two_poles", "three_poles"]],
    ["cheetah", ["run"]],
    ["dog", ["stand", "walk", "trot", "run", "fetch"]],
    ["finger", ["spin", "turn_easy", "turn_hard"]],
    ["fish", ["upright", "swim"]],
    ["hopper", ["stand", "hop"]],
    ["humanoid", ["stand", "walk", "run", "run_pure_state"]],
    ["humanoid_CMU", ["stand", "walk", "run"]],
    ["lqr", ["lqr_2_1", "lqr_6_2"]],
    ["manipulator", ["bring_ball", "bring_peg", "insert_ball", "insert_peg"]],
    ["pendulum", ["swingup"]],
    ["point_mass", ["easy", "hard"]],
    ["quadruped", ["walk", "run", "escape", "fetch"]],
    ["reacher", ["easy", "hard"]],
    ["stacker", ["stack_2", "stack_4"]],
    ["swimmer", ["swimmer6", "swimmer15"]],
    ["walker", ["stand", "walk", "run"]],
]


# What it does:
#   Builds the environment ID of one task.
# Inputs:
#   domain: string, for example "cheetah".   task: string, for example "run".
# Returns:
#   env_id: string, for example "DMCWM-cheetah-run-v0".
def dmc_env_id(domain, task):
    return "DMCWM-" + domain + "-" + task + "-v0"


# The five tasks of the experiment, the only ones with randomized and altered worlds. "first_joint" is the first
# motor-driven degree of freedom (before it come those of the whole body) and "num_joints" is how many there are.
ALTERED_TASKS = {
    "cheetah-run": {"first_joint": 3, "num_joints": 6},
    "walker-walk": {"first_joint": 3, "num_joints": 6},
    "hopper-stand": {"first_joint": 3, "num_joints": 4},
    "finger-spin": {"first_joint": 0, "num_joints": 2},
    "reacher-easy": {"first_joint": 0, "num_joints": 2},
}

# The altered worlds of each task. Every task has one change per kind of repair:
#   disable (strength 0)   -> unlink the action,
#   weak50 (strength 0.5)  -> change a setting,
#   swap                   -> re-link two actions,
#   flip (strength -1)     -> a new rule,
#   low_friction / high_damping -> change the background setting.
# "strength" lists motors and the number their strength is multiplied with; "swap" lists two motors.
# The cheetah also has every change of .claude/neotm.py. The reacher touches nothing, so friction cannot change it;
# its background change is the damping of its joints.
ALTERED_CHANGES = {
    "cheetah-run": {
        "disable_0": {"strength": {0: 0.0}},
        "disable_1": {"strength": {1: 0.0}},
        "disable_2": {"strength": {2: 0.0}},
        "disable_3": {"strength": {3: 0.0}},
        "disable_4": {"strength": {4: 0.0}},
        "disable_5": {"strength": {5: 0.0}},
        "weak50_3": {"strength": {3: 0.5}},
        "swap_0_3": {"swap": [0, 3]},
        "flip_0": {"strength": {0: -1.0}},
        "low_friction": {"friction": 0.3},
    },
    "walker-walk": {
        "disable_0": {"strength": {0: 0.0}},
        "weak50_3": {"strength": {3: 0.5}},
        "swap_0_3": {"swap": [0, 3]},
        "flip_0": {"strength": {0: -1.0}},
        "low_friction": {"friction": 0.3},
    },
    "hopper-stand": {
        "disable_0": {"strength": {0: 0.0}},
        "weak50_2": {"strength": {2: 0.5}},
        "swap_0_2": {"swap": [0, 2]},
        "flip_0": {"strength": {0: -1.0}},
        "low_friction": {"friction": 0.3},
    },
    "finger-spin": {
        "disable_0": {"strength": {0: 0.0}},
        "weak50_1": {"strength": {1: 0.5}},
        "swap_0_1": {"swap": [0, 1]},
        "flip_0": {"strength": {0: -1.0}},
        "low_friction": {"friction": 0.3},
    },
    "reacher-easy": {
        "disable_0": {"strength": {0: 0.0}},
        "weak50_1": {"strength": {1: 0.5}},
        "swap_0_1": {"swap": [0, 1]},
        "flip_0": {"strength": {0: -1.0}},
        "high_damping": {"damping": 5.0},
    },
}
