# What this file is for:
#   The DMC pixel tasks of the experiment with changeable physics: the randomized training worlds, and the altered
#   (broken) worlds in which the agents must adapt.
# Which official file it ports:
#   Port of our own .claude/neotm.py (CHANGES, randomise_physics, make_env) from Gymnasium's HalfCheetah-v5 to the
#   DMC tasks. The cheetah has the same six motors in the same order in both.
# Which scripts use it:
#   envs/__init__.py registers the environments. tests/test_dmc_envs.py checks them.

# numpy handles arrays of numbers.
import numpy as np

# The pixel environment this file builds on, and the list of tasks and changes.
from envs.dmc.base import DMCWorldEnv
from envs.dmc.tasks import ALTERED_TASKS, ALTERED_CHANGES

# neotm.py, randomise_physics — the ranges of the randomized physics.
STRENGTH_LOW = 0.3
STRENGTH_HIGH = 1.3
DAMPING_LOW = 0.5
DAMPING_HIGH = 2.0
MIN_DAMPING = 0.1
FRICTION_LOW = 0.5
FRICTION_HIGH = 1.5


# What it is:
#   A pixel task with changeable motor strength (a negative strength reverses the motor), joint damping, friction
#   and motor wiring.
class ChangeableWorldEnv(DMCWorldEnv):

    # What it does:
    #   Creates the task and remembers the standard physics.
    # Inputs:
    #   domain, task: strings.   change_name: string (a key of ALTERED_CHANGES[domain-task]) or None.
    #   The other inputs: see DMCWorldEnv.
    # Returns:
    #   Nothing (it builds the object).
    def __init__(self, domain, task, change_name=None, full_episode=False, render_mode="rgb_array", action_repeat=1):
        super().__init__(domain, task, full_episode=full_episode, render_mode=render_mode, action_repeat=action_repeat)
        # The settings of this task: which degrees of freedom are its motor-driven joints.
        settings = ALTERED_TASKS[domain + "-" + task]
        self.first_joint = settings["first_joint"]
        self.num_joints = settings["num_joints"]
        # Copies of the standard physics, so a change is always relative to them.
        model = self.inner_env.physics.model
        self.standard_gear = np.array(model.actuator_gear)
        self.standard_damping = np.array(model.dof_damping)
        self.standard_friction = np.array(model.geom_friction)
        # Start with the standard world.
        self.motor_strength = np.ones(self.action_size)
        self.damping_scale = np.ones(self.num_joints)
        self.friction_scale = 1.0
        # Randomized worlds raise very small damping to MIN_DAMPING before scaling it; the other worlds do not.
        self.use_min_damping = False
        # Which command each motor receives: normally [0, 1, 2, ...].
        self.motor_order = np.arange(self.action_size)
        # Apply the change, if there is one.
        if change_name is not None:
            self.apply_change(change_name)

    # What it does:
    #   Writes the settings into the simulator. Takes effect at once, also in the middle of an episode.
    #   Only the motor-driven joints' damping is written, because some tasks set other entries themselves.
    # Inputs: none.   Returns: nothing.
    def write_physics(self):
        model = self.inner_env.physics.model
        # Motor strength multiplies the gear of each motor.
        model.actuator_gear[:] = self.standard_gear * self.motor_strength[:, None]
        # Joint damping.
        joints = slice(self.first_joint, self.first_joint + self.num_joints)
        joint_damping = self.standard_damping[joints]
        if self.use_min_damping:
            joint_damping = np.maximum(joint_damping, MIN_DAMPING)
        model.dof_damping[joints] = joint_damping * self.damping_scale
        # Friction: one scale for every shape (column 0 is the sliding friction).
        model.geom_friction[:, 0] = self.standard_friction[:, 0] * self.friction_scale

    # What it does:
    #   Changes the world in place, without resetting the episode.
    # Inputs:
    #   change_name: string, a key of ALTERED_CHANGES for this task.
    # Returns: nothing.
    def apply_change(self, change_name):
        settings = ALTERED_CHANGES[self.domain + "-" + self.task][change_name]
        # Disable (0), weaken (0.5) or reverse (-1) motors.
        if "strength" in settings:
            for motor in settings["strength"]:
                self.motor_strength[motor] = settings["strength"][motor]
        # Cross the commands of two motors.
        if "swap" in settings:
            first = settings["swap"][0]
            second = settings["swap"][1]
            self.motor_order = np.arange(self.action_size)
            self.motor_order[first] = second
            self.motor_order[second] = first
        # Change the physics of the world.
        if "friction" in settings:
            self.friction_scale = settings["friction"]
        if "damping" in settings:
            self.damping_scale = np.ones(self.num_joints) * settings["damping"]
        # Name the world after the change and write the physics.
        self.world_name = change_name
        self.write_physics()

    # What it does:
    #   Describes the current world.
    # Inputs: none.
    # Returns:
    #   world: dictionary.   world_vector: float32 array: the motor strengths, the damping scales, the friction scale
    #   and the motor order, one after the other.
    def describe_world(self):
        world = {"name": self.world_name, "motor_strength": self.motor_strength.copy(),
                 "damping_scale": self.damping_scale.copy(), "friction_scale": float(self.friction_scale),
                 "motor_order": self.motor_order.copy()}
        world_vector = np.concatenate([self.motor_strength, self.damping_scale, [self.friction_scale],
                                       self.motor_order]).astype(np.float32)
        return world, world_vector

    # What it does:
    #   neotm.py, make_env — sends each motor the command its wire carries.
    # Inputs:
    #   action: float array of shape (number of actions,).
    # Returns:
    #   float array of the same shape.
    def apply_world_to_action(self, action):
        return action[self.motor_order]


# What it is:
#   The training worlds: new motor strength, damping and friction at every reset.
class RandomWorldEnv(ChangeableWorldEnv):

    # What it does:
    #   Draws a new world, then starts a new episode.
    # Inputs:
    #   seed: integer or None; the same seed gives the same start AND the same world.   options: not used.
    # Returns:
    #   observation: uint8 array of shape (64, 64, 3).   info: dictionary.
    def reset(self, seed=None, options=None):
        # The random numbers of the world; a given seed starts them again.
        if seed is not None:
            self.world_random = np.random.default_rng(seed)
        elif not hasattr(self, "world_random"):
            self.world_random = np.random.default_rng()
        # neotm.py, randomise_physics — draw the world.
        self.motor_strength = self.world_random.uniform(STRENGTH_LOW, STRENGTH_HIGH, self.action_size)
        self.damping_scale = self.world_random.uniform(DAMPING_LOW, DAMPING_HIGH, self.num_joints)
        self.friction_scale = float(self.world_random.uniform(FRICTION_LOW, FRICTION_HIGH))
        self.use_min_damping = True
        self.world_name = "random"
        self.write_physics()
        # Start the episode in this world.
        return super().reset(seed=seed, options=options)


# What it does:
#   Builds the standard or an altered world. gymnasium.make("DMCWM-cheetah-run-swap_0_3-v0") calls it.
# Inputs: see ChangeableWorldEnv.
# Returns:
#   A ChangeableWorldEnv.
def make_world_env(domain, task, change_name=None, full_episode=False, render_mode="rgb_array", action_repeat=1):
    return ChangeableWorldEnv(domain, task, change_name=change_name, full_episode=full_episode,
                              render_mode=render_mode, action_repeat=action_repeat)


# What it does:
#   Builds the randomized training worlds. gymnasium.make("DMCWM-cheetah-run-Random-v0") calls it.
# Inputs: see ChangeableWorldEnv.
# Returns:
#   A RandomWorldEnv.
def make_random_env(domain, task, full_episode=False, render_mode="rgb_array", action_repeat=1):
    return RandomWorldEnv(domain, task, full_episode=full_episode, render_mode=render_mode, action_repeat=action_repeat)


# What it does:
#   Switches the world of a RUNNING environment, without resetting the episode.
# Inputs:
#   env: an environment made with gymnasium.make("DMCWM-<domain>-<task>-v0", ...) of an altered task.
#   change_name: string, a key of ALTERED_CHANGES for that task.
# Returns: nothing.
def apply_change_to_env(env, change_name):
    env.unwrapped.apply_change(change_name)
