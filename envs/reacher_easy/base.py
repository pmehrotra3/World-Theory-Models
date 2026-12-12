# What this file is for:
#   Reacher reaching a target (DMC task reacher-easy) from pixels: observations are 64x64x3 camera frames. The motors' strength and wiring, the joint damping
#   and the friction can be changed. With the standard settings it is the normal world, ReacherEasyWM-v0.
# Which official file it ports:
#   None (the official World Models code has no such task). It wraps the task of dm_control.suite. The changeable
#   physics port our own prototype file neotm.py (not part of this repository) (randomise_physics, make_env).
# NOTE: every environment folder is self-contained on purpose. The other MuJoCo environments have their own copies
#   of this file, so a change here must be repeated there by hand.
# Which scripts use it:
#   envs/__init__.py registers it. envs/reacher_easy/randomized.py and envs/reacher_easy/changed.py build on it.

# os reads and sets environment variables.
import os

# With many worker processes, spread the drawing over several GPUs: RENDER_DEVICES="0,1,2" gives each process one of
# these device numbers. This must be set BEFORE dm_control is imported.
if "RENDER_DEVICES" in os.environ:
    render_devices = os.environ["RENDER_DEVICES"].split(",")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = render_devices[os.getpid() % len(render_devices)]

# gymnasium provides the Env class and the spaces.
import gymnasium
# mujoco is the physics engine under dm_control.
import mujoco
# numpy handles arrays of numbers.
import numpy as np
# suite holds the tasks of the DeepMind Control Suite.
from dm_control import suite

# The task.
DOMAIN = "reacher"
TASK = "easy"
# The frames are 64 pixels wide and 64 pixels high, like the CarRacing frames, filmed by this camera.
SCREEN_SIZE = 64
CAMERA_ID = 0
# One action lasts this many physics steps, so an episode of 1000 physics steps has 500 actions.
ACTION_REPEAT = 2
# The motors, in the order of the simulator.
MOTOR_NAMES = ['shoulder', 'wrist']
NUM_MOTORS = 2
# Motor j drives degree of freedom FIRST_JOINT + j.
FIRST_JOINT = 0
# The joint damping of this robot is very small (0.01). The randomized worlds scale the robot's OWN damping, so the
# normal world lies inside the training range. (Raising it to a minimum of 0.1, as neotm.py does for the HalfCheetah,
# would make the training worlds 5 to 20 times stiffer than the normal world.)
MIN_DAMPING = 0.0


# What it is:
#   The pixel environment. Actions are in [-1, 1], one number per motor.
class ReacherEasyEnv(gymnasium.Env):

    # The render modes this environment offers.
    metadata = {"render_modes": ["rgb_array"]}

    # What it does:
    #   Creates the task and remembers the standard physics.
    # Inputs:
    #   full_episode: bool, accepted so every environment is made the same way (this task never ends early).
    #   render_mode: string, only "rgb_array".   world_name: string that names this world.
    #   motor_strength: None or a dictionary {motor: factor}; 0 disables a motor, -1 reverses it.
    #   swap: None or a list of motors whose commands are crossed in pairs: the first two, then the next two, ...
    #   damping_scale: float that multiplies the joint damping.   friction_scale: float that multiplies the friction.
    #   gravity_scale: float that multiplies gravity.
    # Returns:
    #   Nothing (it builds the object).
    def __init__(self, full_episode=False, render_mode="rgb_array", world_name="standard", motor_strength=None,
                 swap=None, damping_scale=1.0, friction_scale=1.0, gravity_scale=1.0):
        # Remember the settings that only describe the environment.
        self.full_episode = full_episode
        self.render_mode = render_mode
        self.world_name = world_name
        # Build the task.
        self.inner_env = suite.load(DOMAIN, TASK, task_kwargs={"random": 0})
        # Copies of the standard physics, so a change is always relative to them.
        model = self.inner_env.physics.model
        self.standard_gear = np.array(model.actuator_gear)
        self.standard_damping = np.array(model.dof_damping)
        self.standard_friction = np.array(model.geom_friction)
        self.standard_gravity = np.array(model.opt.gravity)
        # The standard world: full strength, the joints' own damping, the surfaces' own friction, normal wiring.
        self.motor_strength = np.ones(NUM_MOTORS)
        self.damping_scale = np.ones(NUM_MOTORS)
        self.friction_scale = 1.0
        self.gravity_scale = 1.0
        self.use_min_damping = False
        self.motor_order = np.arange(NUM_MOTORS)
        # Apply the given settings.
        self.set_world(world_name, motor_strength, swap, damping_scale, friction_scale, gravity_scale)
        # The observation and action spaces.
        self.observation_space = gymnasium.spaces.Box(low=0, high=255, shape=(SCREEN_SIZE, SCREEN_SIZE, 3), dtype=np.uint8)
        self.action_space = gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(NUM_MOTORS,), dtype=np.float32)
        # The action that last reached the motors, shape (2,). Tests read this.
        self.last_applied_action = np.zeros(NUM_MOTORS, dtype=np.float32)

    # What it does:
    #   Sets the world. Settings that are not given stay as they are. Takes effect at once, also in an episode.
    # Inputs: see __init__ (damping_scale is one number for all joints; None leaves it as it is).
    # Returns: nothing.
    def set_world(self, world_name, motor_strength=None, swap=None, damping_scale=None, friction_scale=None,
                  gravity_scale=None):
        self.world_name = world_name
        # Disable, weaken or reverse motors.
        if motor_strength is not None:
            for motor in motor_strength:
                self.motor_strength[motor] = motor_strength[motor]
        # neotm.py, make_env — cross the commands of motors, two at a time.
        if swap is not None:
            self.motor_order = np.arange(NUM_MOTORS)
            for pair_start in range(0, len(swap), 2):
                first = swap[pair_start]
                second = swap[pair_start + 1]
                self.motor_order[first] = second
                self.motor_order[second] = first
        if damping_scale is not None:
            self.damping_scale = np.ones(NUM_MOTORS) * damping_scale
        if friction_scale is not None:
            self.friction_scale = friction_scale
        if gravity_scale is not None:
            self.gravity_scale = gravity_scale
        self.write_physics()
        # dm_control computes the quantities that depend on the position (motor leverage, contacts) at the END of each
        # step, for the next one. Compute them again now, so the change already counts for the very next step.
        # (This does not move the robot.)
        mujoco.mj_step1(self.inner_env.physics.model.ptr, self.inner_env.physics.data.ptr)

    # What it does:
    #   Writes the settings into the simulator. Only the damping of the motor-driven joints is written, because the
    #   task may set other entries itself at the start of an episode.
    # Inputs: none.   Returns: nothing.
    def write_physics(self):
        model = self.inner_env.physics.model
        # neotm.py, randomise_physics — motor strength multiplies the gear of each motor.
        model.actuator_gear[:] = self.standard_gear * self.motor_strength[:, None]
        # neotm.py, randomise_physics — joint damping.
        joints = slice(FIRST_JOINT, FIRST_JOINT + NUM_MOTORS)
        joint_damping = self.standard_damping[joints]
        if self.use_min_damping:
            joint_damping = np.maximum(joint_damping, MIN_DAMPING)
        model.dof_damping[joints] = joint_damping * self.damping_scale
        # neotm.py, randomise_physics — one friction scale for every shape (column 0 is the sliding friction).
        model.geom_friction[:, 0] = self.standard_friction[:, 0] * self.friction_scale
        # Gravity.
        model.opt.gravity[:] = self.standard_gravity * self.gravity_scale

    # What it does:
    #   Describes the current world as a dictionary and as a vector.
    # Inputs: none.
    # Returns:
    #   world: dictionary.   world_vector: float32 array of shape (7,): strengths, damping scales, friction scale and
    #   motor order, one after the other.
    def describe_world(self):
        world = {"name": self.world_name, "motor_strength": self.motor_strength.copy(),
                 "damping_scale": self.damping_scale.copy(), "friction_scale": float(self.friction_scale),
                 "motor_order": self.motor_order.copy()}
        world_vector = np.concatenate([self.motor_strength, self.damping_scale, [self.friction_scale],
                                       self.motor_order]).astype(np.float32)
        return world, world_vector

    # What it does:
    #   Draws the current frame.
    # Inputs: none.
    # Returns:
    #   uint8 array of shape (64, 64, 3).
    def render(self):
        frame = self.inner_env.physics.render(height=SCREEN_SIZE, width=SCREEN_SIZE, camera_id=CAMERA_ID)
        # A copy, because the renderer may reuse its buffer.
        return np.array(frame, dtype=np.uint8)

    # What it does:
    #   Builds the info dictionary.
    # Inputs:
    #   terminated: bool, the real termination signal of the task.
    # Returns:
    #   info: dictionary with "true_state" (positions and velocities), "world", "world_vector", "applied_action" and
    #   "real_terminated".
    def build_info(self, terminated):
        world, world_vector = self.describe_world()
        info = {}
        info["true_state"] = np.array(self.inner_env.physics.get_state(), dtype=np.float32)
        info["world"] = world
        info["world_vector"] = world_vector
        info["applied_action"] = self.last_applied_action.copy()
        info["real_terminated"] = bool(terminated)
        return info

    # What it does:
    #   Starts a new episode.
    # Inputs:
    #   seed: integer or None; the same seed gives the same start.   options: not used.
    # Returns:
    #   observation: uint8 array of shape (64, 64, 3).   info: dictionary.
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Seed the task's random numbers (they draw the start pose).
        if seed is not None:
            self.inner_env.task.random.seed(seed)
        self.inner_env.reset()
        self.last_applied_action = np.zeros(NUM_MOTORS, dtype=np.float32)
        return self.render(), self.build_info(False)

    # What it does:
    #   Advances the simulation by one action.
    # Inputs:
    #   action: float array of shape (2,), in [-1, 1].
    # Returns:
    #   observation: uint8 array of shape (64, 64, 3).   reward: float, summed over the repeated physics steps.
    #   terminated: bool, the task ended early.   truncated: bool, the time limit was reached.   info: dictionary.
    def step(self, action):
        # Keep the action inside [-1, 1]. neotm.py, make_env — each motor receives the command its wire carries.
        clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        applied = clipped[self.motor_order]
        self.last_applied_action = np.asarray(applied, dtype=np.float32)
        # Repeat the action and add up the rewards; stop if the episode ends.
        reward = 0.0
        terminated = False
        truncated = False
        for repeat_index in range(ACTION_REPEAT):
            time_step = self.inner_env.step(applied)
            reward = reward + float(time_step.reward)
            if time_step.last():
                # A discount of 0 means the task itself ended; otherwise the time limit was reached.
                terminated = bool(time_step.discount == 0.0)
                truncated = not terminated
                break
        return self.render(), reward, terminated, truncated, self.build_info(terminated)

    # What it does:
    #   Frees the simulator and its renderer.
    # Inputs: none.   Returns: nothing.
    def close(self):
        self.inner_env.close()


# What it does:
#   Builds the normal world, ReacherEasyWM-v0. gymnasium.make("ReacherEasyWM-v0") calls this function.
# Inputs:
#   full_episode: bool.   render_mode: string.
# Returns:
#   A ReacherEasyEnv.
def make_standard_env(full_episode=False, render_mode="rgb_array"):
    return ReacherEasyEnv(full_episode=full_episode, render_mode=render_mode)
