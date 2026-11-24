# What this file is for:
#   The pixel version of any DeepMind Control Suite task: observations are 64x64x3 camera frames, and the
#   true physics state is only in info["true_state"] (for probes and diagnostics).
# Which official file it ports:
#   None (the official World Models code has no DMC tasks). It wraps dm_control.suite.
# Which scripts use it:
#   envs/__init__.py registers it once per task. envs/dmc/worlds.py builds on it.

# gymnasium provides the Env class and the spaces.
import gymnasium
# numpy handles arrays of numbers.
import numpy as np
# suite holds every task of the DeepMind Control Suite.
from dm_control import suite

# The frames are 64 pixels wide and 64 pixels high, like the CarRacing frames.
SCREEN_SIZE = 64
# The camera of each domain: camera 0, except the quadruped, whose camera 0 does not follow the body.
CAMERA_OF_DOMAIN = {"quadruped": 2}


# What it is:
#   A Gymnasium environment around one DeepMind Control Suite task.
#   Observations are 64x64x3 uint8 frames. Actions are in [-1, 1] for every task and are mapped linearly to the
#   task's own action range.
class DMCWorldEnv(gymnasium.Env):

    # The render modes this environment offers.
    metadata = {"render_modes": ["rgb_array"]}

    # What it does:
    #   Creates the inner task.
    # Inputs:
    #   domain, task: strings, for example "cheetah" and "run".
    #   full_episode: bool, accepted so the DMC and CarRacing environments are made the same way. Almost every DMC
    #     task runs its full length anyway; the few that end early still end early, because dm_control cannot
    #     continue after an episode has ended.
    #   render_mode: string, only "rgb_array".
    #   action_repeat: integer, how many physics steps one action lasts (rewards are summed).
    #   world_name: string that names this world; it is put in info["world"]["name"].
    # Returns:
    #   Nothing (it builds the object).
    def __init__(self, domain, task, full_episode=False, render_mode="rgb_array", action_repeat=1,
                 world_name="standard"):
        # Remember the settings.
        self.domain = domain
        self.task = task
        self.full_episode = full_episode
        self.render_mode = render_mode
        self.action_repeat = action_repeat
        self.world_name = world_name
        # Build the task. The fixed seed only matters for tasks that draw their MODEL when they are built (lqr).
        self.inner_env = suite.load(domain, task, task_kwargs={"random": 0})
        # The camera that films this task.
        self.camera_id = 0
        if domain in CAMERA_OF_DOMAIN:
            self.camera_id = CAMERA_OF_DOMAIN[domain]
        # The task's own action range. Both have shape (number of actions,).
        action_spec = self.inner_env.action_spec()
        self.action_low = action_spec.minimum.astype(np.float64)
        self.action_high = action_spec.maximum.astype(np.float64)
        # The lqr tasks have no real limit (+-10 billion); for them an action is passed on as it is, in [-1, 1].
        unlimited = np.abs(self.action_high) > 1e6
        self.action_low[unlimited] = -1.0
        self.action_high[unlimited] = 1.0
        # The number of action dimensions.
        self.action_size = len(self.action_low)
        # The observation and action spaces.
        self.observation_space = gymnasium.spaces.Box(low=0, high=255, shape=(SCREEN_SIZE, SCREEN_SIZE, 3), dtype=np.uint8)
        self.action_space = gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(self.action_size,), dtype=np.float32)
        # The action that last reached the task, shape (number of actions,). Tests read this.
        self.last_applied_action = np.zeros(self.action_size, dtype=np.float32)

    # What it does:
    #   Draws the current frame.
    # Inputs: none.
    # Returns:
    #   uint8 array of shape (64, 64, 3).
    def render(self):
        frame = self.inner_env.physics.render(height=SCREEN_SIZE, width=SCREEN_SIZE, camera_id=self.camera_id)
        # A copy, because the renderer may reuse its buffer.
        return np.array(frame, dtype=np.uint8)

    # What it does:
    #   Describes the current world as a dictionary and as a vector. The standard world has nothing to describe.
    # Inputs: none.
    # Returns:
    #   world: dictionary with the name.   world_vector: float32 array of shape (0,).
    def describe_world(self):
        world = {"name": self.world_name}
        world_vector = np.zeros(0, dtype=np.float32)
        return world, world_vector

    # What it does:
    #   Builds the info dictionary.
    # Inputs:
    #   terminated: bool, the real termination signal of the task.
    # Returns:
    #   info: dictionary with "true_state" (positions, velocities and activations), "world", "world_vector",
    #   "applied_action" and "real_terminated".
    def build_info(self, terminated):
        world, world_vector = self.describe_world()
        info = {}
        info["true_state"] = np.array(self.inner_env.physics.get_state(), dtype=np.float32)
        info["world"] = world
        info["world_vector"] = world_vector
        info["applied_action"] = self.last_applied_action.copy()
        info["real_terminated"] = bool(terminated)
        # Give the info back.
        return info

    # What it does:
    #   Starts a new episode.
    # Inputs:
    #   seed: integer or None; the same seed gives the same start.   options: not used.
    # Returns:
    #   observation: uint8 array of shape (64, 64, 3).   info: dictionary.
    def reset(self, seed=None, options=None):
        # Seed this environment's own random numbers (used by randomized worlds).
        super().reset(seed=seed)
        # Seed the task's random numbers (they draw the start pose).
        if seed is not None:
            self.inner_env.task.random.seed(seed)
        # Start the episode.
        self.inner_env.reset()
        self.last_applied_action = np.zeros(self.action_size, dtype=np.float32)
        # Give the first frame and info back.
        return self.render(), self.build_info(False)

    # What it does:
    #   Applies the world to an action. The standard world changes nothing.
    # Inputs:
    #   action: float array of shape (number of actions,), in [-1, 1].
    # Returns:
    #   the action that reaches the task, still in [-1, 1].
    def apply_world_to_action(self, action):
        return action

    # What it does:
    #   Advances the simulation by one action.
    # Inputs:
    #   action: float array of shape (number of actions,), in [-1, 1].
    # Returns:
    #   observation: uint8 array of shape (64, 64, 3).   reward: float, summed over the repeated steps.
    #   terminated: bool, the task ended early.   truncated: bool, the time limit was reached.   info: dictionary.
    def step(self, action):
        # Keep the action inside [-1, 1], then apply the world (for example crossed motors).
        clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        applied = self.apply_world_to_action(clipped)
        self.last_applied_action = np.asarray(applied, dtype=np.float32)
        # Map [-1, 1] linearly to the task's own range.
        inner_action = self.action_low + (applied + 1.0) * 0.5 * (self.action_high - self.action_low)
        # Repeat the action and add up the rewards; stop if the episode ends.
        reward = 0.0
        terminated = False
        truncated = False
        for repeat_index in range(self.action_repeat):
            time_step = self.inner_env.step(inner_action)
            if time_step.reward is not None:
                reward = reward + float(time_step.reward)
            if time_step.last():
                # A discount of 0 means the task itself ended; otherwise the time limit was reached.
                terminated = bool(time_step.discount == 0.0)
                truncated = not terminated
                break
        # Give the results of this step back.
        return self.render(), reward, terminated, truncated, self.build_info(terminated)

    # What it does:
    #   Frees the simulator and its renderer.
    # Inputs: none.   Returns: nothing.
    def close(self):
        self.inner_env.close()


# What it does:
#   Builds one standard task. gymnasium.make("DMCWM-<domain>-<task>-v0") calls this function.
# Inputs:
#   domain, task: strings.   full_episode, render_mode, action_repeat: see DMCWorldEnv.
# Returns:
#   A DMCWorldEnv.
def make_dmc_env(domain, task, full_episode=False, render_mode="rgb_array", action_repeat=1):
    return DMCWorldEnv(domain, task, full_episode=full_episode, render_mode=render_mode, action_repeat=action_repeat)
