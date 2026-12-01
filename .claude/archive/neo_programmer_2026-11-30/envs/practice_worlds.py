# What this file is for:
#   The practice worlds, CheetahRunWM-Practice-v0: like the training worlds (randomized.py) but with wider random
#   physics, and gravity as well: new motor strength, joint damping, friction and gravity at every reset.
#   Both agents practise on episodes from these worlds (World Models trains its network on them; the World Theory Model
#   trains its theory programmer and its rules on them) before either sees a real broken world.
#   No test world is inside these ranges: the test worlds use strength 0, 0.2, -1 or 3 (Weak3's 0.5 is already inside
#   the normal training range), friction 0.3, gravity 3 and damping 20.
# Which official file it ports:
#   None. It builds on envs/cheetah_run/base.py.
# Which scripts use it:
#   envs/__init__.py registers it. scripts/01_collect.py --env-id CheetahRunWM-Practice-v0 collects in it.

# numpy handles arrays of numbers.
import numpy as np

# The environment this file builds on.
from envs.cheetah_run.base import CheetahRunEnv, NUM_MOTORS

# The ranges of the practice physics (wider than the training worlds of randomized.py, all test values outside).
STRENGTH_LOW = 0.3
STRENGTH_HIGH = 1.6
DAMPING_LOW = 0.5
DAMPING_HIGH = 3.0
FRICTION_LOW = 0.45
FRICTION_HIGH = 1.5
GRAVITY_LOW = 0.6
GRAVITY_HIGH = 2.0


# What it is:
#   CheetahRunEnv whose world (including gravity) is drawn again at every reset.
class CheetahRunPracticeEnv(CheetahRunEnv):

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
        # Draw the world and write it into the simulator.
        self.motor_strength = self.world_random.uniform(STRENGTH_LOW, STRENGTH_HIGH, NUM_MOTORS)
        self.damping_scale = self.world_random.uniform(DAMPING_LOW, DAMPING_HIGH, NUM_MOTORS)
        self.friction_scale = float(self.world_random.uniform(FRICTION_LOW, FRICTION_HIGH))
        self.gravity_scale = float(self.world_random.uniform(GRAVITY_LOW, GRAVITY_HIGH))
        self.use_min_damping = True
        self.world_name = "practice"
        self.write_physics()
        # Start the episode in this world.
        return super().reset(seed=seed, options=options)


# What it does:
#   Builds the practice worlds. gymnasium.make("CheetahRunWM-Practice-v0") calls this function.
# Inputs:
#   full_episode: bool.   render_mode: string.
# Returns:
#   A CheetahRunPracticeEnv.
def make_practice_env(full_episode=False, render_mode="rgb_array"):
    return CheetahRunPracticeEnv(full_episode=full_episode, render_mode=render_mode)
