# What this file is for:
#   The training worlds, ReacherEasyWM-Random-v0: new motor strength, joint damping and friction at every reset.
# Which official file it ports:
#   Port of our own prototype file neotm.py (not part of this repository) (randomise_physics). It builds on envs/reacher_easy/base.py.
# Which scripts use it:
#   envs/__init__.py registers it. scripts/01_collect.py collects the training data in it.

# numpy handles arrays of numbers.
import numpy as np

# The environment this file builds on.
from envs.reacher_easy.base import ReacherEasyEnv, NUM_MOTORS

# neotm.py, randomise_physics — the ranges of the randomized physics.
STRENGTH_LOW = 0.3
STRENGTH_HIGH = 1.3
DAMPING_LOW = 0.5
DAMPING_HIGH = 2.0
FRICTION_LOW = 0.5
FRICTION_HIGH = 1.5


# What it is:
#   ReacherEasyEnv whose world is drawn again at every reset.
class ReacherEasyRandomEnv(ReacherEasyEnv):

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
        self.use_min_damping = True
        self.world_name = "random"
        self.write_physics()
        # Start the episode in this world.
        return super().reset(seed=seed, options=options)


# What it does:
#   Builds the randomized worlds. gymnasium.make("ReacherEasyWM-Random-v0") calls this function.
# Inputs:
#   full_episode: bool.   render_mode: string.
# Returns:
#   A ReacherEasyRandomEnv.
def make_random_env(full_episode=False, render_mode="rgb_array"):
    return ReacherEasyRandomEnv(full_episode=full_episode, render_mode=render_mode)
