# What this file is for:
#   The training worlds, CarRacingWM-Random-v0: the car gets new random physics at every reset
#   (gas gain, brake gain, steering gain, tyre/road friction).
# Which official file it ports:
#   None (the official World Models code has no randomized car). It builds on envs/carracing/base.py.
# Which scripts use it:
#   envs/__init__.py registers it. scripts/01_collect.py collects the Phase 1 data in it.

# The base environment that applies gains and friction.
from envs.carracing.base import CarRacingWorldEnv

# Lowest and highest value of the gas, brake and steering gains: each gain ~ U(0.3, 1.3).
GAIN_LOW = 0.3
GAIN_HIGH = 1.3
# Lowest and highest value of the friction scale: friction ~ U(0.5, 1.5).
FRICTION_LOW = 0.5
FRICTION_HIGH = 1.5


# What it is:
#   CarRacingWorldEnv whose world is drawn again at every reset.
class CarRacingRandomWorldEnv(CarRacingWorldEnv):

    # What it does:
    #   Draws new gains and friction, then starts a new episode.
    # Inputs:
    #   seed: integer or None; the same seed gives the same track AND the same world.
    #   options: dictionary or None, passed to the inner environment.
    # Returns:
    #   observation: uint8 array of shape (64, 64, 3).
    #   info: dictionary; info["world"] holds the drawn values.
    def reset(self, seed=None, options=None):
        # Seed the inner environment first (this also seeds its random number generator).
        # We ignore this first observation, because the world settings are not drawn yet.
        self.env.reset(seed=seed, options=options)
        # Get the random number generator of the raw CarRacing environment (seeded by the line above).
        random_generator = self.env.unwrapped.np_random
        # Draw the gas gain ~ U(0.3, 1.3).
        self.gas_gain = float(random_generator.uniform(GAIN_LOW, GAIN_HIGH))
        # Draw the brake gain ~ U(0.3, 1.3).
        self.brake_gain = float(random_generator.uniform(GAIN_LOW, GAIN_HIGH))
        # Draw the steering gain ~ U(0.3, 1.3).
        self.steer_gain = float(random_generator.uniform(GAIN_LOW, GAIN_HIGH))
        # Draw the friction scale ~ U(0.5, 1.5).
        self.friction_scale = float(random_generator.uniform(FRICTION_LOW, FRICTION_HIGH))
        # Reset again with the same seed so the track is the one this seed stands for, and let the
        # base class build the observation and the info with the newly drawn world.
        observation, info = super().reset(seed=seed, options=options)
        # Give the first observation and info back.
        return observation, info


# What it does:
#   Builds the randomized env. gymnasium.make("CarRacingWM-Random-v0") calls this function.
# Inputs:
#   full_episode: bool. If True, termination is ignored.
#   render_mode: string or None, passed to CarRacing-v3.
# Returns:
#   A CarRacingRandomWorldEnv.
def make_random_env(full_episode=False, render_mode="rgb_array"):
    # Build the environment; the gains are drawn at the first reset.
    env = CarRacingRandomWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="random")
    # Give the environment back.
    return env
