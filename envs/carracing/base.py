# What this file is for:
#   The CarRacing environment used by World Models and by the World Theory Model.
#   It wraps Gymnasium's CarRacing-v3, returns 64x64x3 frames, and lets us change the car:
#   gas gain, brake gain, steering gain, tyre/road friction, and swapping the gas and brake pedals.
#   With every gain equal to 1 it is the standard car: CarRacingWM-v0.
# Which official file it ports:
#   Port of WorldModelsExperiments/carracing/env.py (class CarRacingWrapper, lines 17-27).
# Which scripts use it:
#   envs/__init__.py registers it. envs/carracing/randomized.py and envs/carracing/changed.py build on it.
#   Every script that calls gymnasium.make("CarRacingWM-...") uses it.

# gymnasium provides the CarRacing-v3 environment and the Wrapper class.
import gymnasium
# numpy handles arrays of numbers.
import numpy as np
# car_dynamics holds the constant FRICTION_LIMIT that sets the tyre/road friction.
from gymnasium.envs.box2d import car_dynamics

# Our frame processing (crop the dashboard, resize to 64x64).
from envs.carracing.preprocess import process_frame

# The tyre/road friction constant of the standard car (car_dynamics.py line 29). We never change this copy.
STANDARD_FRICTION_LIMIT = car_dynamics.FRICTION_LIMIT

# The names of the numbers in info["true_state"], in order. true_state has shape (11,).
TRUE_STATE_NAMES = [
    "hull_x",
    "hull_y",
    "hull_angle",
    "velocity_x",
    "velocity_y",
    "angular_velocity",
    "speed",
    "wheel_0_angular_velocity",
    "wheel_1_angular_velocity",
    "wheel_2_angular_velocity",
    "wheel_3_angular_velocity",
]

# The names of the numbers in info["world_vector"], in order. world_vector has shape (5,).
WORLD_VECTOR_NAMES = ["gas_gain", "brake_gain", "steer_gain", "friction_scale", "swap_pedals"]


# What it is:
#   A Gymnasium wrapper around CarRacing-v3 (continuous actions).
#   Observations are 64x64x3 uint8 frames. Actions are (steer, gas, brake).
#   The "world" (gains, friction, pedal swap) is applied to the action before it reaches car_dynamics.
class CarRacingWorldEnv(gymnasium.Wrapper):

    # What it does:
    #   Creates the inner CarRacing-v3 environment and stores the world settings.
    # Inputs:
    #   full_episode: bool. If True, termination is ignored, so data episodes always run 1000 steps.
    #   render_mode: string or None, passed to CarRacing-v3 ("rgb_array" for headless runs).
    #   world_name: string that names this world; it is put in info["world"]["name"].
    #   gas_gain, brake_gain, steer_gain: floats that multiply gas, brake and steering.
    #   steer_offset, gas_offset: floats ADDED after the gain (then clipped to the command range): with a gain of 0 and
    #   an offset of 1 the car steers full right, or accelerates, whatever the command says.
    #   friction_scale: float that multiplies the tyre/road friction limit.
    #   swap_pedals: bool. If True, the gas command drives the brake and the brake command drives the gas.
    # Returns:
    #   Nothing (it builds the object).
    def __init__(self, full_episode=False, render_mode="rgb_array", world_name="standard",
                 gas_gain=1.0, brake_gain=1.0, steer_gain=1.0, friction_scale=1.0, swap_pedals=False,
                 steer_offset=0.0, gas_offset=0.0):
        # Build the Gymnasium CarRacing-v3 environment with continuous actions (steer, gas, brake).
        # gymnasium.make also adds a time limit of 1000 steps (set by Gymnasium for CarRacing-v3).
        # disable_env_checker=True stops Gymnasium's warnings about actions scaled outside the usual range.
        inner_env = gymnasium.make("CarRacing-v3", continuous=True, render_mode=render_mode, disable_env_checker=True)
        # Let the Wrapper class store the inner environment as self.env.
        super().__init__(inner_env)
        # Official: env.py lines 20, 25-27 — with full_episode the "done" signal is always False.
        self.full_episode = full_episode
        # Remember the name of this world.
        self.world_name = world_name
        # Remember the gain that multiplies the gas command.
        self.gas_gain = gas_gain
        # Remember the gain that multiplies the brake command.
        self.brake_gain = brake_gain
        # Remember the gain that multiplies the steering command.
        self.steer_gain = steer_gain
        # Remember the factor that multiplies the tyre/road friction limit.
        self.friction_scale = friction_scale
        # Remember whether the gas and brake pedals are swapped.
        self.swap_pedals = swap_pedals
        # The offsets added to the steering and the gas after their gains.
        self.steer_offset = steer_offset
        self.gas_offset = gas_offset
        # Official: env.py line 21 — observations are 64x64x3 images with values 0..255.
        self.observation_space = gymnasium.spaces.Box(low=0, high=255, shape=(64, 64, 3), dtype=np.uint8)
        # The action that last reached the inner environment, shape (3,). Tests read this.
        self.last_applied_action = np.zeros(3, dtype=np.float32)

    # What it does:
    #   Describes the current world as a dictionary and as a vector.
    # Inputs:
    #   None (it reads the settings stored in the object).
    # Returns:
    #   world: dictionary with the name and each setting.
    #   world_vector: float32 array of shape (5,), ordered as WORLD_VECTOR_NAMES.
    def describe_world(self):
        # Start an empty dictionary for the world settings.
        world = {}
        # Store the name of the world (for example "SwapPedals").
        world["name"] = self.world_name
        # Store the gas gain.
        world["gas_gain"] = float(self.gas_gain)
        # Store the brake gain.
        world["brake_gain"] = float(self.brake_gain)
        # Store the steering gain.
        world["steer_gain"] = float(self.steer_gain)
        # Store the friction scale.
        world["friction_scale"] = float(self.friction_scale)
        # Store whether the pedals are swapped.
        world["swap_pedals"] = bool(self.swap_pedals)
        world["steer_offset"] = float(self.steer_offset)
        world["gas_offset"] = float(self.gas_offset)
        # Put the same numbers in a list, in the order of WORLD_VECTOR_NAMES.
        world_numbers = [self.gas_gain, self.brake_gain, self.steer_gain, self.friction_scale, float(self.swap_pedals)]
        # Turn the list into a float32 array of shape (5,).
        world_vector = np.array(world_numbers, dtype=np.float32)
        # Give both descriptions back.
        return world, world_vector

    # What it does:
    #   Reads the true physical state of the car from the Box2D simulation (for probes and diagnostics).
    # Inputs:
    #   None (it reads the car inside the inner environment).
    # Returns:
    #   float32 array of shape (11,), ordered as TRUE_STATE_NAMES.
    def read_true_state(self):
        # Get the car object from the raw CarRacing environment.
        car = self.env.unwrapped.car
        # Read the position of the car body (hull): two numbers x and y.
        hull_position = car.hull.position
        # Read the linear velocity of the car body: two numbers vx and vy.
        hull_velocity = car.hull.linearVelocity
        # The speed is the length of the velocity vector.
        speed = np.sqrt(hull_velocity[0] ** 2 + hull_velocity[1] ** 2)
        # Start the list of state numbers with position, heading angle and velocity.
        state_numbers = [hull_position[0], hull_position[1], car.hull.angle, hull_velocity[0], hull_velocity[1]]
        # Add how fast the car body is turning.
        state_numbers.append(car.hull.angularVelocity)
        # Add the speed.
        state_numbers.append(speed)
        # Go through the four wheels.
        for wheel in car.wheels:
            # Add how fast this wheel is spinning.
            state_numbers.append(wheel.omega)
        # Turn the list into a float32 array of shape (11,).
        true_state = np.array(state_numbers, dtype=np.float32)
        # Give the state back.
        return true_state

    # What it does:
    #   Fills the info dictionary with the true car state, the world, and the raw frame.
    # Inputs:
    #   info: the dictionary returned by the inner environment.
    #   raw_frame: uint8 array of shape (96, 96, 3), the unprocessed frame.
    # Returns:
    #   The same info dictionary with the extra entries.
    def fill_info(self, info, raw_frame):
        # Get the two descriptions of the world.
        world, world_vector = self.describe_world()
        # Put the true car state, shape (11,), in info for probes and diagnostics.
        info["true_state"] = self.read_true_state()
        # Put the world dictionary in info.
        info["world"] = world
        # Put the world vector, shape (5,), in info.
        info["world_vector"] = world_vector
        # Put the action that reached the inner environment, shape (3,), in info.
        info["applied_action"] = self.last_applied_action.copy()
        # Put the raw 96x96 frame in info (tests/test_port.py needs it for the official processing).
        info["raw_frame"] = raw_frame
        # Give the filled dictionary back.
        return info

    # What it does:
    #   Starts a new episode (new random track).
    # Inputs:
    #   seed: integer or None; the same seed gives the same track.
    #   options: dictionary or None, passed to the inner environment.
    # Returns:
    #   observation: uint8 array of shape (64, 64, 3).
    #   info: dictionary with "true_state", "world", "world_vector", "applied_action", "raw_frame".
    def reset(self, seed=None, options=None):
        # Reset the inner environment; raw_frame has shape (96, 96, 3).
        raw_frame, info = self.env.reset(seed=seed, options=options)
        # No action has been applied yet in this episode.
        self.last_applied_action = np.zeros(3, dtype=np.float32)
        # Official: env.py lines 11-15 — crop and resize the frame to shape (64, 64, 3).
        observation = process_frame(raw_frame)
        # Add the true state, the world and the raw frame to info.
        info = self.fill_info(info, raw_frame)
        # Give the first observation and info back.
        return observation, info

    # What it does:
    #   Applies the world to an action: pedal swap first, then the three gains.
    # Inputs:
    #   action: array of shape (3,): (steer in [-1, 1], gas in [0, 1], brake in [0, 1]).
    # Returns:
    #   float32 array of shape (3,): the (steer, gas, brake) that reaches car_dynamics.
    def apply_world_to_action(self, action):
        # Read the steering command.
        steer = float(action[0])
        # Check whether the gas and brake pedals are swapped in this world.
        if self.swap_pedals:
            # Swapped: the brake command (index 2) drives the gas.
            gas = float(action[2])
            # Swapped: the gas command (index 1) drives the brake.
            brake = float(action[1])
        else:
            # Normal: the gas command (index 1) drives the gas.
            gas = float(action[1])
            # Normal: the brake command (index 2) drives the brake.
            brake = float(action[2])
        # Multiply the steering by its gain, add its offset, and keep it in [-1, 1].
        steer = min(max(steer * self.steer_gain + self.steer_offset, -1.0), 1.0)
        # Multiply the gas by its gain, add its offset, and keep it in [0, 1].
        gas = min(max(gas * self.gas_gain + self.gas_offset, 0.0), 1.0)
        # Multiply the brake by its gain.
        brake = brake * self.brake_gain
        # Pack the three numbers into a float32 array of shape (3,).
        applied_action = np.array([steer, gas, brake], dtype=np.float32)
        # Give the changed action back.
        return applied_action

    # What it does:
    #   Advances the simulation by one step with the world applied.
    # Inputs:
    #   action: array of shape (3,): (steer, gas, brake).
    # Returns:
    #   observation: uint8 array of shape (64, 64, 3).
    #   reward: float.
    #   terminated: bool (always False when full_episode is True).
    #   truncated: bool (True when the 1000-step time limit is reached).
    #   info: dictionary with "true_state", "world", "world_vector", "applied_action", "raw_frame".
    def step(self, action):
        # Apply the pedal swap and the gains; applied_action has shape (3,).
        applied_action = self.apply_world_to_action(action)
        # Remember the action that reaches the inner environment (tests read this).
        self.last_applied_action = applied_action
        # car_dynamics.py reads the constant FRICTION_LIMIT at every step (lines 181-184), for road and grass.
        # We set it to our scaled value just for this one step. This is the only way to scale BOTH road
        # and grass friction without copying the 90-line Car.step function.
        car_dynamics.FRICTION_LIMIT = STANDARD_FRICTION_LIMIT * self.friction_scale
        # Step the inner environment; raw_frame has shape (96, 96, 3).
        raw_frame, reward, terminated, truncated, info = self.env.step(applied_action)
        # Put the standard friction back, so other environments in this process are not affected.
        car_dynamics.FRICTION_LIMIT = STANDARD_FRICTION_LIMIT
        # Official: env.py lines 11-15 — crop and resize the frame to shape (64, 64, 3).
        observation = process_frame(raw_frame)
        # Add the true state, the world and the raw frame to info.
        info = self.fill_info(info, raw_frame)
        # Remember the real termination signal for diagnostics, even if we hide it below.
        info["real_terminated"] = bool(terminated)
        # Official: env.py lines 25-26 — in full_episode mode the episode never reports "done".
        if self.full_episode:
            # Hide the termination, so that data episodes always run the full 1000 steps.
            terminated = False
        # Give the results of this step back.
        return observation, reward, terminated, truncated, info


# What it does:
#   Builds the standard car, CarRacingWM-v0. gymnasium.make("CarRacingWM-v0") calls this function.
# Inputs:
#   full_episode: bool. If True, termination is ignored.
#   render_mode: string or None, passed to CarRacing-v3.
# Returns:
#   A CarRacingWorldEnv with every gain equal to 1.
def make_standard_env(full_episode=False, render_mode="rgb_array"):
    # Build the environment with the standard world (all gains 1, no swap).
    env = CarRacingWorldEnv(full_episode=full_episode, render_mode=render_mode, world_name="standard")
    # Give the environment back.
    return env
