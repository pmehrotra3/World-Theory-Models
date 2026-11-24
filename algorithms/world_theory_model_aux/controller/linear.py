# What this file is for:
#   The linear controller used by the World Theory Model agent when trained with CMA-ES (the same controller
#   as World Models, with its own separate parameters): one linear layer with 867 parameters that maps the features
#   [z, h] (32 + 256 = 288 numbers) to the three actions (steer, gas, brake).
# NOTE: algorithms/world_models/controller/linear.py is a separate, identical copy of this file (each algorithm folder
#   is self-contained on purpose), so a change there must be repeated here by hand.
# Which official file it ports:
#   Port of WorldModelsExperiments/carracing/model.py (class Model: get_action, set_model_params).
# Which scripts use it:
#   scripts/01_collect.py (random policy), algorithms/world_theory_model_aux/controller/cmaes.py,
#   scripts/06_evaluate.py, tests/test_port.py. algorithms/world_theory_model_aux/ppo.py reuses map_raw_action_to_env_action.

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and automatic gradients.
import torch
# torch.nn holds the neural network layers.
import torch.nn as nn


# What it does:
#   Maps raw actions in [-1, 1] to environment actions.
# Inputs:
#   raw_action: tensor of shape (batch, m) with values in [-1, 1] (the output of a tanh).
#   action_mapping: string. "carracing" = the official mapping to (steer, gas, brake); "identity" = the raw action is
#   the environment action (the MuJoCo tasks, whose motors take numbers in [-1, 1]).
# Returns:
#   env_action: tensor of shape (batch, m). For "carracing": steer in [-1, 1], gas in [0, 1], brake in [0, 1].
def map_raw_action_to_env_action(raw_action, action_mapping="carracing"):
    # MuJoCo: nothing to do.
    if action_mapping == "identity":
        return raw_action
    # Steering is used as it is. steer has shape (batch,).
    steer = raw_action[:, 0]
    # Official: model.py line 113 — gas = (a1 + 1) / 2 maps [-1, 1] to [0, 1]. gas has shape (batch,).
    gas = (raw_action[:, 1] + 1.0) / 2.0
    # Official: model.py line 114 — brake = clip(a2, 0, 1), so negative values mean "no brake".
    brake = torch.clamp(raw_action[:, 2], min=0.0, max=1.0)
    # Put the three columns side by side again. env_action has shape (batch, 3).
    env_action = torch.stack([steer, gas, brake], dim=1)
    # Give the environment action back.
    return env_action


# What it is:
#   The linear controller a = tanh(W x + b), with W of shape (288, m) and b of shape (m,):
#   289 x m parameters (867 for CarRacing, where m = 3).
class LinearController(nn.Module):

    # What it does:
    #   Creates the single linear layer.
    # Inputs:
    #   input_size: integer, size of the features [z, h] (288).   action_size: integer m (3 for CarRacing).
    #   action_mapping: string, see map_raw_action_to_env_action.
    # Returns:
    #   Nothing (it builds the object).
    def __init__(self, input_size=288, action_size=3, action_mapping="carracing"):
        # Let nn.Module set itself up.
        super().__init__()
        # Remember the two sizes.
        self.input_size = input_size
        self.action_size = action_size
        # Remember how raw actions become environment actions.
        self.action_mapping = action_mapping
        # Official: model.py lines 74-76 — one weight matrix (288 x 3) and one bias (3): 867 parameters.
        self.linear = nn.Linear(input_size, action_size)

    # What it does:
    #   Computes the environment action for a batch of features.
    # Inputs:
    #   features: tensor of shape (batch, 288), the concatenation [z, h].
    # Returns:
    #   env_action: tensor of shape (batch, 3): (steer, gas, brake).
    def forward(self, features):
        # Official: model.py line 111 — action = tanh(features . W + b). raw_action has shape (batch, 3).
        raw_action = torch.tanh(self.linear(features))
        # Official: model.py lines 113-114 — map gas to [0, 1] and clip brake to [0, 1].
        env_action = map_raw_action_to_env_action(raw_action, self.action_mapping)
        # Give the environment action back.
        return env_action

    # What it does:
    #   The action used for real evaluation (the linear controller is deterministic: the same as forward).
    #   This gives the controller the same interface as the PPO policy, so the real-episode code is shared.
    # Inputs:
    #   features: tensor of shape (batch, 288).
    # Returns:
    #   env_action: tensor of shape (batch, 3).
    def deterministic_env_action(self, features):
        # The linear controller has no noise: its action is its only action.
        return self.forward(features)

    # What it does:
    #   Says how many parameters the controller has (867).
    # Inputs: none.
    # Returns: integer.
    def parameter_count(self):
        # Official: model.py line 76 — input_size * 3 + 3 = 288 * 3 + 3 = 867.
        count = self.input_size * self.action_size + self.action_size
        # Give the count back.
        return count

    # What it does:
    #   Loads the controller from one flat vector, using the layout of the official code.
    # Inputs:
    #   vector: numpy array of shape (867,): first the 3 biases, then the 288 x 3 weights.
    # Returns: nothing (it changes the weights in place).
    def set_parameters_from_vector(self, vector):
        # Make sure the vector is a float32 numpy array of shape (867,).
        vector = np.asarray(vector, dtype=np.float32)
        # Official: model.py line 131 — the first 3 numbers are the bias. bias has shape (3,).
        bias = vector[: self.action_size]
        # Official: model.py line 132 — the rest is the weight, reshaped to (288, 3) = (input, output).
        weight = vector[self.action_size:].reshape(self.input_size, self.action_size)
        # PyTorch stores a linear weight as (output, input), so we swap the two axes: shape (3, 288).
        weight_output_by_input = weight.T
        # We only overwrite values, so no gradients are needed.
        with torch.no_grad():
            # Copy the bias into the layer.
            self.linear.bias.copy_(torch.from_numpy(bias.copy()))
            # Copy the weight into the layer.
            self.linear.weight.copy_(torch.from_numpy(weight_output_by_input.copy()))

    # What it does:
    #   Fills the controller with random Cauchy numbers, as the official data-collection policy does.
    # Inputs:
    #   random_generator: a numpy random Generator.   stdev: float, the scale of the Cauchy numbers.
    # Returns: nothing (it changes the weights in place).
    def set_random_parameters(self, random_generator, stdev):
        # Official: model.py line 144 — standard_cauchy(param_count) * stdev. Shape (867,).
        random_vector = random_generator.standard_cauchy(self.parameter_count()) * stdev
        # Load the random vector into the layer.
        self.set_parameters_from_vector(random_vector)
