# What this file is for:
#   The controller of the World Theory Model agent: a policy and a value function on the features [z, h]
#   (32 + 256 = 288 numbers), trained with PPO inside the dream (algorithms/world_theory_model_aux/ppo.py).
#   It is a Gaussian policy whose sample is squashed by tanh to [-1, 1]^3 and then mapped to
#   (steer, gas, brake) with the same mapping as the official World Models controller.
# NOTE: the same ActorCritic class also lives in algorithms/world_models/ppo.py, and the same action mapping in
#   algorithms/world_models/controller/linear.py. Each algorithm folder is self-contained on purpose (user
#   decision), so a change here must be repeated there by hand.
# Which official file it ports:
#   The networks follow CleanRL's ppo_continuous_action.py (class Agent); the action mapping is a port of
#   WorldModelsExperiments/carracing/model.py lines 113-114.
# Which scripts use it:
#   algorithms/world_theory_model_aux/ppo.py, and scripts/05-07 when run with --algo world_theory_model_aux.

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


# What it does:
#   Builds one linear layer with CleanRL's starting weights.
# Inputs:
#   input_size, output_size: integers.   gain: float, the scale of the orthogonal starting weights.
# Returns:
#   layer: an nn.Linear.
def build_layer(input_size, output_size, gain):
    # Create the linear layer.
    layer = nn.Linear(input_size, output_size)
    # CleanRL: layer_init — orthogonal starting weights with the given scale.
    nn.init.orthogonal_(layer.weight, gain)
    # CleanRL: layer_init — the bias starts at zero.
    nn.init.constant_(layer.bias, 0.0)
    # Give the layer back.
    return layer


# What it is:
#   The policy (actor) and the value function (critic) trained by PPO. Both read the features [z, h].
class ActorCritic(nn.Module):

    # What it does:
    #   Creates the actor and critic networks.
    # Inputs:
    #   feature_size: integer, the size of [z, h] (288).   action_size: integer (3).
    #   hidden_size: integer, hidden units per layer (CleanRL uses 64).
    # Returns:
    #   Nothing (it builds the object).
    def __init__(self, feature_size=288, action_size=3, hidden_size=64, action_mapping="carracing"):
        # Let nn.Module set itself up.
        super().__init__()
        # Remember the sizes, so a saved policy can be rebuilt.
        self.feature_size = feature_size
        self.action_size = action_size
        # Remember how raw actions become environment actions (see map_raw_action_to_env_action).
        self.action_mapping = action_mapping
        self.hidden_size = hidden_size
        # CleanRL: the critic — two tanh hidden layers, then one value (output scale 1.0).
        self.critic = nn.Sequential(
            build_layer(feature_size, hidden_size, np.sqrt(2.0)),
            nn.Tanh(),
            build_layer(hidden_size, hidden_size, np.sqrt(2.0)),
            nn.Tanh(),
            build_layer(hidden_size, 1, 1.0),
        )
        # CleanRL: the actor mean — two tanh hidden layers, then one mean per action (small output scale 0.01).
        self.actor_mean = nn.Sequential(
            build_layer(feature_size, hidden_size, np.sqrt(2.0)),
            nn.Tanh(),
            build_layer(hidden_size, hidden_size, np.sqrt(2.0)),
            nn.Tanh(),
            build_layer(hidden_size, action_size, 0.01),
        )
        # CleanRL: one learned log standard deviation per action, shape (1, 3), starting at 0 (std = 1).
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_size))

    # What it does:
    #   Predicts the value (expected discounted return) of each feature vector.
    # Inputs:
    #   features: (batch, 288).
    # Returns:
    #   value: (batch,).
    def get_value(self, features):
        # CleanRL: get_value — run the critic and drop the last axis of size 1.
        value = self.critic(features).squeeze(-1)
        # Give the values back.
        return value

    # What it does:
    #   Samples an action (or scores a given one) and returns everything PPO needs.
    # Inputs:
    #   features: (batch, 288).
    #   gaussian_action: None to sample a new action, or (batch, 3) to score an old one.
    #     This is the Gaussian sample BEFORE the tanh squashing.
    # Returns:
    #   gaussian_action: (batch, 3).   log_prob: (batch,), its log-probability summed over the 3 actions.
    #   entropy: (batch,).   value: (batch,).
    def get_action_and_value(self, features, gaussian_action=None):
        # CleanRL: the mean of the Gaussian for each action. Shape (batch, 3).
        action_mean = self.actor_mean(features)
        # CleanRL: the standard deviation, the same for every row. Shape (batch, 3).
        action_std = torch.exp(self.actor_logstd.expand_as(action_mean))
        # CleanRL: the Gaussian distribution of the policy.
        distribution = torch.distributions.Normal(action_mean, action_std)
        # CleanRL: sample a new action unless an old one was given.
        if gaussian_action is None:
            gaussian_action = distribution.sample()
        # CleanRL: log-probability and entropy, summed over the 3 action dimensions. Shape (batch,).
        # (We score the sample BEFORE tanh. PPO only uses the RATIO of new and old probabilities of the same
        # sample, and the tanh correction is the same in both, so it cancels.)
        log_prob = distribution.log_prob(gaussian_action).sum(dim=1)
        entropy = distribution.entropy().sum(dim=1)
        # The value of the features. Shape (batch,).
        value = self.get_value(features)
        # Give everything back.
        return gaussian_action, log_prob, entropy, value

    # What it does:
    #   Turns a Gaussian sample into the environment action (steer, gas, brake).
    # Inputs:
    #   gaussian_action: (batch, 3), any real numbers.
    # Returns:
    #   env_action: (batch, 3): steer in [-1, 1], gas in [0, 1], brake in [0, 1].
    def to_env_action(self, gaussian_action):
        # Squash the sample to [-1, 1]^3 with tanh. Shape (batch, 3).
        raw_action = torch.tanh(gaussian_action)
        # Official: model.py lines 113-114 — the same action mapping as the World Models controller.
        env_action = map_raw_action_to_env_action(raw_action, self.action_mapping)
        # Give the environment action back.
        return env_action

    # What it does:
    #   The action used for real evaluation: the mean of the policy, without sampling noise.
    # Inputs:
    #   features: (batch, 288).
    # Returns:
    #   env_action: (batch, 3).
    def deterministic_env_action(self, features):
        # The mean of the Gaussian, shape (batch, 3).
        action_mean = self.actor_mean(features)
        # Squash and map it like a sampled action.
        env_action = self.to_env_action(action_mean)
        # Give the environment action back.
        return env_action
