# What this file is for:
#   M of the World Theory Model (WTM): a dynamics model in latent space built from learned rules,
#   one per action dimension. Each rule is a code (WHAT it does) plus a setting theta (HOW strongly, in the
#   current world). Links say which rule each action dimension follows. The memory is an LSTM that reads
#   [z, E] (config memory_input "effect", the original design) or [z, a] ("action").
#   This file holds the model, its training loss, its dream step, fit_theta and the after-training step.
# Which official file it ports:
#   Port of our own prototype file neotm.py, which is not part of this repository (class NEOTM, predict, error, fit_theta), from HalfCheetah states to
#   CarRacing latents, with an LSTM memory. Lines copied from neotm.py are marked "neotm.py line N".
# Which scripts use it:
#   scripts/04_train_memory.py --algo world_theory_model, algorithms/world_theory_model/memory/repair.py,
#   algorithms/world_theory_model/dream_env.py, scripts/05-07 with --algo world_theory_model, tests/test_wtm_*.py.

# os builds file paths.
import os
# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and automatic gradients.
import torch
# torch.nn holds the neural network layers.
import torch.nn as nn

# The base class (interface) of the memory model: initial_state, step, sequence_loss, sequence_hidden.
from algorithms.world_theory_model.dream_env import MemoryModel


# What it does:
#   Builds a plain MLP with SiLU activations.
# Inputs:
#   input_size: integer.   hidden_size: integer.   num_hidden_layers: integer.   output_size: integer.
# Returns:
#   An nn.Sequential: num_hidden_layers times (Linear + SiLU), then one Linear to output_size.
def build_mlp(input_size, hidden_size, num_hidden_layers, output_size):
    # Start an empty list of layers.
    layers = []
    # The size of the input of the next layer.
    current_size = input_size
    # Add the hidden layers one by one.
    for layer_index in range(num_hidden_layers):
        # neotm.py lines 213-215 — a linear layer followed by SiLU (a smooth version of ReLU).
        layers.append(nn.Linear(current_size, hidden_size))
        layers.append(nn.SiLU())
        # The next layer reads the hidden units.
        current_size = hidden_size
    # neotm.py line 217 — the output layer has no activation, so it can take any value.
    layers.append(nn.Linear(current_size, output_size))
    # Pack the layers into one network, adding them one by one in order.
    network = nn.Sequential()
    for layer_index in range(len(layers)):
        # Each layer gets its position as its name ("0", "1", ...).
        network.add_module(str(layer_index), layers[layer_index])
    # Give the network back.
    return network


# What it does:
#   Measures the typical size of the one-step change of each latent mean (the WTM predicts changes
#   divided by this, so that all 32 latent numbers count equally).
# Inputs:
#   mu: numpy array of shape (episodes, L, 32), the latent means of the training episodes.
# Returns:
#   change_scale: float32 numpy array of shape (32,), the standard deviation of mu[t+1] - mu[t].
def compute_change_scale(mu):
    # The change of each latent mean over one step, shape (episodes, L-1, 32).
    change = mu[:, 1:, :] - mu[:, :-1, :]
    # neotm.py line 169 — how spread out each one-step change is (+1e-6 so we never divide by zero).
    change_scale = change.reshape(-1, change.shape[2]).std(axis=0) + 1e-6
    # Give it back as float32, shape (32,).
    return change_scale.astype(np.float32)


# What it is:
#   The World Theory Model. Its memory state is a pair (h, c), each a tensor of shape (batch, 256).
#   Rows of a settings table "theta": rows 0..K-1 are the rules' settings, row K is the background's.
class WorldTheoryModel(MemoryModel):

    # What it does:
    #   Creates the codebook, the settings, the links, the four networks and the memory.
    # Inputs:
    #   config: dictionary, the "wtm" section of configs/<environment>/world_theory_model.yaml.
    #   num_episodes: integer, the number of training episodes (each gets its own settings).
    #   change_scale: numpy array of shape (32,) from compute_change_scale.
    # Returns:
    #   Nothing (it builds the object).
    def __init__(self, config, num_episodes, change_scale):
        # Let nn.Module set itself up.
        super().__init__()
        # Remember the config, so the model can be saved and rebuilt later.
        self.config = config
        # Remember the sizes: latent (32), actions m (3), memory (256), effect (64), settings (2).
        self.z_size = config["z_size"]
        self.action_size = config["action_size"]
        self.rnn_size = config["rnn_size"]
        self.effect_size = config["effect_size"]
        self.theta_size = config["theta_size"]
        # The penalty eta on the size of the per-episode settings.
        self.theta_penalty = config["theta_penalty"]
        # neotm.py line 198 — number of rule slots K: one per action dimension plus the spare ones (3 + 2 = 5).
        self.num_slots = config["action_size"] + config["num_spare_codes"]
        # neotm.py line 202 — the codebook: one learned code per rule slot, shape (5, 16), starting random.
        self.codes = nn.Parameter(torch.randn(self.num_slots, config["code_size"]))
        # Wherever a network reads the state it reads [z, h]: 32 + 256 = 288 numbers (neotm.py line 205).
        state_size = self.z_size + self.rnn_size
        # neotm.py line 208 — action network u: code (16) + setting (2) + [z, h] (288) + one action value (1).
        action_input_size = config["code_size"] + self.theta_size + state_size + 1
        self.action_network = build_mlp(action_input_size, config["hidden_size"], config["action_network_layers"],
                                        self.effect_size)
        # neotm.py line 224 — background network g: [z, h] (288) + the background setting (2) -> change of z (32).
        self.background_network = build_mlp(state_size + self.theta_size, config["hidden_size"],
                                            config["background_network_layers"], self.z_size)
        # neotm.py line 241 — mixing network mu: [z, h] (288) + total effect E (64) -> change of z (32).
        self.mixing_network = build_mlp(state_size + self.effect_size, config["hidden_size"],
                                        config["mixing_network_layers"], self.z_size)
        # Reward network nu: z_t (32) + a_t (3) + next z (32) + h_{t+1} (256) + reward setting (2) -> reward (1).
        reward_input_size = self.z_size + self.action_size + self.z_size + self.rnn_size + self.theta_size
        self.reward_network = build_mlp(reward_input_size, config["hidden_size"], config["reward_network_layers"], 1)
        # What the memory reads next to z: "action" = the raw action a_t (like the MDN-RNN)
        # or "effect" = the rules' total effect E_t (neotm.py line 260, the original
        # design). Old checkpoints without this key are "effect".
        if "memory_input" in config:
            self.memory_input = config["memory_input"]
        else:
            self.memory_input = "effect"
        if self.memory_input == "action":
            memory_input_size = self.z_size + self.action_size
        else:
            memory_input_size = self.z_size + self.effect_size
        # An LSTM cell with 256 units (matching the MDN-RNN).
        self.memory = nn.LSTMCell(memory_input_size, self.rnn_size)
        # neotm.py line 253 — one settings table per training episode, shape (episodes, K + 1, 2), starting at zero.
        # Ours ("shared_theta" in the config): when every training episode comes from the same world (the strict,
        # normal-world-only setting), one shared table serves them all; a table per episode would only be a way of
        # memorising each episode.
        self.shared_theta = config.get("shared_theta", False)
        if self.shared_theta:
            num_episodes = 1
        self.theta_per_episode = nn.Parameter(torch.zeros(num_episodes, self.num_slots + 1, self.theta_size))
        # The reward setting theta_r, shape (2,). One reward setting serves all worlds.
        self.reward_theta = nn.Parameter(torch.zeros(self.theta_size))
        # neotm.py line 255 — the settings used when none are passed in, shape (K + 1, 2). Saved, not trained.
        self.register_buffer("theta", torch.zeros(self.num_slots + 1, self.theta_size))
        # neotm.py line 257 — the links: action dimension i follows rule link[i]; -1 means unlinked. Starts [0, 1, 2].
        self.register_buffer("link", torch.arange(self.action_size))
        # Ours: the motor knobs, one gain per action dimension: the command is multiplied by it before its rule reads
        # it. 1 = as trained (always, in training), -1 = a reversed motor, 0.5 = a motor at half strength. Repair fits
        # them from the changed world's data (repair.py); saved with the model, not trained.
        self.register_buffer("gain", torch.ones(self.action_size))
        # Ours: a second motor knob, one offset per action dimension, ADDED after the gain: a command stuck at full is
        # gain 0 and offset 1 (the car's stuck steering). 0 = as trained; fitted by the repair when motor_offsets is on.
        self.register_buffer("offset", torch.zeros(self.action_size))
        # Ours: the range of each command after the knobs, as the real environment clips it (CarRacing: gas and brake in
        # [0, 1], steering in [-1, 1]); the rules never saw anything outside it. Set by the repair from its config;
        # [-1, 1] everywhere by default.
        self.register_buffer("command_low", -torch.ones(self.action_size))
        self.register_buffer("command_high", torch.ones(self.action_size))
        # The typical one-step change of each latent mean, shape (32,). Saved, not trained.
        self.register_buffer("change_scale", torch.from_numpy(np.asarray(change_scale, dtype=np.float32)))
        # Which next latent the reward network is trained on: "persistent" (sampled z_t + real change, for the
        # deterministic dream that keeps z_t's noise) or "fresh" (the real sampled z_{t+1}, for a dream that
        # draws new noise every step). Set from the experiment config by the scripts.
        self.reward_mode = "persistent"
        # What the networks predict: "change" (the normalized change of the latent mean, the paper's Eq. 10) or "direct"
        # (the next latent mean itself, like the MDN-RNN, so a rollout is not a sum of small errors).
        self.prediction = "change"
        if "prediction" in config:
            self.prediction = config["prediction"]
        # Optional multi-step loss: the error of open-loop rollouts of the model's own predictions. Old checkpoints have
        # no such entries. It is switched on only by scripts/04_train_memory.py (never while repairing).
        self.rollout_weight = 0.0
        self.rollout_horizon = 0
        self.rollout_starts = 0
        if "rollout_weight" in config:
            self.rollout_weight = config["rollout_weight"]
            self.rollout_horizon = config["rollout_horizon"]
            self.rollout_starts = config["rollout_starts"]
        self.rollout_loss_on = False
        # The noise floors: held-out state and reward errors in the normal world (set after training).
        self.register_buffer("epsilon_0", torch.zeros(()))
        self.register_buffer("epsilon_0_reward", torch.zeros(()))
        # Start the memory like the MDN-RNN: one bias, forget-gate bias 1.0.
        self.initialize_memory(config["forget_bias"])

    # What it does:
    #   Starts the LSTM cell like the World Models MDN-RNN: Glorot-uniform weights, one bias vector,
    #   and a forget-gate bias of 1.0.
    # Inputs:
    #   forget_bias: float (1.0).
    # Returns: nothing (it changes the weights in place).
    def initialize_memory(self, forget_bias):
        # Glorot-uniform (xavier) weights, as in the MDN-RNN.
        nn.init.xavier_uniform_(self.memory.weight_ih)
        nn.init.xavier_uniform_(self.memory.weight_hh)
        # One bias that starts at zero; the second PyTorch bias is frozen at zero.
        nn.init.zeros_(self.memory.bias_ih)
        nn.init.zeros_(self.memory.bias_hh)
        self.memory.bias_hh.requires_grad_(False)
        # We only overwrite values, so no gradients are needed.
        with torch.no_grad():
            # PyTorch orders the gates (input, forget, cell, output); the forget gate is the second block.
            self.memory.bias_ih[self.rnn_size: 2 * self.rnn_size].fill_(forget_bias)

    # What it does:
    #   Gives the memory state at the start of an episode: all zeros.
    # Inputs:
    #   batch_size: integer.
    # Returns:
    #   state: pair (h, c), each a tensor of zeros with shape (batch, 256).
    def initial_state(self, batch_size):
        # Create the state on the device the model lives on.
        device = self.codes.device
        # neotm.py line 378 — the memory starts at zero for every sequence. h and c have shape (batch, 256).
        h = torch.zeros(batch_size, self.rnn_size, device=device)
        c = torch.zeros(batch_size, self.rnn_size, device=device)
        # Give the pair back.
        return (h, c)

    # What it does:
    #   Gives the settings table to use for a batch: the one passed in, or the model's stored one.
    # Inputs:
    #   theta: None, or a tensor of shape (K + 1, 2) or (batch, K + 1, 2).   batch_size: integer.
    # Returns:
    #   theta_table: tensor of shape (batch, K + 1, 2).
    def expand_theta(self, theta, batch_size):
        # neotm.py lines 284-287 — use the stored table if none was passed in.
        if theta is None:
            theta = self.theta
        # A single table (K + 1, 2) is repeated for every row of the batch (without copying memory).
        if theta.dim() == 2:
            theta_table = theta.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            # A table per row was passed in; use it as it is.
            theta_table = theta
        # Give the table back.
        return theta_table

    # What it does:
    #   Computes the effect of every action dimension (Eq. 8 of the paper).
    # Inputs:
    #   z: (batch, 32).   h: (batch, 256).   action: (batch, 3).
    #   theta_table: (batch, K + 1, 2).   link: whole-number tensor (3,), -1 means unlinked.
    #   gain: None (the model's stored motor knobs) or a float tensor (3,), the gain of each action dimension.
    #   offset: None (the stored offsets) or a float tensor (3,), added to each command after its gain.
    # Returns:
    #   effects: tensor of shape (batch, 3, 64): e_i for each action dimension (exactly 0 if unlinked
    #   or if the action value is 0).
    def action_effects(self, z, h, action, theta_table, link, gain=None, offset=None):
        # The motor knobs: the stored ones unless others were passed in (a repair trying new gains or offsets).
        if gain is None:
            gain = self.gain
        if offset is None:
            offset = self.offset
        # Which action dimensions are linked to a rule: 1.0 if linked, 0.0 if unlinked. Shape (3,).
        linked = (link >= 0).float()
        # neotm.py line 293 — one row per action dimension with a 1 in the column of its rule. Shape (3, K).
        rule_selector = nn.functional.one_hot(link.clamp(min=0), self.num_slots).float()
        # neotm.py line 302 — zero the rows of unlinked dimensions, then repeat for the batch: (batch, 3, K).
        rule_selector = (rule_selector * linked.unsqueeze(1)).unsqueeze(0).expand(z.shape[0], -1, -1)
        # neotm.py line 307 — look up each dimension's code. Shape (batch, 3, 16).
        chosen_code = rule_selector @ self.codes
        # neotm.py line 314 — look up each dimension's rule setting (the first K rows). Shape (batch, 3, 2).
        chosen_theta = rule_selector @ theta_table[:, : self.num_slots]
        # neotm.py lines 321-322 — give every action dimension its own copy of [z, h]. Shape (batch, 3, 288).
        state = torch.cat([z, h], dim=-1).unsqueeze(1).expand(-1, self.action_size, -1)
        # neotm.py line 326 — join code, setting and state. Shape (batch, 3, 306).
        rule_input = torch.cat([chosen_code, chosen_theta, state], dim=-1)
        # neotm.py line 333 — each action value, through its motor knob, as its own number; an unlinked value is
        # zeroed. (batch, 3, 1).
        command = torch.maximum(torch.minimum(action * gain + offset, self.command_high), self.command_low)
        action_on = (command * linked).unsqueeze(-1)
        # neotm.py line 337 — the same shape but all zeros: "this action dimension at rest".
        action_off = torch.zeros_like(action_on)
        # neotm.py line 340 / Eq. 8 — u(c, theta, z, h, a_i) - u(c, theta, z, h, 0). Shape (batch, 3, 64).
        # Two separate calls of the same shape, so a zero action gives EXACTLY zero.
        effect_on = self.action_network(torch.cat([rule_input, action_on], dim=-1))
        effect_off = self.action_network(torch.cat([rule_input, action_off], dim=-1))
        effects = effect_on - effect_off
        # neotm.py line 347 — an unlinked dimension has exactly zero effect.
        effects = effects * linked.unsqueeze(-1)
        # Give the per-dimension effects back.
        return effects

    # What it does:
    #   One step of the model with real inputs: predicts the normalized change of the latent mean and
    #   updates the memory (Eqs. 8-10 of the paper, with memory).
    # Inputs:
    #   z: (batch, 32).   action: (batch, 3).   state: pair (h, c), each (batch, 256).
    #   theta: None or a settings table.   link: None or a link tensor (3,).   gain: None or a gain tensor (3,).
    # Returns:
    #   change: (batch, 32), the predicted change of the latent mean divided by change_scale.
    #   next_state: pair (h, c), the memory after this step.
    def forward(self, z, action, state, theta=None, link=None, gain=None, offset=None):
        # neotm.py lines 275-278 — use the links passed in, or the model's stored links.
        if link is None:
            link = self.link
        # The settings table for every row of the batch. Shape (batch, K + 1, 2).
        theta_table = self.expand_theta(theta, z.shape[0])
        # The memory before this step: h and c, each (batch, 256).
        h = state[0]
        c = state[1]
        # Eq. 8 — the effect of each action dimension. Shape (batch, 3, 64).
        effects = self.action_effects(z, h, action, theta_table, link, gain, offset)
        # neotm.py line 350 / Eq. 9 — add up the effects into the total effect E. Shape (batch, 64).
        total_effect = effects.sum(dim=1)
        # [z, h], shape (batch, 288).
        z_and_h = torch.cat([z, h], dim=-1)
        # neotm.py line 354 — change without any action: g([z, h], theta_0). theta_0 is row K. Shape (batch, 32).
        background_change = self.background_network(torch.cat([z_and_h, theta_table[:, self.num_slots]], dim=-1))
        # neotm.py line 357 / Eq. 10 — change caused by the actions: mu([z, h], E) - mu([z, h], 0).
        mixed_on = self.mixing_network(torch.cat([z_and_h, total_effect], dim=-1))
        mixed_off = self.mixing_network(torch.cat([z_and_h, torch.zeros_like(total_effect)], dim=-1))
        action_change = mixed_on - mixed_off
        # The next memory: from [z, a] ("action" mode) or from [z, E] ("effect" mode, neotm.py line 360).
        if self.memory_input == "action":
            next_h, next_c = self.memory(torch.cat([z, action], dim=-1), (h, c))
        else:
            next_h, next_c = self.memory(torch.cat([z, total_effect], dim=-1), (h, c))
        # neotm.py line 363 — the predicted (normalized) change: background plus action-driven.
        change = background_change + action_change
        # "direct": the networks gave the next latent mean itself. The rest of the code works with normalized changes, so
        # it is written as the change that leads from z to it (then z + change * change_scale is exactly the prediction).
        if self.prediction == "direct":
            change = (change - z) / self.change_scale
        # Give the change and the new memory back.
        return change, (next_h, next_c)

    # What it does:
    #   Rolls the model through whole sequences with real inputs (teacher forcing).
    # Inputs:
    #   z: (batch, T, 32).   action: (batch, T, 3).   state: pair (h, c) before the first step.
    #   theta: None or a settings table.   link: None or a link tensor.
    #   keep_states: None, or a dictionary whose keys are steps; the memory BEFORE each of these steps is stored in it.
    #   gain: None or a gain tensor (3,), the motor knobs to use instead of the stored ones.
    # Returns:
    #   changes: (batch, T, 32) predicted normalized changes.
    #   hidden: (batch, T, 256), the memory h after each step.   final_state: pair (h, c).
    def run_sequence(self, z, action, state, theta=None, link=None, keep_states=None, gain=None, offset=None):
        # Lists for the prediction and the memory of every step.
        change_list = []
        hidden_list = []
        # neotm.py lines 380-382 — walk forward in time, carrying the memory.
        for time_index in range(z.shape[1]):
            # Remember the memory before this step if it was asked for.
            if keep_states is not None and time_index in keep_states:
                keep_states[time_index] = state
            # Predict step t and update the memory.
            change, state = self.forward(z[:, time_index], action[:, time_index], state, theta, link, gain, offset)
            # Keep the prediction and the new h.
            change_list.append(change)
            hidden_list.append(state[0])
        # Stack the steps along a time axis: shapes (batch, T, 32) and (batch, T, 256).
        changes = torch.stack(change_list, dim=1)
        hidden = torch.stack(hidden_list, dim=1)
        # Give everything back.
        return changes, hidden, state

    # What it does:
    #   The settings rows of a batch: one row per episode, or the single shared row for every episode.
    # Inputs: episode_index: tensor (batch,) of episode numbers.   Returns: tensor (batch, K + 1, 2).
    def theta_rows(self, episode_index):
        if self.shared_theta:
            episode_index = torch.zeros_like(episode_index)
        return self.theta_per_episode[episode_index]

    # What it does:
    #   The target of the state prediction: the change of the latent mean, divided by its typical size.
    # Inputs:
    #   mu: (batch, L, 32), the latent means of L frames.   z: (batch, L, 32), the sampled latents the model reads.
    # Returns:
    #   target: (batch, L-1, 32).
    def change_target(self, mu, z):
        # "direct": the predicted next latent must be the real next mean, whatever noise the input z had.
        if self.prediction == "direct":
            return (mu[:, 1:, :] - z[:, :-1, :]) / self.change_scale
        # neotm.py line 182 — (next - current) / change_scale. Targets use the means, not the samples.
        target = (mu[:, 1:, :] - mu[:, :-1, :]) / self.change_scale
        # Give the target back.
        return target

    # What it does:
    #   Builds the next latent the reward network is trained on: the SAMPLED current latent plus the REAL
    #   change of the latent mean. This is exactly what the dream hands the reward network when the model's
    #   prediction is perfect (dream: next z = z + predicted change), so training and dream match.
    #   (Training it on the clean real next mean instead made it pay +0.73 per step in the dream, where
    #   real driving averages about 0.)
    # Inputs:
    #   z: (batch, L, 32) sampled latents.   mu: (batch, L, 32) latent means.
    # Returns:
    #   next_latent: (batch, L-1, 32).
    def reward_next_latent(self, z, mu):
        # "direct" prediction: the dream hands the reward network the predicted next MEAN.
        if self.prediction == "direct":
            return mu[:, 1:]
        # "fresh" mode: the real sampled next latent (new noise each frame, like a dream that resamples).
        if self.reward_mode == "fresh":
            return z[:, 1:]
        # "persistent" mode: the real change of the latent mean over each step, shape (batch, L-1, 32).
        real_change = mu[:, 1:] - mu[:, :-1]
        # Add it to the sampled current latent, as the dream does with its predicted change.
        next_latent = z[:, :-1] + real_change
        # Give it back.
        return next_latent

    # What it does:
    #   Predicts the reward with the reward network nu.
    # Inputs:
    #   z: (..., 32).   action: (..., 3).   next_z: (..., 32).   next_h: (..., 256), the memory after the step.
    # Returns:
    #   reward: tensor of shape (...).
    def predict_reward(self, z, action, next_z, next_h):
        # The reward must never train the memory, so we cut the gradient at h (detach).
        next_h_detached = next_h.detach()
        # Repeat the reward setting theta_r for every transition. Shape (..., 2).
        reward_theta = self.reward_theta.expand(z.shape[:-1] + (self.theta_size,))
        # Join the five inputs. Shape (..., 325).
        reward_input = torch.cat([z, action, next_z, next_h_detached, reward_theta], dim=-1)
        # Eq. 11 — run nu and drop the last axis of size 1. Shape (...).
        reward = self.reward_network(reward_input).squeeze(-1)
        # Give the predicted reward back.
        return reward

    # What it does:
    #   The state error of the model on a batch, with the model's stored (or the given) settings and links.
    #   Repair tries to lower this number.
    # Inputs:
    #   batch: dictionary with "z" (batch, L, 32), "mu" (batch, L, 32), "action" (batch, L, 3).
    #   theta: None or a settings table.   link: None or a link tensor.
    #   state: None (memory starts at zero) or a pair (h, c) to start from.   gain: None or a gain tensor (3,).
    # Returns:
    #   error: tensor with one number, the mean squared error of the normalized change.
    def sequence_error(self, batch, theta=None, link=None, state=None, gain=None, offset=None):
        # Start the memory at zero unless a start state was given.
        if state is None:
            state = self.initial_state(batch["z"].shape[0])
        # Inputs are frames 0..L-2 (sampled z and actions).
        changes, hidden, final_state = self.run_sequence(batch["z"][:, :-1], batch["action"][:, :-1], state, theta, link,
                                                         gain=gain, offset=offset)
        # neotm.py line 447 — mean squared error between predicted and real normalized changes.
        error = ((changes - self.change_target(batch["mu"], batch["z"])) ** 2).mean()
        # Give the error back.
        return error

    # What it does:
    #   The training loss on a batch of whole episodes (Eqs. 12 and 13 of the paper).
    # Inputs:
    #   batch: dictionary of tensors with L frames per episode: "z", "mu" (batch, L, 32), "action" (batch, L, 3),
    #     "reward", "reward_mask" (batch, L), "episode_index" (batch,).
    # Returns:
    #   losses: dictionary with "loss", "state_loss" and "reward_loss", each a tensor with one number.
    def sequence_loss(self, batch):
        # neotm.py line 418 — each episode is predicted with its OWN settings. Shape (batch, K + 1, 2).
        theta_table = self.theta_rows(batch["episode_index"])
        # Inputs are frames 0..L-2. During training the links are fixed to link[i] = i.
        input_z = batch["z"][:, :-1]
        input_action = batch["action"][:, :-1]
        state = self.initial_state(input_z.shape[0])
        # The memories at the starts of the multi-step rollouts (random frames, the same for the whole batch).
        keep_states = None
        if self.rollout_loss_on and self.rollout_weight > 0.0:
            keep_states = {}
            last_start = input_z.shape[1] - self.rollout_horizon
            for start in (50 + torch.randperm(last_start - 50)[: self.rollout_starts]).tolist():
                keep_states[start] = None
        changes, hidden, final_state = self.run_sequence(input_z, input_action, state, theta_table, self.link, keep_states)
        # Eq. 12 — squared error of the normalized change of the latent mean. One number.
        state_loss = ((changes - self.change_target(batch["mu"], batch["z"])) ** 2).mean()
        # neotm.py line 427 — the penalty that keeps the per-episode settings small.
        penalty = self.theta_penalty * (theta_table ** 2).mean()
        # Eq. 13 — the reward network gets the REAL next latent (sampled z plus the real change, see
        # reward_next_latent), and h is detached inside predict_reward, so the reward error never reaches
        # the codes, the dynamics networks or the memory.
        predicted_reward = self.predict_reward(input_z, input_action, self.reward_next_latent(batch["z"], batch["mu"]), hidden)
        # The reward received after the actions at frames 0..L-2, and where it is usable. Shape (batch, L-1).
        target_reward = batch["reward"][:, :-1]
        reward_mask = batch["reward_mask"][:, :-1]
        # Mean squared reward error over the usable transitions. One number.
        squared_error = reward_mask * (predicted_reward - target_reward) ** 2
        reward_loss = squared_error.sum() / torch.clamp(reward_mask.sum(), min=1.0)
        # The number to minimize.
        loss = state_loss + penalty + reward_loss
        # The multi-step loss.
        if keep_states is not None:
            loss = loss + self.rollout_weight * self.rollout_loss(batch, keep_states, theta_table)
        losses = {"loss": loss, "state_loss": state_loss, "reward_loss": reward_loss}
        # Give the losses back.
        return losses

    # What it does:
    #   The multi-step loss: from some start frames, the model predicts rollout_horizon steps open loop (its own
    #   predictions are fed back) with the real actions. The error is measured like the held-out test: against the real
    #   latent means, in units of the typical one-step change.
    # Inputs:
    #   batch: dictionary as in sequence_loss.   keep_states: dictionary {start frame: memory (h, c) before that frame}.
    #   theta_table: (batch, K + 1, 2), the settings of every episode.
    # Returns:
    #   A tensor with one number.
    def rollout_loss(self, batch, keep_states, theta_table):
        errors = []
        for start in keep_states:
            # Start from the real latent mean and the memory of the real past.
            state = keep_states[start]
            z = batch["mu"][:, start]
            for k in range(self.rollout_horizon):
                # One step with the model's own prediction.
                change, state = self.forward(z, batch["action"][:, start + k], state, theta_table, self.link)
                z = z + change * self.change_scale
                errors.append((((z - batch["mu"][:, start + k + 1]) / self.change_scale) ** 2).mean())
        return torch.stack(errors).mean()

    # What it does:
    #   Gives the memory h that the controller sees at every frame of a batch of episodes (for probes).
    # Inputs:
    #   batch: dictionary of tensors as in sequence_loss.
    # Returns:
    #   hidden: (batch, L-1, 256); hidden[:, t] is the memory after reading frames 0..t.
    def sequence_hidden(self, batch):
        # Use each episode's own settings, as in training.
        theta_table = self.theta_rows(batch["episode_index"])
        # Roll through frames 0..L-2 from a zero memory.
        state = self.initial_state(batch["z"].shape[0])
        changes, hidden, final_state = self.run_sequence(batch["z"][:, :-1], batch["action"][:, :-1], state,
                                                         theta_table, self.link)
        # Give the memories back.
        return hidden

    # What it does:
    #   The reward error of the model on a batch, with the REAL next latent mean as input (Eq. 13).
    # Inputs:
    #   batch: dictionary with "z", "mu", "action", "reward", "reward_mask" (whole sequences).
    #   state: None (memory starts at zero) or a pair (h, c) to start from.
    # Returns:
    #   error: tensor with one number, the mean squared reward error.
    def sequence_reward_error(self, batch, state=None):
        # Start the memory at zero unless a start state was given.
        if state is None:
            state = self.initial_state(batch["z"].shape[0])
        # Roll through frames 0..L-2 to get the memory after every step. hidden has shape (batch, L-1, 256).
        input_z = batch["z"][:, :-1]
        input_action = batch["action"][:, :-1]
        changes, hidden, final_state = self.run_sequence(input_z, input_action, state)
        # Predict the reward with the real next latent (sampled z plus the real change).
        predicted_reward = self.predict_reward(input_z, input_action, self.reward_next_latent(batch["z"], batch["mu"]), hidden)
        # Mean squared error over the usable transitions.
        reward_mask = batch["reward_mask"][:, :-1]
        squared_error = reward_mask * (predicted_reward - batch["reward"][:, :-1]) ** 2
        error = squared_error.sum() / torch.clamp(reward_mask.sum(), min=1.0)
        # Give the error back.
        return error

    # What it does:
    #   Gives the memory state after reading a whole sequence of real frames (used to build dream starts).
    # Inputs:
    #   z: (batch, T, 32) real latents.   action: (batch, T, 3) real actions.
    #   state: None (memory starts at zero) or a pair (h, c), the memory before the first frame.
    # Returns:
    #   state: pair (h, c), each (batch, 256), the memory after the last frame.
    def sequence_final_state(self, z, action, state=None):
        # The memory starts at zero unless a start state was given.
        if state is None:
            state = self.initial_state(z.shape[0])
        # Roll through the frames with the model's stored settings and links; only the final memory is needed.
        changes, hidden, final_state = self.run_sequence(z, action, state)
        # Give the final memory back.
        return final_state

    # What it does:
    #   Updates the memory with one real (z, action) pair. The controller uses this while driving.
    # Inputs:
    #   z: (batch, 32).   action: (batch, 3).   state: pair (h, c).
    # Returns:
    #   next_state: pair (h, c).
    def observe(self, z, action, state):
        # Run one step with the model's stored settings and links; only the new memory is needed.
        change, next_state = self.forward(z, action, state)
        # Give the new memory back.
        return next_state

    # What it does:
    #   One deterministic step: the predicted next latent mean and the new memory (the WTM's dream step is
    #   already deterministic; this function exists so both memory models can be measured the same way).
    # Inputs:
    #   z: (batch, 32).   action: (batch, 3).   state: pair (h, c), each (batch, 256).
    # Returns:
    #   next_z_mean: (batch, 32).   next_state: pair (h, c).
    def step_mean(self, z, action, state):
        # Predict the normalized change with the stored settings and links.
        change, next_state = self.forward(z, action, state)
        # Eq. 10 — the next latent is the current one plus the change in real units.
        next_z_mean = z + change * self.change_scale
        # Give the prediction and the new memory back.
        return next_z_mean, next_state

    # What it does:
    #   One step of the dream: the mean prediction of the next latent, the predicted reward, the new memory.
    # Inputs:
    #   z: (batch, 32).   action: (batch, 3).   state: pair (h, c).
    # Returns:
    #   next_z: (batch, 32).   reward: (batch,).   next_state: pair (h, c).
    def step(self, z, action, state):
        # Predict the normalized change with the stored settings and links.
        change, next_state = self.forward(z, action, state)
        # Eq. 10 — the next latent is the current one plus the change in real units (a deterministic mean).
        next_z = z + change * self.change_scale
        # Eq. 11 — in the dream, nu receives the PREDICTED next latent and the new memory.
        reward = self.predict_reward(z, action, next_z, next_state[0])
        # Give the results of this dream step back.
        return next_z, reward, next_state


# What it does:
#   Fits only the listed rows of the settings table to data, with everything else fixed (gradient descent).
#   It does not change the model; it returns the fitted table.
# Inputs:
#   model: the WorldTheoryModel.   batch: dictionary with "z", "mu", "action" (sequences in time order).
#   rows: list of whole numbers, the rows of theta that may change (0..K-1 rules, K background).
#   num_steps: integer, gradient steps.   learning_rate: float.
#   state: None or a pair (h, c), the memory at the first transition of the batch.
# Returns:
#   fitted_theta: tensor of shape (K + 1, 2).
def fit_theta(model, batch, rows, num_steps, learning_rate, state=None, bound=None):
    # neotm.py line 461 — a copy of the current settings: the fixed starting point.
    start = model.theta.clone()
    # neotm.py line 463 — a second copy that will be adjusted, with gradients switched on.
    theta = start.clone().requires_grad_(True)
    # neotm.py lines 465-467 — one number per row: 1 for rows being fitted, 0 for fixed rows. Shape (K + 1, 1).
    mask = torch.zeros(model.num_slots + 1, 1, device=start.device)
    mask[rows] = 1.0
    # neotm.py line 470 — Adam that may change only theta, with a large learning rate (few numbers, few steps).
    optimizer = torch.optim.Adam([theta], lr=learning_rate)
    # neotm.py line 473 — repeat the adjustment num_steps times.
    for step_index in range(num_steps):
        # neotm.py line 475 — fixed rows come from start, fitted rows come from theta.
        current_theta = start * (1.0 - mask) + theta * mask
        # neotm.py line 477 — how wrong the model is with these settings.
        loss = model.sequence_error(batch, theta=current_theta, state=state)
        # neotm.py lines 479-485 — one Adam step on theta.
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # Ours: a setting fitted from a few transitions must stay in the range seen in training (bound = None: no limit).
        if bound is not None:
            with torch.no_grad():
                theta.clamp_(-bound, bound)
    # neotm.py line 490 — fitted rows from theta, the rest from start; detach drops the gradient history.
    fitted_theta = start * (1.0 - mask) + theta.detach() * mask
    # Give the fitted table back.
    return fitted_theta


# What it does:
#   Ours: fits the motor knobs (gains) of some action dimensions to the given transitions by gradient descent, with
#   everything else fixed. Like fit_theta, it does not change the model; it returns the fitted gains.
# Inputs:
#   model: the WorldTheoryModel.   batch: dictionary with "z", "mu", "action" (sequences in time order).
#   dimensions: list of whole numbers, the action dimensions whose gain may change.
#   num_steps: integer, gradient steps.   learning_rate: float.
#   state: None or a pair (h, c), the memory at the first transition of the batch.
#   shared: False = each listed dimension gets its own gain; True = one common factor multiplies the gains of all
#   the listed dimensions (every motor weaker by the same amount is then a ONE-number edit).
# Returns:
#   fitted_gain: tensor of shape (3,).
def fit_gain(model, batch, dimensions, num_steps, learning_rate, state=None, shared=False, bound=None):
    # The current knobs: the fixed starting point.
    start = model.gain.clone()
    # One number per dimension: 1 for the dimensions being fitted, 0 for the fixed ones. Shape (3,).
    mask = torch.zeros(model.action_size, device=start.device)
    mask[dimensions] = 1.0
    # What is adjusted: the listed gains themselves, or one common factor that starts at 1.
    if shared:
        factor = torch.ones((), device=start.device, requires_grad=True)
        optimizer = torch.optim.Adam([factor], lr=learning_rate)
    else:
        gain = start.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([gain], lr=learning_rate)
    # Repeat the adjustment num_steps times.
    for step_index in range(num_steps):
        # Fixed dimensions come from start, fitted ones from the adjusted numbers.
        if shared:
            current_gain = start * (1.0 - mask) + start * factor * mask
        else:
            current_gain = start * (1.0 - mask) + gain * mask
        # How wrong the model is with these knobs.
        loss = model.sequence_error(batch, state=state, gain=current_gain)
        # One Adam step.
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # Ours: keep the gains (or the common factor) within the bound (None: no limit; a float: symmetric; a pair
        # (low, high) of tensors: one range per dimension, for one-sided commands such as the car's pedals).
        if bound is not None:
            with torch.no_grad():
                if shared:
                    limit = bound if not isinstance(bound, tuple) else float(bound[1].abs().max())
                    factor.clamp_(-limit, limit)
                elif isinstance(bound, tuple):
                    # The ranges come from the config (CPU tensors): move them to where the gains are.
                    gain.copy_(torch.maximum(torch.minimum(gain, bound[1].to(gain.device)), bound[0].to(gain.device)))
                else:
                    gain.clamp_(-bound, bound)
    # The fitted knobs; detach drops the gradient history.
    if shared:
        fitted_gain = start * (1.0 - mask) + start * factor.detach() * mask
    else:
        fitted_gain = start * (1.0 - mask) + gain.detach() * mask
    # Give them back.
    return fitted_gain


# What it does:
#   Ours: fits the offset knobs of some action dimensions to the given transitions by gradient descent, with
#   everything else fixed (like fit_gain). It does not change the model; it returns the fitted offsets.
# Inputs:
#   model: the WTM.   batch: dictionary of a sequence batch.   dimensions: list of whole numbers.
#   num_steps: integer.   learning_rate: float.   state: None or the memory before the first frame.
#   bound: None or a float: the offsets stay within [-bound, bound] (the command range is [-1, 1]).
# Returns:
#   fitted_offset: tensor of shape (action_size,).
def fit_offset(model, batch, dimensions, num_steps, learning_rate, state=None, bound=None):
    start = model.offset.clone()
    mask = torch.zeros(model.action_size, device=start.device)
    mask[dimensions] = 1.0
    offset = start.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([offset], lr=learning_rate)
    for step_index in range(num_steps):
        current_offset = start * (1.0 - mask) + offset * mask
        loss = model.sequence_error(batch, state=state, offset=current_offset)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if bound is not None:
            with torch.no_grad():
                if isinstance(bound, tuple):
                    # The ranges come from the config (CPU tensors): move them to where the offsets are.
                    offset.copy_(torch.maximum(torch.minimum(offset, bound[1].to(offset.device)), bound[0].to(offset.device)))
                else:
                    offset.clamp_(-bound, bound)
    fitted_offset = start * (1.0 - mask) + offset.detach() * mask
    return fitted_offset


# What it does:
#   Makes the saved weights of an older World Theory Model loadable: checkpoints from before the motor knobs have no
#   "gain" entry, so the knobs of the model being loaded (all 1, "as trained") are used for it.
# Inputs:
#   model: the freshly built WorldTheoryModel.   state_dict: the saved weights (changed in place).
# Returns:
#   The same state_dict.
def complete_state_dict(model, state_dict):
    if "gain" not in state_dict:
        state_dict["gain"] = model.state_dict()["gain"].clone()
    # Checkpoints from before the offset knobs have no "offset" entry: all 0, "as trained".
    if "offset" not in state_dict:
        state_dict["offset"] = model.state_dict()["offset"].clone()
    for name in ["command_low", "command_high"]:
        if name not in state_dict:
            state_dict[name] = model.state_dict()[name].clone()
    return state_dict


# What it does:
#   Switches the gradients of every parameter of the model off (after training, everything is frozen).
# Inputs:
#   model: the WorldTheoryModel.
# Returns: nothing.
def freeze_model(model):
    # Go through every parameter.
    for parameter in model.parameters():
        # neotm.py lines 777-778 — freeze it; each repair stage switches on only what it needs.
        parameter.requires_grad_(False)


# What it does:
#   The step after training (paper, "After training"): freeze the model, fit ONE settings table to
#   normal-world data by gradient descent from zero, and record the noise floors epsilon_0.
# Inputs:
#   model: the trained WorldTheoryModel (on the device).   fit_config: the "fit_theta" config section.
#   normal_series: dictionary from load_series with episodes from the NORMAL world (CarRacingWM-v0).
#   make_sequence_batch: the batch function.   device: torch.device.   log_message: the printing helper.
# Returns: nothing (it sets model.theta, model.epsilon_0 and model.epsilon_0_reward).
def finish_training(model, fit_config, normal_series, make_sequence_batch, device, log_message):
    # Paper: the codes and all networks are frozen, and the per-episode settings are no longer used.
    freeze_model(model)
    # The normal-world episodes used for fitting and the held-out ones used for the noise floor.
    fit_indices = np.where(~normal_series["is_heldout"])[0]
    heldout_indices = np.where(normal_series["is_heldout"])[0]
    fit_batch = make_sequence_batch(normal_series, fit_indices, device)
    heldout_batch = make_sequence_batch(normal_series, heldout_indices, device)
    # The error in the normal world before fitting (settings all zero).
    with torch.no_grad():
        error_before = model.sequence_error(heldout_batch).item()
    # Paper: fit a single setting by gradient descent from zero with everything else fixed.
    # All rows may change: the K rule rows and the background row.
    all_rows = list(range(model.num_slots + 1))
    model.theta = fit_theta(model, fit_batch, all_rows, fit_config["num_steps"], fit_config["learning_rate"])
    # Paper: the errors on held-out normal-world transitions give the noise floors.
    with torch.no_grad():
        error_after = model.sequence_error(heldout_batch).item()
        # The reward error with the real next latent mean (Eq. 13), on the held-out episodes.
        reward_error = model.sequence_reward_error(heldout_batch).item()
    # Store the noise floors in the model, so they are saved with it.
    model.epsilon_0.fill_(error_after)
    model.epsilon_0_reward.fill_(reward_error)
    # Report the numbers.
    log_message("WTM after training: normal-world held-out state error " + str(round(error_before, 5))
                + " with zero settings -> " + str(round(error_after, 5)) + " with the fitted settings (epsilon_0); "
                + "reward error " + str(round(reward_error, 5)) + " (epsilon_0 reward); theta = "
                + str(model.theta.cpu().numpy().round(3).tolist()))


# What it does:
#   Loads a trained World Theory Model from the checkpoint written by scripts/04_train_memory.py.
# Inputs:
#   path: string, the checkpoint file (memory.pt).   device: the torch.device to load onto.
# Returns:
#   model: the WorldTheoryModel with the trained weights, settings and links, on the device.
def load_memory_model(path, device):
    # Read the checkpoint (weights and config) onto the device.
    checkpoint = torch.load(path, map_location=device)
    # The number of training episodes is the first size of the per-episode settings table.
    num_episodes = checkpoint["state_dict"]["theta_per_episode"].shape[0]
    # The change scale is saved inside the weights; turn it into a numpy array of shape (32,).
    change_scale = checkpoint["state_dict"]["change_scale"].cpu().numpy()
    # Build a WTM with the saved config.
    model = WorldTheoryModel(checkpoint["model_config"], num_episodes, change_scale)
    # Copy the trained weights, the settings theta, the links, the motor knobs and the noise floors into it.
    model.load_state_dict(complete_state_dict(model, checkpoint["state_dict"]))
    # Move it to the device.
    model = model.to(device)
    # After training everything is frozen (repair switches on only what it needs).
    freeze_model(model)
    # Give the model back.
    return model


# What it does:
#   Saves a World Theory Model with its config, in the format load_memory_model reads.
# Inputs:
#   model: the WorldTheoryModel.   path: string, the checkpoint file.
# Returns: nothing.
def save_memory_model(model, path):
    # Collect the weights (with settings, links and noise floors), the config and the algorithm name.
    checkpoint = {"state_dict": model.state_dict(), "model_config": model.config, "algo": "world_theory_model"}
    # Save it.
    torch.save(checkpoint, path)


# What it does:
#   Measures the two held-out errors of Phase 2 on a batch of whole episodes from the changed world.
# Inputs:
#   model: the WorldTheoryModel.   batch: dictionary from make_sequence_batch (held-out episodes).
#   rollout_config: dictionary with "horizon", "start_every", "first_start" (the "heldout_rollout" config section).
# Returns:
#   errors: dictionary of floats: "state_error" (fair 1-step error, see rollout_state_errors),
#   "rollout_error" (fair H-step error), "native_error" (the model's own measure: squared error of the
#   predicted normalized change over whole sequences), "reward_error".
def heldout_errors(model, batch, rollout_config):
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # The WTM's own measure: the error of the predicted normalized change.
        native_error = model.sequence_error(batch).item()
        # The reward error with the real next latent.
        reward_error = model.sequence_reward_error(batch).item()
    # The fair errors, measured the same way for both memory models.
    one_step_error, rollout_error = rollout_state_errors(model, batch, model.change_scale, rollout_config["horizon"],
                                                         rollout_config["start_every"], rollout_config["first_start"])
    # Give all numbers back.
    return {"state_error": one_step_error, "rollout_error": rollout_error, "native_error": native_error,
            "reward_error": reward_error}


# What it does:
#   Collects the inputs and targets of the reward network for many episodes, with the dynamics frozen.
#   Used by refit_reward_network, so the slow roll through the episodes is done only once per pass.
# Inputs:
#   model: the WorldTheoryModel.   series: dictionary from load_series.   episode_indices: numpy array.
#   make_sequence_batch: the batch function.   device: torch.device.
# Returns:
#   inputs: tensor (rows, 323): [z_t, a_t, next latent, h_{t+1}] of every transition.
#   targets: tensor (rows,), the reward received.
def collect_reward_data(model, series, episode_indices, make_sequence_batch, device):
    # Lists for the inputs and targets of each chunk of episodes.
    input_list = []
    target_list = []
    # Go through the episodes in chunks of 100.
    for start in range(0, len(episode_indices), 100):
        # Build the batch of this chunk (a fresh z is sampled).
        chunk_indices = episode_indices[start: start + 100]
        batch = make_sequence_batch(series, chunk_indices, device)
        # The dynamics are frozen, so no gradients are needed here.
        with torch.no_grad():
            # Roll through each episode with its own settings, as in training. hidden: (chunk, L-1, 256).
            theta_table = model.theta_rows(batch["episode_index"])
            state = model.initial_state(len(chunk_indices))
            changes, hidden, final_state = model.run_sequence(batch["z"][:, :-1], batch["action"][:, :-1], state,
                                                              theta_table, model.link)
            # The next latent the reward network is trained on. Shape (chunk, L-1, 32).
            next_latent = model.reward_next_latent(batch["z"], batch["mu"])
        # Join [z_t, a_t, next latent, h_{t+1}] and flatten episodes and time into rows. Shape (rows, 323).
        inputs = torch.cat([batch["z"][:, :-1], batch["action"][:, :-1], next_latent, hidden], dim=-1)
        input_list.append(inputs.reshape(-1, inputs.shape[-1]))
        # The rewards as rows. Shape (rows,).
        target_list.append(batch["reward"][:, :-1].reshape(-1))
    # Glue the chunks together and give them back.
    return torch.cat(input_list, dim=0), torch.cat(target_list, dim=0)


# What it does:
#   Trains ONLY the reward network and the reward setting again, with everything else frozen.
#   The reward network never influences the dynamics (its input h is detached), so this gives the same
#   model as training it this way from the start, without repeating the slow dynamics training.
# Inputs:
#   model: the trained WorldTheoryModel (on the device).   series: dictionary from load_series.
#   train_indices: numpy array of training episode numbers.   refit_config: the "reward_refit" config section.
#   make_sequence_batch: the batch function.   device: torch.device.   log_message: the printing helper.
# Returns: nothing (the reward network and reward setting are changed in place).
def refit_reward_network(model, series, train_indices, refit_config, make_sequence_batch, device, log_message):
    # Freeze everything, then switch on only the reward network and the reward setting.
    freeze_model(model)
    parameters = [model.reward_theta]
    for parameter in model.reward_network.parameters():
        parameters.append(parameter)
    for parameter in parameters:
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(parameters, lr=refit_config["learning_rate"])
    # Go through several passes; each pass samples fresh z for every frame.
    for pass_index in range(refit_config["num_passes"]):
        # Collect the reward network's inputs and targets for all training episodes (the slow part).
        inputs, targets = collect_reward_data(model, series, train_indices, make_sequence_batch, device)
        # Many quick gradient steps on random rows of this pass.
        for step_index in range(refit_config["steps_per_pass"]):
            # Pick random rows.
            rows = torch.randint(0, inputs.shape[0], (refit_config["batch_rows"],), device=device)
            # Add the reward setting to the inputs, as predict_reward does. Shape (rows, 325).
            reward_theta = model.reward_theta.expand(refit_config["batch_rows"], model.theta_size)
            predicted = model.reward_network(torch.cat([inputs[rows], reward_theta], dim=-1)).squeeze(-1)
            # Eq. 13 — mean squared reward error.
            loss = ((predicted - targets[rows]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # Report the loss at the end of each pass.
        log_message("reward refit pass " + str(pass_index + 1) + "/" + str(refit_config["num_passes"])
                    + " last minibatch reward loss " + str(round(loss.item(), 4)))
    # Freeze everything again.
    freeze_model(model)


# What it does:
#   The FAIR held-out state errors, measured the same way for both memory models: from the same inputs
#   (the real latent mean mu_t and the memory built from the real past), each model predicts the next latent MEAN
#   deterministically, open loop, for H steps with the real actions. The error at each step is the
#   squared distance to the real latent mean mu_{t+k}, in units of the typical one-step change.
#   (The models' own training losses are not comparable: the WTM is scored on the CHANGE of the mean, which
#   gives it the true base for free, while the MDN-RNN must recover the absolute next mean from a noisy z_t.)
#   (A separate, identical copy of this function lives in algorithms/world_models/memory/mdn_rnn.py.)
# Inputs:
#   model: a memory model with step_mean and sequence_final_state.   batch: dictionary from make_sequence_batch.
#   change_scale: tensor (32,).   horizon: integer H (10).   start_every: integer, a rollout starts every this
#   many frames (50).   first_start: integer, the first start frame (50, after CarRacing's zoom-in).
# Returns:
#   one_step_error: float, the error after 1 step.   rollout_error: float, the mean error over the H steps.
def rollout_state_errors(model, batch, change_scale, horizon, start_every, first_start):
    # The number of frames per episode.
    num_frames = batch["z"].shape[1]
    # Lists for the errors of every start, each a tensor of shape (H,).
    error_curves = []
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Go through the start frames.
        for start in range(first_start, num_frames - horizon, start_every):
            # The memory after reading the real frames 0..start-1 with their real actions.
            state = model.sequence_final_state(batch["z"][:, :start], batch["action"][:, :start])
            # The rollout starts from the real latent MEAN of the start frame. (Starting from the sampled latent
            # made the WTM's error pure VAE noise, because its prediction z + change keeps the start noise while the
            # MDN-RNN's mixture mean averages it out; from the mean both models answer the same question.)
            z = batch["mu"][:, start]
            # Errors at each of the H steps.
            step_errors = []
            for k in range(horizon):
                # One deterministic step with the real action of frame start + k.
                z, state = model.step_mean(z, batch["action"][:, start + k], state)
                # Squared error against the real latent mean of frame start + k + 1, in change units.
                normalized = (z - batch["mu"][:, start + k + 1]) / change_scale
                step_errors.append((normalized ** 2).mean())
            error_curves.append(torch.stack(step_errors))
    # Average the curves over the starts: shape (H,).
    mean_curve = torch.stack(error_curves).mean(dim=0)
    # Give the 1-step error and the mean over the horizon back.
    return mean_curve[0].item(), mean_curve.mean().item()
