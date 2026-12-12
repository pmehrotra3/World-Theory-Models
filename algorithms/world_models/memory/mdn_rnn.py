# What this file is for:
#   M, the memory model of World Models: an LSTM with a mixture-density output (MDN-RNN).
#   It predicts the next latent vector z from the current z and the action.
#   It also has an optional reward head (OFF in the faithful port, ON in the controlled comparison).
# Which official file it ports:
#   Port of WorldModelsExperiments/carracing/rnn/rnn.py (class MDNRNN) and the sampling in dream_env.py.
# Which scripts use it:
#   scripts/01_collect.py (random policy), scripts/04_train_memory.py, scripts/05_train_controller.py,
#   scripts/06_evaluate_controller.py, scripts/07_adapt.py, algorithms/world_models/dream_env.py, tests/test_port.py.

# math gives us the constant pi.
import math
# torch is PyTorch: tensors and automatic gradients.
import torch
# torch.nn holds the neural network layers.
import torch.nn as nn

# The base class (interface) of the memory model: initial_state, step, sequence_loss, sequence_hidden.
from algorithms.world_models.dream_env import MemoryModel

# Official: rnn/rnn.py line 134 — log(sqrt(2 * pi)), a constant in the log of a normal density.
LOG_SQRT_TWO_PI = math.log(math.sqrt(2.0 * math.pi))


# What it is:
#   The MDN-RNN. Its memory state is a pair (h, c), each a tensor of shape (batch, 256).
class MDNRNN(MemoryModel):

    # What it does:
    #   Creates the LSTM, the mixture output layer and (optionally) the reward head.
    # Inputs:
    #   config: dictionary, the "mdn_rnn" section of configs/<environment>/world_models.yaml.
    # Returns:
    #   Nothing (it builds the object).
    def __init__(self, config):
        # Let nn.Module set itself up.
        super().__init__()
        # Remember the config, so the model can be saved and rebuilt later.
        self.config = config
        # Official: rnn_train.py line 41 — size of the latent vector (32).
        self.z_size = config["z_size"]
        # Official: rnn_train.py line 40 — size of the action (3), so the input is 32 + 3 = 35.
        self.action_size = config["action_size"]
        # Official: rnn_train.py line 42 — number of LSTM units (256).
        self.rnn_size = config["rnn_size"]
        # Official: rnn_train.py line 45 — number of Gaussians per latent dimension (5).
        self.num_mixture = config["num_mixture"]
        # Temperature used when the dream samples the next z (official dream_env.py line 49 uses 0.7).
        self.temperature = config["dream_temperature"]
        # Whether the optional reward head exists (not in the official code).
        self.use_reward_head = config["use_reward_head"]
        # Which real next latent the reward head is trained on: "sampled" (z) or "mean" (mu).
        self.reward_head_next_latent = config["reward_head_next_latent"]
        # Official: rnn/rnn.py lines 88-99, 126 — one LSTM layer, no layer norm, no dropout.
        # batch_first=True means inputs have shape (batch, time, 35).
        self.lstm = nn.LSTM(self.z_size + self.action_size, self.rnn_size, batch_first=True)
        # Official: rnn/rnn.py line 120 — NOUT = 32 * 5 * 3 = 480 outputs: for EACH latent dimension,
        # 5 mixture logits, 5 means and 5 log-stds.
        self.output_layer = nn.Linear(self.rnn_size, self.z_size * self.num_mixture * 3)
        # Check whether the reward head is switched on.
        if self.use_reward_head:
            # Input of the reward head: [z_t (32), a_t (3), next z (32), h_{t+1} (256)] = 323 numbers.
            reward_input_size = self.z_size + self.action_size + self.z_size + self.rnn_size
            # Hidden units of the reward head (config value).
            hidden_size = config["reward_head_hidden_size"]
            # The reward head: an MLP with 2 hidden layers and SiLU (same shape as the WTM reward network).
            self.reward_head = nn.Sequential(
                nn.Linear(reward_input_size, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, 1),
            )
        # Optional multi-step loss (not in the official code): the error of open-loop rollouts of the model's own
        # predictions, the same loss as in the World Theory Model. It needs the typical one-step change of each latent
        # mean, rollout_scale, which only scripts/04_train_memory.py sets; without it the loss is off.
        self.rollout_weight = 0.0
        self.rollout_horizon = 0
        self.rollout_starts = 0
        if "rollout_weight" in config:
            self.rollout_weight = config["rollout_weight"]
            self.rollout_horizon = config["rollout_horizon"]
            self.rollout_starts = config["rollout_starts"]
        self.rollout_scale = None
        # Start the weights the way the TensorFlow code does (see the function below).
        self.initialize_like_tensorflow(config["forget_bias"])

    # What it does:
    #   Sets the starting weights like the TensorFlow code: Glorot-uniform weights, one LSTM bias that
    #   starts at zero, and a forget-gate bias of 1.0.
    # Inputs:
    #   forget_bias: float, the value added to the forget gate (1.0).
    # Returns: nothing (it changes the weights in place).
    def initialize_like_tensorflow(self, forget_bias):
        # TensorFlow's default initializer for the LSTM kernel is glorot_uniform (xavier_uniform).
        nn.init.xavier_uniform_(self.lstm.weight_ih_l0)
        # The same for the part of the kernel that reads the previous h.
        nn.init.xavier_uniform_(self.lstm.weight_hh_l0)
        # TensorFlow's LSTM has ONE bias vector; PyTorch has two that are added together.
        # We keep the first one and switch the second one off below, so the two models match exactly.
        nn.init.zeros_(self.lstm.bias_ih_l0)
        # Set the second bias to zero.
        nn.init.zeros_(self.lstm.bias_hh_l0)
        # Freeze the second bias at zero so it is never trained.
        self.lstm.bias_hh_l0.requires_grad_(False)
        # We only overwrite values, so no gradients are needed.
        with torch.no_grad():
            # PyTorch orders the LSTM gates as (input, forget, cell, output), each with rnn_size numbers.
            # Official: TensorFlow's LayerNormBasicLSTMCell adds forget_bias=1.0 to the forget gate at
            # run time. We store that 1.0 inside the bias, which gives the same result.
            self.lstm.bias_ih_l0[self.rnn_size: 2 * self.rnn_size].fill_(forget_bias)
        # Official: rnn/rnn.py line 123 — output_w uses TensorFlow's default glorot_uniform.
        nn.init.xavier_uniform_(self.output_layer.weight)
        # Start the output bias at zero.
        nn.init.zeros_(self.output_layer.bias)

    # What it does:
    #   Gives the memory state at the start of an episode: all zeros.
    # Inputs:
    #   batch_size: integer, the number of parallel episodes.
    # Returns:
    #   state: pair (h, c), each a tensor of zeros with shape (batch, 256).
    def initial_state(self, batch_size):
        # Official: rnn/rnn.py line 118 — the memory starts at zero for every sequence.
        # Find the device (CPU or GPU) the model lives on, so the state is created there too.
        device = self.output_layer.weight.device
        # h has shape (batch, 256).
        h = torch.zeros(batch_size, self.rnn_size, device=device)
        # c has shape (batch, 256).
        c = torch.zeros(batch_size, self.rnn_size, device=device)
        # Give the pair back.
        return (h, c)

    # What it does:
    #   Runs the LSTM over a sequence of inputs.
    # Inputs:
    #   z: tensor of shape (batch, time, 32).   action: tensor of shape (batch, time, 3).
    #   state: pair (h, c), each of shape (batch, 256), the memory before the first input.
    # Returns:
    #   lstm_output: tensor of shape (batch, time, 256), the hidden state h after each input.
    #   next_state: pair (h, c), each of shape (batch, 256), the memory after the last input.
    def run_lstm(self, z, action, state):
        # Official: rnn_train.py line 90 — the input is [z, a]. lstm_input has shape (batch, time, 35).
        lstm_input = torch.cat([z, action], dim=2)
        # PyTorch's LSTM wants the state with an extra first axis: shape (1, batch, 256).
        h_in = state[0].unsqueeze(0)
        # The same for the cell state c.
        c_in = state[1].unsqueeze(0)
        # Official: rnn/rnn.py line 126 — run the LSTM. lstm_output has shape (batch, time, 256).
        lstm_output, state_out = self.lstm(lstm_input, (h_in, c_in))
        # Remove the extra first axis again: h has shape (batch, 256).
        h_out = state_out[0].squeeze(0)
        # The same for the cell state c.
        c_out = state_out[1].squeeze(0)
        # Give the outputs and the new memory back.
        return lstm_output, (h_out, c_out)

    # What it does:
    #   Turns LSTM outputs into the parameters of the mixture of Gaussians for the next z.
    # Inputs:
    #   lstm_output: tensor of shape (..., 256) (any leading axes, e.g. (batch, time, 256)).
    # Returns:
    #   logmix, mean, logstd: three tensors of shape (..., 32, 5): for each latent dimension,
    #   5 normalized log mixture weights, 5 means and 5 log standard deviations.
    def mixture_parameters(self, lstm_output):
        # Official: rnn/rnn.py line 130 — linear layer. output has shape (..., 480).
        output = self.output_layer(lstm_output)
        # Remember the leading axes (for example (batch, time)).
        leading_shape = output.shape[:-1]
        # Official: rnn/rnn.py line 131 — reshape to groups of KMIX * 3 = 15: shape (..., 32, 15).
        output = output.reshape(leading_shape + (self.z_size, self.num_mixture * 3))
        # Official: rnn/rnn.py line 145 — split each group of 15 into 3 parts of 5.
        # logmix has shape (..., 32, 5): the mixture logits.
        logmix = output[..., 0: self.num_mixture]
        # mean has shape (..., 32, 5): the means of the 5 Gaussians.
        mean = output[..., self.num_mixture: 2 * self.num_mixture]
        # logstd has shape (..., 32, 5): the log standard deviations of the 5 Gaussians.
        logstd = output[..., 2 * self.num_mixture: 3 * self.num_mixture]
        # Official: rnn/rnn.py line 146 — normalize the logits per dimension (a log-softmax).
        logmix = logmix - torch.logsumexp(logmix, dim=-1, keepdim=True)
        # Give the three parts back.
        return logmix, mean, logstd

    # What it does:
    #   The MDN loss: the mean negative log-likelihood of the target under the mixture.
    # Inputs:
    #   logmix, mean, logstd: tensors of shape (..., 32, 5).
    #   target: tensor of shape (..., 32), the real next z.
    # Returns:
    #   A tensor with one number.
    def mixture_negative_log_likelihood(self, logmix, mean, logstd, target):
        # Give the target one more axis so it lines up with the 5 Gaussians: shape (..., 32, 1).
        target = target.unsqueeze(-1)
        # Official: rnn/rnn.py line 137 — log of the normal density of the target under each Gaussian.
        # log_normal has shape (..., 32, 5).
        log_normal = -0.5 * ((target - mean) / torch.exp(logstd)) ** 2 - logstd - LOG_SQRT_TWO_PI
        # Official: rnn/rnn.py line 140 — add the log mixture weights.
        log_weighted = logmix + log_normal
        # Official: rnn/rnn.py line 141 — log-sum-exp over the 5 Gaussians. Shape (..., 32).
        log_likelihood = torch.logsumexp(log_weighted, dim=-1)
        # Official: rnn/rnn.py line 142 — minus the mean over batch, time and the 32 dimensions.
        loss = -log_likelihood.mean()
        # Give the loss back.
        return loss

    # What it does:
    #   Updates the memory with one real (z, action) pair. The controller uses this while driving.
    # Inputs:
    #   z: tensor of shape (batch, 32).   action: tensor of shape (batch, 3).
    #   state: pair (h, c), each of shape (batch, 256).
    # Returns:
    #   next_state: pair (h, c), each of shape (batch, 256).
    def observe(self, z, action, state):
        # Official: rnn/rnn.py lines 307-310 (rnn_next_state) — feed one step [z, a] to the LSTM.
        # We add a time axis of length 1: shapes (batch, 1, 32) and (batch, 1, 3).
        lstm_output, next_state = self.run_lstm(z.unsqueeze(1), action.unsqueeze(1), state)
        # Give the new memory back.
        return next_state

    # What it does:
    #   Samples the next z from the mixture at the model's temperature.
    # Inputs:
    #   logmix, mean, logstd: tensors of shape (batch, 32, 5).
    # Returns:
    #   next_z: tensor of shape (batch, 32).
    def sample_next_z(self, logmix, mean, logstd):
        # Official: dream_env.py lines 89-92 — divide the logits by the temperature and take a softmax.
        # mixture_probabilities has shape (batch, 32, 5).
        mixture_probabilities = torch.softmax(logmix / self.temperature, dim=-1)
        # Flatten to one row per (episode, latent dimension): shape (batch * 32, 5).
        flat_probabilities = mixture_probabilities.reshape(-1, self.num_mixture)
        # Official: dream_env.py lines 97-99 — pick one of the 5 Gaussians for each latent dimension.
        # chosen_index has shape (batch * 32, 1).
        chosen_index = torch.multinomial(flat_probabilities, num_samples=1)
        # Reshape the picks to (batch, 32, 1) so they can select from mean and logstd.
        chosen_index = chosen_index.reshape(mean.shape[0], self.z_size, 1)
        # Official: dream_env.py line 100 — the mean of the chosen Gaussian. Shape (batch, 32).
        chosen_mean = torch.gather(mean, 2, chosen_index).squeeze(2)
        # Official: dream_env.py line 101 — the log-std of the chosen Gaussian. Shape (batch, 32).
        chosen_logstd = torch.gather(logstd, 2, chosen_index).squeeze(2)
        # Official: dream_env.py line 103 — Gaussian noise scaled by sqrt(temperature). Shape (batch, 32).
        noise = torch.randn_like(chosen_mean) * math.sqrt(self.temperature)
        # Official: dream_env.py line 104 — next z = mean + std * noise. Shape (batch, 32).
        next_z = chosen_mean + torch.exp(chosen_logstd) * noise
        # Give the sampled next z back.
        return next_z

    # What it does:
    #   One deterministic step: the MEAN of the mixture as the next latent (no sampling), plus the new
    #   memory. Used to measure prediction errors in the same way for both memory models.
    # Inputs:
    #   z: (batch, 32).   action: (batch, 3).   state: pair (h, c), each (batch, 256).
    # Returns:
    #   next_z_mean: (batch, 32).   next_state: pair (h, c).
    def step_mean(self, z, action, state):
        # Run the LSTM one step on [z, a]. lstm_output has shape (batch, 1, 256).
        lstm_output, next_state = self.run_lstm(z.unsqueeze(1), action.unsqueeze(1), state)
        # The mixture for the next z. Each part has shape (batch, 32, 5).
        logmix, mean, logstd = self.mixture_parameters(lstm_output.squeeze(1))
        # The mean of the mixture: the weights times the means, summed over the 5 Gaussians. Shape (batch, 32).
        next_z_mean = (torch.exp(logmix) * mean).sum(dim=-1)
        # Give the mean prediction and the new memory back.
        return next_z_mean, next_state

    # What it does:
    #   Predicts the reward with the reward head.
    # Inputs:
    #   z: (..., 32) current latent.   action: (..., 3).   next_z: (..., 32) next latent.
    #   next_h: (..., 256), the LSTM output after reading (z, action).
    # Returns:
    #   reward: tensor of shape (...), one predicted reward per transition.
    def predict_reward(self, z, action, next_z, next_h):
        # The reward must never train the memory, so we cut the gradient at h (detach).
        next_h_detached = next_h.detach()
        # Put the four inputs side by side. reward_input has shape (..., 323).
        reward_input = torch.cat([z, action, next_z, next_h_detached], dim=-1)
        # Run the MLP and drop the last axis of size 1. reward has shape (...).
        reward = self.reward_head(reward_input).squeeze(-1)
        # Give the predicted reward back.
        return reward

    # What it does:
    #   One step of the dream: samples the next z, predicts the reward, and updates the memory.
    # Inputs:
    #   z: tensor of shape (batch, 32).   action: tensor of shape (batch, 3).
    #   state: pair (h, c), each of shape (batch, 256).
    # Returns:
    #   next_z: (batch, 32).   reward: (batch,) (zeros if the reward head is off).   next_state: pair (h, c).
    def step(self, z, action, state):
        # Official: dream_env.py lines 84-86 — run the LSTM one step on [z, a].
        # lstm_output has shape (batch, 1, 256).
        lstm_output, next_state = self.run_lstm(z.unsqueeze(1), action.unsqueeze(1), state)
        # Remove the time axis of length 1. next_h has shape (batch, 256).
        next_h = lstm_output.squeeze(1)
        # Get the mixture for the next z. Each part has shape (batch, 32, 5).
        logmix, mean, logstd = self.mixture_parameters(next_h)
        # Sample the next z of shape (batch, 32).
        next_z = self.sample_next_z(logmix, mean, logstd)
        # Check whether the reward head is switched on.
        if self.use_reward_head:
            # Predict the reward from (z, a, next z, next h). Shape (batch,).
            reward = self.predict_reward(z, action, next_z, next_h)
        else:
            # Official: dream_env.py line 113 — the official dream has no reward (always 0).
            reward = torch.zeros(z.shape[0], device=z.device)
        # Give the results of this dream step back.
        return next_z, reward, next_state

    # What it does:
    #   Computes the training loss on a batch of whole episodes (teacher forcing).
    # Inputs:
    #   batch: dictionary of tensors with L frames per episode (L = 1000):
    #     "z": (batch, L, 32) sampled latents,   "mu": (batch, L, 32) latent means,
    #     "action": (batch, L, 3),               "reward": (batch, L) reward received after each action,
    #     "reward_mask": (batch, L), 1 where the reward is usable.
    #   state: None (memory starts at zero) or a pair (h, c), the memory at the first frame.
    #   target_latent: "sampled" (official) or "mean" (the latent means; used when adapting).
    # Returns:
    #   losses: dictionary with "loss", "state_loss" and "reward_loss", each a tensor with one number.
    def sequence_loss(self, batch, state=None, target_latent="sampled"):
        # Official: rnn_train.py line 90 — inputs are frames 0..L-2. input_z has shape (batch, L-1, 32).
        input_z = batch["z"][:, :-1, :]
        # The actions taken at frames 0..L-2. input_action has shape (batch, L-1, 3).
        input_action = batch["action"][:, :-1, :]
        # Official: rnn_train.py line 91 — targets are the sampled z of frames 1..L-1 (teacher forcing).
        target_z = batch["z"][:, 1:, :]
        # Ours, adaptation only: target_latent "mean" trains on the latent MEANS of frames 1..L-1 instead, the
        # same clean targets the World Theory Model adapts on (few transitions must not be spent on VAE noise).
        if target_latent == "mean":
            target_z = batch["mu"][:, 1:, :]
        # Official: rnn/rnn.py line 118 — the memory starts at zero for every sequence.
        # (Phase 2 passes the stored memory of the first transition instead: state is then not None.)
        if state is None:
            state = self.initial_state(input_z.shape[0])
        # Run the LSTM over the whole sequence. lstm_output has shape (batch, L-1, 256).
        keep_states = None
        if self.rollout_scale is not None and self.rollout_weight > 0.0:
            # With the multi-step loss, run it in pieces so that the memory at every rollout start is known (the result
            # is the same). The starts are random frames, the same for the whole batch.
            keep_states = {}
            last_start = input_z.shape[1] - self.rollout_horizon
            starts = sorted((50 + torch.randperm(last_start - 50)[: self.rollout_starts]).tolist())
            pieces = []
            position = 0
            for start in starts:
                piece, state = self.run_lstm(input_z[:, position: start], input_action[:, position: start], state)
                pieces.append(piece)
                keep_states[start] = state
                position = start
            piece, final_state = self.run_lstm(input_z[:, position:], input_action[:, position:], state)
            pieces.append(piece)
            lstm_output = torch.cat(pieces, dim=1)
        else:
            lstm_output, final_state = self.run_lstm(input_z, input_action, state)
        # Get the mixture for every step. Each part has shape (batch, L-1, 32, 5).
        logmix, mean, logstd = self.mixture_parameters(lstm_output)
        # Official: rnn/rnn.py lines 158-160 — the MDN loss. One number.
        state_loss = self.mixture_negative_log_likelihood(logmix, mean, logstd, target_z)
        # Check whether the reward head is switched on.
        if self.use_reward_head:
            # Choose which real next latent the reward head is trained on (config value).
            if self.reward_head_next_latent == "sampled":
                # The SAMPLED next z, the same kind of latent the dream gives it (an MDN sample).
                next_latent = target_z
            else:
                # The real next latent MEAN (does not match what the dream gives it).
                next_latent = batch["mu"][:, 1:, :]
            # Predict the reward of every transition. Shape (batch, L-1).
            predicted_reward = self.predict_reward(input_z, input_action, next_latent, lstm_output)
            # The reward really received after the actions at frames 0..L-2. Shape (batch, L-1).
            target_reward = batch["reward"][:, :-1]
            # 1 where the reward is usable, 0 after the car left the playfield. Shape (batch, L-1).
            reward_mask = batch["reward_mask"][:, :-1]
            # Squared error of the reward, set to 0 where the mask is 0. Shape (batch, L-1).
            squared_error = reward_mask * (predicted_reward - target_reward) ** 2
            # Mean squared error over the usable transitions. One number.
            reward_loss = squared_error.sum() / torch.clamp(reward_mask.sum(), min=1.0)
        else:
            # Without a reward head there is no reward loss (a zero on the same device as the state loss).
            reward_loss = torch.zeros((), device=state_loss.device)
        # The number to minimize: state loss plus reward loss. (h is detached in the reward head, so the
        # reward loss only trains the reward head and never changes the LSTM.)
        loss = state_loss + reward_loss
        # The multi-step loss.
        if keep_states is not None:
            loss = loss + self.rollout_weight * self.rollout_loss(batch, keep_states)
        # Collect the three numbers in a dictionary.
        losses = {"loss": loss, "state_loss": state_loss, "reward_loss": reward_loss}
        # Give the losses back.
        return losses

    # What it does:
    #   The multi-step loss: from some start frames, the model predicts rollout_horizon steps open loop (the mean of its
    #   mixture is fed back) with the real actions. The error is measured like the held-out test: against the real
    #   latent means, in units of the typical one-step change.
    # Inputs:
    #   batch: dictionary as in sequence_loss.   keep_states: dictionary {start frame: memory (h, c) before that frame}.
    # Returns:
    #   A tensor with one number.
    def rollout_loss(self, batch, keep_states):
        errors = []
        for start in keep_states:
            # Start from the real latent mean and the memory of the real past.
            state = keep_states[start]
            z = batch["mu"][:, start]
            for k in range(self.rollout_horizon):
                # One step with the model's own prediction.
                z, state = self.step_mean(z, batch["action"][:, start + k], state)
                errors.append((((z - batch["mu"][:, start + k + 1]) / self.rollout_scale) ** 2).mean())
        return torch.stack(errors).mean()

    # What it does:
    #   Gives the memory h that the controller sees at every frame of a batch of episodes.
    # Inputs:
    #   batch: dictionary of tensors as in sequence_loss.
    # Returns:
    #   hidden: tensor of shape (batch, L-1, 256). hidden[:, t] is the memory after reading frames 0..t,
    #   which is what the controller sees together with the latent of frame t+1.
    def sequence_hidden(self, batch):
        # The latents and actions of frames 0..L-2, shapes (batch, L-1, 32) and (batch, L-1, 3).
        input_z = batch["z"][:, :-1, :]
        input_action = batch["action"][:, :-1, :]
        # The memory starts at zero.
        state = self.initial_state(input_z.shape[0])
        # Run the LSTM over the whole sequence. hidden has shape (batch, L-1, 256).
        hidden, final_state = self.run_lstm(input_z, input_action, state)
        # Give the memories back.
        return hidden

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
        # Run the LSTM over the frames; only the final memory is needed.
        lstm_output, final_state = self.run_lstm(z, action, state)
        # Give the final memory back.
        return final_state

    # What it does:
    #   Fills every weight with random Cauchy numbers, as the official random data-collection policy does.
    # Inputs:
    #   random_generator: a numpy random Generator.   stdev: float, the scale of the Cauchy numbers.
    # Returns: nothing (it changes the weights in place).
    def set_random_parameters(self, random_generator, stdev):
        # We only overwrite values, so no gradients are needed.
        with torch.no_grad():
            # Go through the three LSTM tensors that TensorFlow also has, and the output layer.
            for parameter in [self.lstm.weight_ih_l0, self.lstm.weight_hh_l0, self.lstm.bias_ih_l0,
                              self.output_layer.weight, self.output_layer.bias]:
                # Official: rnn/rnn.py line 211 — standard_cauchy(shape) * stdev.
                random_values = random_generator.standard_cauchy(tuple(parameter.shape)) * stdev
                # Copy the random values into the parameter.
                parameter.copy_(torch.from_numpy(random_values).float())
            # TensorFlow still adds forget_bias=1.0 at run time, also with random weights. Add it here too.
            self.lstm.bias_ih_l0[self.rnn_size: 2 * self.rnn_size].add_(1.0)


# What it does:
#   Loads a trained MDN-RNN from the checkpoint written by scripts/04_train_memory.py.
# Inputs:
#   path: string, the checkpoint file (memory.pt).   device: the torch.device to load onto.
# Returns:
#   model: the MDNRNN with the trained weights, on the device.
def load_memory_model(path, device):
    # Read the checkpoint (weights and config) onto the device.
    checkpoint = torch.load(path, map_location=device)
    # Build an MDN-RNN with the saved config.
    model = MDNRNN(checkpoint["model_config"])
    # Copy the trained weights into it.
    model.load_state_dict(checkpoint["state_dict"])
    # Move it to the device.
    model = model.to(device)
    # Give the model back.
    return model


# What it does:
#   Saves an MDN-RNN with its config, in the format load_memory_model reads.
# Inputs:
#   model: the MDNRNN.   path: string, the checkpoint file.
# Returns: nothing.
def save_memory_model(model, path):
    # Collect the weights, the config and the algorithm name in one dictionary.
    checkpoint = {"state_dict": model.state_dict(), "model_config": model.config, "algo": "world_models"}
    # Save it.
    torch.save(checkpoint, path)


# What it does:
#   The FAIR held-out state errors, measured the same way for both memory models: from the same inputs
#   (the real latent mean mu_t and the memory built from the real past), each model predicts the next latent MEAN
#   deterministically, open loop, for H steps with the real actions. The error at each step is the
#   squared distance to the real latent mean mu_{t+k}, in units of the typical one-step change.
#   (The models' own training losses are not comparable: the WTM is scored on the CHANGE of the mean, which
#   gives it the true base for free, while the MDN-RNN must recover the absolute next mean from a noisy z_t.)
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
