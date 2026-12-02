# What this file is for:
#   The common part of the baseline memory models (the rivals of World Models and the World Theory Model that the
#   report compares against): the DreamerV3-style, TD-MPC2-style and RIM-style re-implementations, and the official
#   DreamerV3 and TD-MPC2 world models. Every baseline sees the same 32 VAE latents and actions as the other two
#   memories, keeps a memory state (h, c) like them, and follows the same interface, so scripts/04_train_memory.py,
#   scripts/07_adapt.py and scripts/08_fair_test.py run it unchanged:
#     initial_state, observe, step, step_mean, sequence_loss, sequence_hidden, sequence_final_state.
#   A baseline only has to write two things: run_core (its own network over a sequence) and predict_change (the
#   CHANGE of the latent, in units of the typical one-step change, from the network's features), plus an optional extra
#   training term (aux) of its own. The next latent mean is the latent seen plus that change (the same parametrisation
#   as the World Theory Model: predicting the absolute next latent from scratch starts at an error of hundreds of units,
#   where the element-wise gradient clipping of the shared recipe turns every gradient into its sign and nothing is
#   learned).
#   The training loss shared by every baseline is the World Theory Model's: the squared error of the predicted change
#   against the change of the latent MEAN, in units of the typical one-step change (the sampled latents the model reads
#   carry VAE noise whose variance is thousands of those units, so a loss against sampled targets measures nothing but
#   that noise), plus the model's own term, plus the reward head's error.
# Which official file it ports:
#   None (the interface follows algorithms/world_models/dream_env.py MemoryModel).
# Which scripts use it:
#   scripts/04_train_memory.py (build and train), scripts/07_adapt.py (adapt by fine-tuning, through adapt.py),
#   scripts/08_fair_test.py and scripts/10_base_check.py (load_memory_model).

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch
import torch.nn as nn

# The names of the baselines, as used by --algo and in the config file configs/<task>/baselines.yaml.
BASELINE_NAMES = ["dreamer_style", "tdmpc2_style", "rim_style", "dreamerv3_official", "tdmpc2_official"]


# What it does:
#   The typical size of the one-step change of each latent mean, from the training episodes (the error unit).
# Inputs:
#   mu: numpy array (N, L, 32).
# Returns:
#   change_scale: numpy array (32,) of float32.
def compute_change_scale(mu):
    change = mu[:, 1:, :] - mu[:, :-1, :]
    change_scale = change.reshape(-1, change.shape[2]).std(axis=0) + 1e-6
    return change_scale.astype(np.float32)


# What it does:
#   A small multi-layer perceptron: Linear-ReLU-...-Linear, used by the re-implemented baselines.
# Inputs:
#   input_size, output_size, hidden_size: integers.   num_layers: integer, the number of Linear layers (2 = one hidden).
# Returns:
#   an nn.Sequential.
def make_mlp(input_size, output_size, hidden_size, num_layers=2):
    layers = []
    size = input_size
    for layer_index in range(num_layers - 1):
        layers.append(nn.Linear(size, hidden_size))
        layers.append(nn.ReLU())
        size = hidden_size
    layers.append(nn.Linear(size, output_size))
    return nn.Sequential(*layers)


# What it does:
#   The base class of every baseline memory model: the shared interface and the shared loss.
#   The memory state is a pair (h, c): h is the model's main memory (the row the dream policy would see), c holds
#   anything else the model carries from step to step (flattened); a model that needs nothing more uses a 1-column c.
class LatentModel(nn.Module):
    # Inputs:
    #   config: dictionary, the model's section of configs/<task>/baselines.yaml (z_size, action_size, use_reward_head,
    #   aux_weight, grad_clip, ...).   change_scale: numpy array (32,), the error unit.
    def __init__(self, config, change_scale):
        super().__init__()
        self.config = config
        self.z_size = config["z_size"]
        self.action_size = config["action_size"]
        self.use_reward_head = config.get("use_reward_head", True)
        # The weight of the model's own extra term (KL, consistency, ...) in the loss.
        self.aux_weight = config.get("aux_weight", 1.0)
        # The error unit, kept with the weights so a loaded model has it.
        self.register_buffer("change_scale", torch.from_numpy(np.asarray(change_scale, dtype=np.float32)))
        # Set by the subclass: the sizes of h and c, and of the features that predict_mean reads.
        self.h_size = config.get("rnn_size", 256)
        self.c_size = 1
        self.feature_size = None
        self.reward_head = None

    # What it does:
    #   Builds the reward head once the subclass knows its feature size (called at the end of the subclass __init__).
    # Inputs: feature_size: integer.   Returns: nothing.
    def finish_build(self, feature_size):
        self.feature_size = feature_size
        if self.use_reward_head:
            self.reward_head = nn.Linear(feature_size, 1)

    # What it does:
    #   The device of the weights.
    # Inputs: none.   Returns: torch.device.
    def device(self):
        return self.change_scale.device

    # What it does:
    #   Gives the memory state at the start of an episode: zeros.
    # Inputs: batch_size: integer.   Returns: (h, c), tensors (batch, h_size) and (batch, c_size).
    def initial_state(self, batch_size):
        h = torch.zeros(batch_size, self.h_size, device=self.device())
        c = torch.zeros(batch_size, self.c_size, device=self.device())
        return (h, c)

    # What it does:
    #   The model's own network over a sequence (written by each baseline).
    # Inputs:
    #   z: (batch, T, 32) the latents seen.   action: (batch, T, m).   state: (h, c) before the first frame.
    #   next_z: None, or (batch, T, 32) the real next latents (training only; lets the model compute its own term).
    # Returns:
    #   features: (batch, T, feature_size), what predicts the next latent at each step.   final_state: (h, c).
    #   aux: a scalar tensor, the model's own extra loss term (0 when next_z is None or the model has none).
    def run_core(self, z, action, state, next_z=None):
        raise NotImplementedError("run_core must be written by the baseline")

    # What it does:
    #   The change of the latent over one step, in units of the typical change (written by each baseline).
    # Inputs: features: (batch, T, feature_size).   Returns: (batch, T, 32).
    def predict_change(self, features):
        raise NotImplementedError("predict_change must be written by the baseline")

    # What it does:
    #   The next latent mean: the latent seen plus the predicted change, back in latent units.
    # Inputs: features: (batch, T, feature_size).   z: (batch, T, 32), the latents seen.   Returns: (batch, T, 32).
    def predict_mean(self, features, z):
        return z + self.change_scale * self.predict_change(features)

    # What it does:
    #   Reads one real transition and gives the new memory (used while the real episode is replayed).
    # Inputs: z: (batch, 32).   action: (batch, m).   state: (h, c).   Returns: next_state: (h, c).
    def observe(self, z, action, state):
        features, next_state, aux = self.run_core(z.unsqueeze(1), action.unsqueeze(1), state)
        return next_state

    # What it does:
    #   Predicts the next latent MEAN from (z, action) and the memory, deterministically (the fair test's step).
    # Inputs: z: (batch, 32).   action: (batch, m).   state: (h, c).
    # Returns: next_z_mean: (batch, 32).   next_state: (h, c).
    def step_mean(self, z, action, state):
        features, next_state, aux = self.run_core(z.unsqueeze(1), action.unsqueeze(1), state)
        next_z_mean = self.predict_mean(features, z.unsqueeze(1))[:, 0]
        return next_z_mean, next_state

    # What it does:
    #   One step of the dream: the next latent (the mean; the baselines predict a point), the reward and the memory.
    # Inputs: z: (batch, 32).   action: (batch, m).   state: (h, c).
    # Returns: next_z: (batch, 32).   reward: (batch,).   next_state: (h, c).
    def step(self, z, action, state):
        features, next_state, aux = self.run_core(z.unsqueeze(1), action.unsqueeze(1), state)
        next_z = self.predict_mean(features, z.unsqueeze(1))[:, 0]
        if self.reward_head is not None:
            reward = self.reward_head(features[:, 0]).squeeze(-1)
        else:
            reward = torch.zeros(z.shape[0], device=z.device)
        return next_z, reward, next_state

    # What it does:
    #   The training loss over whole sequences (teacher forcing): the normalized squared error of the next latent
    #   mean, the model's own term, and the reward head's squared error.
    # Inputs:
    #   batch: dictionary from make_sequence_batch ("z", "mu", "action", "reward", "reward_mask").
    #   state: None (memory starts at zero) or (h, c) before the first frame (adaptation passes the stored memory).
    #   target_latent: kept for the shared interface; the target is always the change of the latent means (as for the
    #   World Theory Model), whatever is given.
    # Returns:
    #   losses: dictionary of tensors "loss", "state_loss", "reward_loss", "aux_loss".
    def sequence_loss(self, batch, state=None, target_latent="sampled"):
        input_z = batch["z"][:, :-1, :]
        input_action = batch["action"][:, :-1, :]
        # The target: the change of the latent mean, in units of the typical change (World Theory Model, Eq. 12).
        change_target = (batch["mu"][:, 1:, :] - batch["mu"][:, :-1, :]) / self.change_scale
        if state is None:
            state = self.initial_state(input_z.shape[0])
        # The model's own term sees the next latent the way the model would read it (the sampled one).
        features, final_state, aux = self.run_core(input_z, input_action, state, next_z=batch["z"][:, 1:, :])
        predicted_change = self.predict_change(features)
        state_loss = ((predicted_change - change_target) ** 2).mean()
        if self.reward_head is not None:
            predicted_reward = self.reward_head(features).squeeze(-1)
            squared = (predicted_reward - batch["reward"][:, 1:]) ** 2 * batch["reward_mask"][:, 1:]
            reward_loss = squared.sum() / batch["reward_mask"][:, 1:].sum().clamp(min=1.0)
        else:
            reward_loss = torch.zeros((), device=input_z.device)
        if not torch.is_tensor(aux):
            aux = torch.zeros((), device=input_z.device)
        loss = state_loss + self.aux_weight * aux + reward_loss
        return {"loss": loss, "state_loss": state_loss, "reward_loss": reward_loss, "aux_loss": aux}

    # What it does:
    #   The features at every step of a sequence, from a zero memory (used to build dream starts).
    # Inputs: batch: dictionary from make_sequence_batch.   Returns: (batch, L-1, feature_size).
    def sequence_hidden(self, batch):
        input_z = batch["z"][:, :-1, :]
        input_action = batch["action"][:, :-1, :]
        features, final_state, aux = self.run_core(input_z, input_action, self.initial_state(input_z.shape[0]))
        return features

    # What it does:
    #   The memory after reading a whole sequence of real frames.
    # Inputs: z: (batch, T, 32).   action: (batch, T, m).   state: None or (h, c).   Returns: (h, c).
    def sequence_final_state(self, z, action, state=None):
        if state is None:
            state = self.initial_state(z.shape[0])
        if z.shape[1] == 0:
            return state
        features, final_state, aux = self.run_core(z, action, state)
        return final_state


# What it does:
#   Builds the baseline of the given name (imports are inside, so each baseline file can be read on its own).
# Inputs:
#   algo: string, one of BASELINE_NAMES.   config: dictionary, its config section.   change_scale: numpy array (32,).
# Returns:
#   model: a LatentModel.
def build_baseline(algo, config, change_scale):
    if algo == "dreamer_style":
        from algorithms.baselines.memory.dreamer_style import DreamerStyle
        return DreamerStyle(config, change_scale)
    if algo == "tdmpc2_style":
        from algorithms.baselines.memory.tdmpc2_style import TDMPC2Style
        return TDMPC2Style(config, change_scale)
    if algo == "rim_style":
        from algorithms.baselines.memory.rim_style import RIMStyle
        return RIMStyle(config, change_scale)
    if algo == "dreamerv3_official":
        from algorithms.baselines.memory.dreamerv3_official import DreamerV3Official
        return DreamerV3Official(config, change_scale)
    if algo == "tdmpc2_official":
        from algorithms.baselines.memory.tdmpc2_official import TDMPC2Official
        return TDMPC2Official(config, change_scale)
    raise ValueError("unknown baseline " + str(algo))


# What it does:
#   Loads a saved baseline (weights, config, name, error unit), in the format save_memory_model and
#   scripts/04_train_memory.py write.
# Inputs: path: string.   device: torch.device.   Returns: the model on the device, in eval mode.
def load_memory_model(path, device):
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint["model_config"]
    change_scale = checkpoint["state_dict"]["change_scale"].cpu().numpy()
    model = build_baseline(checkpoint["algo"], config, change_scale)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    model.eval()
    return model


# What it does:
#   Saves a baseline with its config and name, in the format load_memory_model reads.
# Inputs: model: a LatentModel.   path: string.   Returns: nothing.
def save_memory_model(model, path):
    checkpoint = {"state_dict": model.state_dict(), "model_config": model.config, "algo": model.config["algo"]}
    torch.save(checkpoint, path)


# What it does:
#   The FAIR held-out state errors, measured exactly as for the other two memories (see
#   algorithms/world_models/memory/mdn_rnn.py rollout_state_errors): from the real latent mean and the memory of the
#   real past, predict the next latent mean open loop for H steps with the real actions.
# Inputs:
#   model: a LatentModel.   batch: dictionary from make_sequence_batch.   change_scale: tensor (32,).
#   horizon, start_every, first_start: integers.
# Returns:
#   one_step_error: float.   rollout_error: float, the mean over the H steps.
def rollout_state_errors(model, batch, change_scale, horizon, start_every, first_start):
    num_frames = batch["z"].shape[1]
    error_curves = []
    with torch.no_grad():
        for start in range(first_start, num_frames - horizon, start_every):
            state = model.sequence_final_state(batch["z"][:, :start], batch["action"][:, :start])
            z = batch["mu"][:, start]
            step_errors = []
            for k in range(horizon):
                z, state = model.step_mean(z, batch["action"][:, start + k], state)
                normalized = (z - batch["mu"][:, start + k + 1]) / change_scale
                step_errors.append((normalized ** 2).mean())
            error_curves.append(torch.stack(step_errors))
    mean_curve = torch.stack(error_curves).mean(dim=0)
    return mean_curve[0].item(), mean_curve.mean().item()
