# What this file is for:
#   Adapting the World Models MDN-RNN after the world changes: plain fine-tuning on the real transitions
#   collected since the change (the baseline that the World Theory Model's repair is compared with).
#   It also measures the two held-out errors of Phase 2.
# Which official file it ports:
#   None (the official World Models code has no adaptation). The training step follows our port of
#   rnn_train.py in scripts/04_train_memory.py (same loss, Adam, element-wise gradient clipping).
# Which scripts use it:
#   scripts/07_adapt.py --algo world_models.

# copy makes full copies of models, so fine-tuning never changes the pre-change model.
import copy
# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and automatic gradients.
import torch

# The fair error measure shared by both memory models (each folder has its own copy).
from algorithms.world_models.memory.mdn_rnn import rollout_state_errors

# The data of an adaptation is always the same three things, passed around as one dictionary "data":
#   data["batch"]:  dictionary with "z", "mu" (1, n + 1, 32), "action" (1, n + 1, 3), "reward" and
#                   "reward_mask" (1, n + 1): the n real transitions since the change, in time order
#                   (frame n is only used as the last "next" frame),
#   data["state"]:  pair (h, c), each (1, 256): the memory at the first transition,
#   data["count"]:  n, the number of transitions.


# What it does:
#   Measures the typical size of the one-step change of each latent mean (used to put the state error
#   of the MDN-RNN in the same units as the World Theory Model's error).
# Inputs:
#   mu: numpy array of shape (episodes, L, 32), the latent means of the training episodes.
# Returns:
#   change_scale: float32 numpy array of shape (32,), the standard deviation of mu[t+1] - mu[t].
def compute_change_scale(mu):
    # The change of each latent mean over one step, shape (episodes, L-1, 32).
    change = mu[:, 1:, :] - mu[:, :-1, :]
    # How spread out each one-step change is (+1e-6 so we never divide by zero).
    change_scale = change.reshape(-1, change.shape[2]).std(axis=0) + 1e-6
    # Give it back as float32, shape (32,).
    return change_scale.astype(np.float32)


# What it does:
#   Fine-tunes a copy of the MDN-RNN on the given transitions.
# Inputs:
#   model: the MDNRNN to copy.   data: the adaptation data (see above).
#   learning_rate: float.   num_steps: integer, gradient steps.
# Returns:
#   tuned: the fine-tuned copy.
def fine_tune(model, data, learning_rate, num_steps):
    # Work on a full copy, so the original stays untouched.
    tuned = copy.deepcopy(model)
    # Train every parameter that is trainable (the frozen second LSTM bias stays frozen).
    parameters = []
    for parameter in tuned.parameters():
        if parameter.requires_grad:
            parameters.append(parameter)
    # Official: rnn/rnn.py line 164 — Adam (here with the fine-tuning learning rate).
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    # Every step uses the whole segment, starting from the stored memory of its first transition.
    for step_index in range(num_steps):
        # Official: rnn/rnn.py lines 158-160 — the MDN loss (plus the reward-head loss).
        losses = tuned.sequence_loss(data["batch"], data["state"])
        optimizer.zero_grad()
        losses["loss"].backward()
        # Official: rnn/rnn.py line 167 — clip each gradient element to [-grad_clip, grad_clip].
        torch.nn.utils.clip_grad_value_(tuned.parameters(), tuned.config["grad_clip"])
        optimizer.step()
    # Give the fine-tuned copy back.
    return tuned


# What it does:
#   Cuts the adaptation data into a first part (to train on) and a last part (to check on).
# Inputs:
#   model: an MDNRNN (used to roll the memory to the cut).   data: the adaptation data.
#   num_heldout: whole number, how many of the LAST transitions are held out.
# Returns:
#   train_data, heldout_data: two adaptation-data dictionaries. The held-out part starts from the memory
#   the given model has after reading the training part.
def split_data(model, data, num_heldout):
    # The number of training transitions.
    num_train = data["count"] - num_heldout
    # The training part is frames 0..num_train; the held-out part is frames num_train..n.
    train_batch = {}
    heldout_batch = {}
    for key in ["z", "mu", "action", "reward", "reward_mask"]:
        train_batch[key] = data["batch"][key][:, : num_train + 1]
        heldout_batch[key] = data["batch"][key][:, num_train:]
    # The memory at the first held-out transition: roll the model through the training transitions.
    with torch.no_grad():
        heldout_state = model.sequence_final_state(train_batch["z"][:, :-1], train_batch["action"][:, :-1], data["state"])
    # Pack the two parts.
    train_data = {"batch": train_batch, "state": data["state"], "count": num_train}
    heldout_data = {"batch": heldout_batch, "state": heldout_state, "count": num_heldout}
    # Give both back.
    return train_data, heldout_data


# What it does:
#   Chooses the fine-tuning learning rate on a held-out 20% of the transitions.
# Inputs:
#   model: the pre-change MDNRNN.   data: the adaptation data.   phase2_config: the "phase2" config section.
# Returns:
#   best_learning_rate: float, or None if no learning rate beats the model without fine-tuning.
def choose_learning_rate(model, data, phase2_config):
    # Hold out the last 20% of the transitions (at least 1).
    num_heldout = max(1, int(data["count"] * 0.2))
    train_data, heldout_data = split_data(model, data, num_heldout)
    # The held-out loss without any fine-tuning: the number to beat.
    with torch.no_grad():
        best_loss = model.sequence_loss(heldout_data["batch"], heldout_data["state"])["state_loss"].item()
    best_learning_rate = None
    # Try every learning rate of the config.
    for learning_rate in phase2_config["wm_finetune_learning_rates"]:
        # Fine-tune a copy on the first 80%.
        tuned = fine_tune(model, train_data, learning_rate, phase2_config["wm_finetune_num_steps"])
        # Its loss on the last 20% (memory rolled through the first part with the tuned model).
        tuned_train_data, tuned_heldout_data = split_data(tuned, data, num_heldout)
        with torch.no_grad():
            loss = tuned.sequence_loss(tuned_heldout_data["batch"], tuned_heldout_data["state"])["state_loss"].item()
        # Keep the learning rate with the lowest held-out loss.
        if loss < best_loss:
            best_loss = loss
            best_learning_rate = learning_rate
    # Give the chosen learning rate back.
    return best_learning_rate


# What it does:
#   Adapts the MDN-RNN to the changed world by fine-tuning on all transitions since the change.
#   Every adaptation starts from the pre-change model.
# Inputs:
#   model: the pre-change MDNRNN (never changed).   data: the adaptation data.
#   phase2_config: the "phase2" config section.
# Returns:
#   adapted: the adapted model (a copy).
#   edits: list with one dictionary describing what was done (so the CSV has the same column as the WTM).
def adapt(model, data, phase2_config):
    # With no transitions there is nothing to adapt to.
    if data["count"] == 0:
        return copy.deepcopy(model), []
    # With fewer than 5 transitions none can be held out to choose a learning rate, and fine-tuning on so
    # few transitions destroys the model (tried: 1 transition raised the held-out error from 2.9 to 6239).
    # So below the minimum we keep the pre-change model. This is the same minimum the World Theory Model's
    # fine-tune edit has, which keeps the comparison fair.
    if data["count"] < phase2_config["wm_finetune_min_transitions"]:
        return copy.deepcopy(model), [{"type": "no_fine_tune"}]
    # Choose the learning rate on a held-out 20% of the transitions.
    learning_rate = choose_learning_rate(model, data, phase2_config)
    # If no learning rate helped on the held-out part, keep the pre-change model.
    if learning_rate is None:
        return copy.deepcopy(model), [{"type": "no_fine_tune"}]
    # Fine-tune on ALL transitions since the change with the chosen learning rate.
    adapted = fine_tune(model, data, learning_rate, phase2_config["wm_finetune_num_steps"])
    # Give the adapted model and a one-line description back.
    return adapted, [{"type": "fine_tune", "learning_rate": learning_rate}]


# What it does:
#   Measures the two held-out errors of Phase 2 on a batch of whole episodes from the changed world.
# Inputs:
#   model: the MDNRNN.   batch: dictionary from make_sequence_batch (held-out episodes).
#   change_scale: tensor of shape (32,), the typical one-step change of each latent mean.
#   rollout_config: dictionary with "horizon", "start_every", "first_start" (the "heldout_rollout" config section).
# Returns:
#   errors: dictionary of floats: "state_error" (fair 1-step error, see rollout_state_errors),
#   "rollout_error" (fair H-step error), "native_error" (the model's own measure: squared error of the mixture
#   mean against the real next mean over whole sequences), "reward_error".
def heldout_errors(model, batch, change_scale, rollout_config):
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Run the LSTM over frames 0..L-2 from a zero memory. lstm_output has shape (batch, L-1, 256).
        input_z = batch["z"][:, :-1]
        input_action = batch["action"][:, :-1]
        state = model.initial_state(input_z.shape[0])
        lstm_output, final_state = model.run_lstm(input_z, input_action, state)
        # The mixture for the next z. Each part has shape (batch, L-1, 32, 5).
        logmix, mean, logstd = model.mixture_parameters(lstm_output)
        # The predicted next latent MEAN: the mixture weights times the means, summed. Shape (batch, L-1, 32).
        predicted_mean = (torch.exp(logmix) * mean).sum(dim=-1)
        # The error against the real next latent mean, divided by the typical one-step change.
        normalized_error = (predicted_mean - batch["mu"][:, 1:]) / change_scale
        native_error = (normalized_error ** 2).mean().item()
        # The reward error, with the real next latent the head was trained on (sampled z or mean).
        reward_error = model.sequence_loss(batch)["reward_loss"].item()
    # The fair errors, measured the same way for both memory models.
    one_step_error, rollout_error = rollout_state_errors(model, batch, change_scale, rollout_config["horizon"],
                                                         rollout_config["start_every"], rollout_config["first_start"])
    # Give all numbers back.
    return {"state_error": one_step_error, "rollout_error": rollout_error, "native_error": native_error,
            "reward_error": reward_error}
