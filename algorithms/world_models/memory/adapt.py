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
        # Official: rnn/rnn.py lines 158-160 — the MDN loss (plus the reward-head loss), here on the latent MEANS,
        # the same clean targets the World Theory Model adapts on.
        losses = tuned.sequence_loss(data["batch"], data["state"], target_latent="mean")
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
#   The error used to choose between adapted models: squared error of the predicted next latent MEAN (the
#   mixture mean) against the real next mean, divided by the typical one-step change. This is the same quantity
#   the World Theory Model's repair measures, and the same kind of error the results report.
# Inputs:
#   model: an MDNRNN.   data: adaptation data.   change_scale: tensor (32,).
# Returns:
#   The error, a float.
def mean_error(model, data, change_scale):
    with torch.no_grad():
        lstm_output, final_state = model.run_lstm(data["batch"]["z"][:, :-1], data["batch"]["action"][:, :-1], data["state"])
        logmix, mean, logstd = model.mixture_parameters(lstm_output)
        predicted_mean = (torch.exp(logmix) * mean).sum(dim=-1)
        normalized_error = (predicted_mean - data["batch"]["mu"][:, 1:]) / change_scale
    return (normalized_error ** 2).mean().item()


# What it does:
#   The held-out error of a model: the memory is rolled through the first part by THIS model.
# Inputs:
#   model: an MDNRNN.   data: all adaptation data.   num_heldout: whole number.   change_scale: tensor (32,).
# Returns:
#   The error on the last num_heldout transitions, a float.
def heldout_error(model, data, num_heldout, change_scale):
    unused_train_data, heldout_data = split_data(model, data, num_heldout)
    return mean_error(model, heldout_data, change_scale)


# What it does:
#   Fine-tunes a start model with every learning rate of the config on the first 80% of the data and keeps the
#   best copy if it lowers the held-out error by the required share (the same rule as the World Theory Model's
#   fine-tune edit). The kept copy is the one that was checked: it is NOT retrained on all the data.
# Inputs:
#   start: the MDNRNN to start from.   data: the adaptation data.   num_heldout: whole number.
#   change_scale: tensor (32,).   phase2_config: the "phase2" config section.
# Returns:
#   model: the best model (start itself if no fine-tune helped enough).   error: its held-out error.
#   learning_rate: the kept learning rate, or None.
def best_fine_tune(start, data, num_heldout, change_scale, phase2_config):
    train_data, unused_heldout_data = split_data(start, data, num_heldout)
    start_error = heldout_error(start, data, num_heldout, change_scale)
    best = {"model": start, "error": start_error, "learning_rate": None}
    tried = []
    for learning_rate in phase2_config["finetune_learning_rates"]:
        tuned = fine_tune(start, train_data, learning_rate, phase2_config["wm_finetune_num_steps"])
        error = heldout_error(tuned, data, num_heldout, change_scale)
        tried.append("lr " + str(learning_rate) + ": " + str(round(error, 4)))
        if error < best["error"] and error < (1.0 - phase2_config["finetune_min_improvement"]) * start_error:
            best = {"model": tuned, "error": error, "learning_rate": learning_rate}
    # A record of every try, for the run's log (the held-out part is the last 20% of the buffer).
    print("fine-tune tries at n=" + str(data["count"]) + ": start " + str(round(start_error, 4)) + ", " + ", ".join(tried)
          + ", kept lr " + str(best["learning_rate"]), flush=True)
    return best["model"], best["error"], best["learning_rate"]


# What it does:
#   Adapts the MDN-RNN to the changed world. Two starts are tried: the pre-change model and the previous round's
#   adapted model (the World Theory Model's repair gets the same two starts). The one with the lower held-out
#   error is kept.
# Inputs:
#   model: the pre-change MDNRNN (never changed).   data: the adaptation data.
#   phase2_config: the "phase2" config section.   change_scale: tensor (32,).
#   previous: None, or the previous round's adapted MDNRNN.
# Returns:
#   adapted: the adapted model (a copy).
#   edits: list with one dictionary describing what was done (so the CSV has the same column as the WTM).
def adapt(model, data, phase2_config, change_scale, previous=None):
    # With too few transitions none can be held out to choose a learning rate, and fine-tuning on so few
    # transitions destroys the model, so the pre-change model is kept. The World Theory Model's fine-tune edit
    # has the same minimum.
    if data["count"] < phase2_config["wm_finetune_min_transitions"]:
        return copy.deepcopy(model), [{"type": "no_fine_tune"}]
    num_heldout = max(1, int(data["count"] * 0.2))
    starts = [["base", model]]
    if previous is not None:
        starts.append(["previous", previous])
    best = None
    for name, start in starts:
        tuned, error, learning_rate = best_fine_tune(start, data, num_heldout, change_scale, phase2_config)
        if best is None or error < best["error"]:
            best = {"model": tuned, "error": error, "learning_rate": learning_rate, "start": name}
    edits = []
    # Continuing from the previous round's model is logged as its own edit: the model is not the pre-change one.
    if best["start"] == "previous":
        edits.append({"type": "continue_previous"})
    if best["learning_rate"] is None:
        edits.append({"type": "no_fine_tune"})
    else:
        edits.append({"type": "fine_tune", "learning_rate": best["learning_rate"]})
    return copy.deepcopy(best["model"]), edits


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
