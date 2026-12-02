# What this file is for:
#   How a baseline memory adapts after the world changed: by fine-tuning its weights on the transitions seen since
#   the change, under exactly World Models' rule (algorithms/world_models/memory/adapt.py): the same learning rates
#   are tried, the first 80% of the buffer is fitted and a fine-tune is kept only if the error on the last 20% drops
#   by the required share; the model may start from its original weights or from the previous round's adapted model,
#   whichever ends with the lower held-out error. It also measures the held-out errors that scripts/07_adapt.py logs.
# Which official file it ports:
#   None (a copy of World Models' adapt.py with the model's own one-step error written for LatentModel).
# Which scripts use it:
#   scripts/07_adapt.py when --algo is one of the baselines.

# copy makes independent copies of a model before fine-tuning it.
import copy

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch

# The fair rollout errors of the baselines.
from algorithms.dreamerv3_official.memory.common import rollout_state_errors


# What it does:
#   The typical size of the one-step change of each latent mean (the error unit).
# Inputs: mu: numpy array (N, L, 32).   Returns: numpy array (32,) of float32.
def compute_change_scale(mu):
    change = mu[:, 1:, :] - mu[:, :-1, :]
    change_scale = change.reshape(-1, change.shape[2]).std(axis=0) + 1e-6
    return change_scale.astype(np.float32)


# What it does:
#   Fine-tunes a copy of the model on the given transitions (teacher forcing, latent-mean targets).
# Inputs:
#   model: a LatentModel.   data: dictionary with "batch" (the transitions as one sequence batch), "state" (the
#   memory before the first transition) and "count".   learning_rate: float.   num_steps: integer.
# Returns:
#   tuned: the fine-tuned copy.
def fine_tune(model, data, learning_rate, num_steps):
    tuned = copy.deepcopy(model)
    tuned.train()
    parameters = []
    for parameter in tuned.parameters():
        if parameter.requires_grad:
            parameters.append(parameter)
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    for step_index in range(num_steps):
        losses = tuned.sequence_loss(data["batch"], data["state"], target_latent="mean")
        optimizer.zero_grad()
        losses["loss"].backward()
        torch.nn.utils.clip_grad_value_(tuned.parameters(), tuned.config["grad_clip"])
        optimizer.step()
    tuned.eval()
    return tuned


# What it does:
#   Splits the buffer into the first part (fitted) and the last part (held out), with the memory at the split.
# Inputs: model: a LatentModel.   data: as in fine_tune.   num_heldout: integer.
# Returns: train_data, heldout_data: dictionaries like data.
def split_data(model, data, num_heldout):
    num_train = data["count"] - num_heldout
    train_batch = {}
    heldout_batch = {}
    for key in ["z", "mu", "action", "reward", "reward_mask"]:
        train_batch[key] = data["batch"][key][:, : num_train + 1]
        heldout_batch[key] = data["batch"][key][:, num_train:]
    with torch.no_grad():
        heldout_state = model.sequence_final_state(train_batch["z"][:, :-1], train_batch["action"][:, :-1], data["state"])
    train_data = {"batch": train_batch, "state": data["state"], "count": num_train}
    heldout_data = {"batch": heldout_batch, "state": heldout_state, "count": num_heldout}
    return train_data, heldout_data


# What it does:
#   The model's one-step error on the transitions of data (teacher forcing): the predicted change against the change
#   of the latent means, in units of the typical change (the training loss without the model's own term).
# Inputs: model: a LatentModel.   data: as in fine_tune.   change_scale: tensor (32,).   Returns: float.
def mean_error(model, data, change_scale):
    with torch.no_grad():
        features, final_state, aux = model.run_core(data["batch"]["z"][:, :-1], data["batch"]["action"][:, :-1],
                                                     data["state"])
        # The same error as in training: the predicted change against the change of the latent means.
        mu = data["batch"]["mu"]
        normalized_error = model.predict_change(features) - (mu[:, 1:] - mu[:, :-1]) / change_scale
    return (normalized_error ** 2).mean().item()


# What it does:
#   The error on the held-out last part of the buffer.
# Inputs: model, data, num_heldout, change_scale: as above.   Returns: float.
def heldout_error(model, data, num_heldout, change_scale):
    unused_train_data, heldout_data = split_data(model, data, num_heldout)
    return mean_error(model, heldout_data, change_scale)


# What it does:
#   Tries every learning rate from one start and keeps the best fine-tune that passes the held-out rule.
# Inputs: start: a LatentModel.   data: as in fine_tune.   num_heldout: integer.   change_scale: tensor (32,).
#   phase2_config: the "phase2" config section (finetune_learning_rates, wm_finetune_num_steps,
#   finetune_min_improvement).
# Returns: model, error, learning_rate (None if no fine-tune was kept).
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
    print("fine-tune tries at n=" + str(data["count"]) + ": start " + str(round(start_error, 4)) + ", " + ", ".join(tried)
          + ", kept lr " + str(best["learning_rate"]), flush=True)
    return best["model"], best["error"], best["learning_rate"]


# What it does:
#   The adaptation of one round: from the original model and (if given) the previous round's model, the better
#   fine-tune under the held-out rule; no fine-tune below the minimum number of transitions.
# Inputs: model: the original LatentModel.   data: as in fine_tune.   phase2_config: dictionary.
#   change_scale: tensor (32,).   previous: the previous round's adapted model or None.
# Returns: adapted: a LatentModel.   edits: list of dictionaries describing what was done.
def adapt(model, data, phase2_config, change_scale, previous=None):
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
    if best["start"] == "previous":
        edits.append({"type": "continue_previous"})
    if best["learning_rate"] is None:
        edits.append({"type": "no_fine_tune"})
    else:
        edits.append({"type": "fine_tune", "learning_rate": best["learning_rate"]})
    return copy.deepcopy(best["model"]), edits


# What it does:
#   The held-out errors scripts/07_adapt.py logs: the fair rollout errors, the model's own one-step error and the
#   reward error.
# Inputs: model: a LatentModel.   batch: held-out episodes as a sequence batch.   change_scale: tensor (32,).
#   rollout_config: the "heldout_rollout" config section.
# Returns: dictionary of floats "state_error", "rollout_error", "native_error", "reward_error".
def heldout_errors(model, batch, change_scale, rollout_config):
    with torch.no_grad():
        state = model.initial_state(batch["z"].shape[0])
        features, final_state, aux = model.run_core(batch["z"][:, :-1], batch["action"][:, :-1], state)
        normalized_error = model.predict_change(features) - (batch["mu"][:, 1:] - batch["mu"][:, :-1]) / change_scale
        native_error = (normalized_error ** 2).mean().item()
        reward_error = model.sequence_loss(batch)["reward_loss"].item()
    one_step_error, rollout_error = rollout_state_errors(model, batch, change_scale, rollout_config["horizon"],
                                                         rollout_config["start_every"], rollout_config["first_start"])
    return {"state_error": one_step_error, "rollout_error": rollout_error, "native_error": native_error,
            "reward_error": reward_error}
