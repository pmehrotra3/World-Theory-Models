# What this file is for:
#   Joint training of the World Theory Model and its theory programmer, as NEO trains its programmer together with its
#   primitives (Learning to Theorize the World from Observation, Sections 3.2-3.4). Every step has three parts:
#     1. the normal training loss of the World Theory Model on whole training episodes (its rules keep working), with the
#        state-grounding loss (memory/grounding.py) when it is switched on;
#     2. the theory loss: windows of practice puzzles (memory/practice.py) from the training episodes AND from the
#        practice-world episodes (wider physics, envs/<task>/practice_worlds.py); the programmer reads each window and
#        proposes links and settings, the World Theory Model predicts the window with that theory, and the prediction
#        error trains BOTH (the settings are learned only from this error, there is no label for them);
#     3. the link label loss: the puzzle knows which rule each command follows, so the programmer's link scores are
#        also trained on it (as before).
#   The links are chosen with the straight-through Gumbel-softmax: one rule per command in the forward pass, as at
#   test time, and smooth gradients in the backward pass.
#   World Models practises on the same puzzles, the same practice-world episodes and with the same grounding loss
#   (scripts/04_train_memory.py --practice --grounding --extra-series).
# Which official file it ports:
#   None.
# Which scripts use it:
#   scripts/04_train_memory.py --train-joint.

# numpy handles arrays and the random choices; time measures how long training takes.
import time
import numpy as np
# torch is PyTorch; torch.nn holds the loss functions.
import torch
import torch.nn as nn
# The practice puzzles and the programmer's input features.
from algorithms.world_theory_model.memory.practice import make_puzzle
from algorithms.world_theory_model.memory.programmer import transition_features


# What it does:
#   Makes one batch of puzzle windows. All windows of a batch have the same length; each has warm_up real frames before
#   it, which set the memory of the model before the window.
# Inputs:
#   sources: list of [series, episode numbers] (the training series and the practice-world series).
#   model: the World Theory Model.   config: the "joint" config section.   practice_config: the "practice" section.
#   rng: numpy Generator.   device: torch.device.
# Returns:
#   dictionary with "warm_mu" (B, warm_up + 1, z), "warm_action" (B, warm_up, m), "mu" (B, length + 1, z),
#   "action" (B, length, m) (the puzzle's commands) and "link_labels" (B, m).
def make_window_batch(sources, model, config, practice_config, rng, device):
    m = model.action_size
    batch_size = config["window_batch_size"]
    warm_up = config["warm_up"]
    length = int(rng.integers(config["window_min"], config["window_max"] + 1))
    # How many episodes each source has, so every episode is equally likely.
    counts = []
    for source in sources:
        counts.append(len(source[1]))
    weights = np.array(counts, dtype=np.float64) / float(sum(counts))
    warm_mu = torch.zeros(batch_size, warm_up + 1, model.z_size, device=device)
    warm_action = torch.zeros(batch_size, warm_up, m, device=device)
    mu = torch.zeros(batch_size, length + 1, model.z_size, device=device)
    action = torch.zeros(batch_size, length, m, device=device)
    link_labels = torch.zeros(batch_size, m, dtype=torch.long, device=device)
    for row in range(batch_size):
        source = sources[int(rng.choice(len(sources), p=weights))]
        episode = int(rng.choice(source[1]))
        episode_length = source[0]["mu"].shape[1]
        start = int(rng.integers(warm_up, episode_length - length - 1))
        episode_mu = source[0]["mu"][episode]
        episode_action = source[0]["action"][episode]
        warm_mu[row] = torch.from_numpy(episode_mu[start - warm_up: start + 1]).to(device)
        warm_action[row] = torch.from_numpy(episode_action[start - warm_up: start]).to(device)
        mu[row] = torch.from_numpy(episode_mu[start: start + length + 1]).to(device)
        window_action = torch.from_numpy(episode_action[start: start + length]).to(device)
        # The puzzle changes only the window's commands (the world changes at the window's start).
        new_action, links, unused_kept = make_puzzle(window_action, rng, practice_config)
        action[row] = new_action
        link_labels[row] = torch.tensor(links, device=device)
    return {"warm_mu": warm_mu, "warm_action": warm_action, "mu": mu, "action": action, "link_labels": link_labels}


# What it does:
#   The theory loss and the link label loss of one batch of puzzle windows.
# Inputs:
#   model: the World Theory Model.   programmer: the TheoryProgrammer.   windows: from make_window_batch.
#   config: the "joint" config section.
# Returns:
#   theory_loss, link_loss: tensors with one number.   link_accuracy: float.
def window_losses(model, programmer, windows, config):
    m = model.action_size
    batch_size = windows["mu"].shape[0]
    # The memory before the window: the model runs over the warm-up frames with the normal theory (no gradients).
    with torch.no_grad():
        state = model.initial_state(batch_size)
        unused_changes, unused_hidden, state = model.run_sequence(windows["warm_mu"][:, :-1], windows["warm_action"],
                                                                  state)
    # The programmer reads every window: (B, length, 2 z + m) features, all transitions real.
    change = (windows["mu"][:, 1:] - windows["mu"][:, :-1]) / model.change_scale
    features = torch.cat([windows["mu"][:, :-1], windows["action"], change], dim=-1)
    mask = torch.ones(batch_size, features.shape[1], device=features.device)
    link_scores, theta = programmer(features, mask)
    # One rule (or "no rule") per command in the forward pass, smooth gradients backward. (B, m, m + 1).
    choice = nn.functional.gumbel_softmax(link_scores, tau=config["gumbel_tau"], hard=True)
    # The weights of the model's K rules: the m original rules from the choice, spare rules unused; "no rule" (the
    # last column) leaves the row all zero. (B, m, K).
    rule_weights = torch.zeros(batch_size, m, model.num_slots, device=features.device)
    rule_weights[:, :, :m] = choice[:, :, :m]
    # The settings: the programmer's for the m rules and the background, the normal ones for the spare rules.
    theta_table = model.theta.unsqueeze(0).expand(batch_size, -1, -1).clone()
    theta_table[:, :m] = theta[:, :m]
    theta_table[:, model.num_slots] = theta[:, m]
    # The model predicts the window with the proposed theory, starting from the warm-up memory.
    changes, unused_hidden, unused_state = model.run_sequence(windows["mu"][:, :-1], windows["action"], state,
                                                              theta_table, rule_weights)
    theory_loss = ((changes - model.change_target(windows["mu"], windows["mu"])) ** 2).mean()
    link_loss = nn.functional.cross_entropy(link_scores.reshape(-1, m + 1), windows["link_labels"].reshape(-1))
    link_accuracy = (link_scores.argmax(dim=-1) == windows["link_labels"]).float().mean().item()
    return theory_loss, link_loss, link_accuracy


# What it does:
#   Trains the World Theory Model and its theory programmer together.
# Inputs:
#   model: the trained World Theory Model (on the device).   programmer: a TheoryProgrammer (on the device).
#   series: the training series.   train_indices: numpy array.   practice_series: None, or the practice-world series.
#   model_config: the "wtm" config section (batch size, learning rate, gradient clipping of the normal training).
#   config: the "joint" config section.   practice_config: the "practice" section.   make_sequence_batch: batch function.
#   rng: numpy Generator.   device: torch.device.   log_message: printing helper.
# Returns: nothing (both are trained in place).
def train_jointly(model, programmer, series, train_indices, practice_series, model_config, config, practice_config,
                  make_sequence_batch, rng, device, log_message):
    # Everything of the model learns again (it was frozen after its own training), and the programmer too.
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.train()
    programmer.train()
    optimizer = torch.optim.Adam([{"params": list(model.parameters()), "lr": model_config["learning_rate"]},
                                  {"params": list(programmer.parameters()), "lr": config["programmer_learning_rate"]}])
    sources = [[series, train_indices]]
    if practice_series is not None:
        sources.append([practice_series, np.arange(practice_series["mu"].shape[0])])
    start_time = time.time()
    for step in range(1, config["num_steps"] + 1):
        # 1. The normal training loss on whole training episodes (with grounding, if switched on).
        shuffled = rng.permutation(train_indices)
        batch = make_sequence_batch(series, shuffled[: model_config["batch_size"]], device)
        losses = model.sequence_loss(batch)
        # 2 and 3. The theory loss and the link label loss on puzzle windows.
        windows = make_window_batch(sources, model, config, practice_config, rng, device)
        theory_loss, link_loss, link_accuracy = window_losses(model, programmer, windows, config)
        loss = losses["loss"] + config["theory_weight"] * theory_loss + config["link_weight"] * link_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(list(model.parameters()) + list(programmer.parameters()),
                                        model_config["grad_clip"])
        optimizer.step()
        if not np.isfinite(loss.item()):
            raise RuntimeError("the joint training loss is not finite at step " + str(step))
        if step % config["log_every"] == 0:
            line = ("joint step " + str(step) + "/" + str(config["num_steps"]) + ": state " + str(round(losses["state_loss"].item(), 4))
                    + ", theory " + str(round(theory_loss.item(), 4)) + ", link loss " + str(round(link_loss.item(), 4))
                    + ", link accuracy " + str(round(link_accuracy, 3)))
            if "grounding_loss" in losses:
                line = line + ", grounding " + str(round(losses["grounding_loss"].item(), 4))
            log_message(line + ", " + str(round((time.time() - start_time) / 60.0, 1)) + " min")
    model.eval()
    programmer.eval()
