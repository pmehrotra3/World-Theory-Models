# What this file is for:
#   Repairing the World Theory Model after the world changes (paper section 4.4, Algorithm 1).
#   Given a few real transitions from the changed world, it fixes the model with the cheapest edit that works:
#     settings  - refit the setting of one rule (or of the background), or (ours, config motor_knobs) a motor knob:
#                 the gain of one action dimension, or one common factor on all of them,
#     relink    - link an action dimension to another rule, or to none, or (ours, motor_knobs) reverse it,
#     new_rule  - put a new rule in a spare code,
#     fine_tune - train all weights (last resort).
#   The order of the edits comes from the config. Every repair starts from the pre-change model.
#   The motor knobs (wtm.py, model.gain) follow the state-based NEO-T: a command is multiplied by its gain before its
#   rule reads it, so a reversed motor is gain -1 and a weaker one gain 0.5, each a one-number edit instead of a new
#   rule. A re-link puts the moved dimension's gain back to 1 (its new rule is used as trained).
# Which official file it ports:
#   Port of our own prototype file neotm.py, which is not part of this repository, PART 6 (relink_stage, theta_stage, new_rule_stage, fine_tune,
#   fine_tune_stage, repair), adapted to latent sequences with an LSTM memory. Lines copied from it are
#   marked "neotm.py line N".
# Which scripts use it:
#   scripts/07_adapt.py --algo world_theory_model.

# copy makes full copies of models, so a trial edit never changes the model being repaired.
import copy
# numpy gives the random numbers of the sampled repairs.
import numpy as np
# math gives exp for the sampling of repair candidates.
import math
# torch is PyTorch: tensors and automatic gradients.
import torch

# fit_theta refits rows of the settings table; fit_gain refits motor knobs; freeze_model switches all gradients off.
from algorithms.world_theory_model.memory.wtm import fit_theta, fit_gain, fit_offset, freeze_model

# The data of a repair is always the same three things, so we pass them around as one dictionary "data":
#   data["batch"]:  dictionary with "z", "mu" (1, n + 1, 32) and "action" (1, n + 1, 3): the n real transitions
#                   collected since the change, in time order (frame n is only used as the last "next" frame),
#   data["state"]:  pair (h, c), each (1, 256): the memory at the first transition,
#   data["count"]:  n, the number of transitions.
#   data["normal"]: optional (config normal_guard): a sequence batch of a few TRAINING-world episodes ("z", "mu",
#                   "action" of shape (episodes, L, ...)); every kept edit must stay sane on them (see passes_holdout).


# What it does:
#   Measures the state error of a model on the repair data (no gradients).
# Inputs:
#   model: the WorldTheoryModel.   data: the repair data (see above).
# Returns:
#   error: float, the mean squared error of the normalized change.
def measure_error(model, data):
    # neotm.py line 446 — the error rolls the memory through the data in time order.
    with torch.no_grad():
        error = model.sequence_error(data["batch"], state=data["state"]).item()
    # Give the error back as a plain number.
    return error


# What it does:
#   Decides whether an edit is good enough to keep (Eq. 14 of the paper).
# Inputs:
#   new_error: float, the error with the edit.   base_error: float, the error without it.
#   limits: dictionary with "epsilon_0" (noise floor), "E0" (excess error before repair), "alpha", "beta".
# Returns:
#   True if the edit removes a clear share of the remaining excess error, else False.
def accept_edit(new_error, base_error, limits):
    # How much the edit lowers the error.
    improvement = base_error - new_error
    # Simplicity rule ("mdl"): every edit that lowers the error is made; the repair later keeps only the best prefix.
    if limits.get("mode") == "mdl":
        return improvement > 0.0
    # neotm.py line 787 — it must remove at least alpha (10%) of the excess error still left ...
    remaining_excess = max(base_error - limits["epsilon_0"], 1e-9)
    enough_of_remaining = improvement >= limits["alpha"] * remaining_excess
    # neotm.py line 787 — ... and at least beta (5%) of the original excess error. This rejects noise-fitting.
    enough_of_original = improvement >= limits["beta"] * limits["E0"]
    # Both conditions must hold (Eq. 14: improvement >= max of the two thresholds).
    return enough_of_remaining and enough_of_original


# What it does:
#   The error of a model on the held-out last part of the buffer. The memory at the start of that part is
#   rebuilt by THIS model reading the first part, because an edit also changes the memory it would have.
# Inputs:
#   model: the model to measure.   limits: dictionary; limits["holdout"] has "full_data" (all repair data) and
#   "num_heldout" (how many of the last transitions are held out).
# Returns:
#   The held-out error, a float.
def holdout_error(model, limits):
    unused_fit_data, heldout_data = split_data(model, limits["holdout"]["full_data"], limits["holdout"]["num_heldout"])
    return measure_error(model, heldout_data)


# What it does:
#   The held-out check of an edit: with the edit applied, the error on the last part of the buffer (never used
#   for fitting) must DROP by at least a small share. Guards against edits that only fit the first transitions.
# Inputs:
#   model: the model WITH the candidate edit applied.   limits: dictionary; limits["holdout"] is None (no check)
#   or a dictionary with "full_data", "num_heldout" and "error" (the held-out error of the model as it is now).
#   repair_config: the "repair" config section ("holdout_min_improvement": the share the error must drop).
# Returns:
#   True if the edit passes (or no check is active), else False.
def rollout_error(model, data, max_steps=20, start_every=None):
    # What it does:
    #   Ours: the OPEN-LOOP error of the model on the repair data, as the evaluation measures it: from the memory at a
    #   start frame, predict up to max_steps transitions with the real actions, feeding the predictions back, and
    #   average the squared error against the real latent means in units of the typical change. An edit can fit
    #   every single transition and still make the rollouts run away (seen on the car); this catches that.
    #   With start_every set, a rollout starts every start_every frames along the whole buffer (the memory at each
    #   start is built by reading the real frames before it), as the evaluation does; without it, only from frame 0.
    # Inputs: model: the WTM.   data: dictionary with "batch", "state", "count".   max_steps: integer.
    #   start_every: None or an integer (frames between two starts).
    # Returns: a float.
    batch = data["batch"]
    # The start frames: only frame 0, or every start_every frames (each start needs at least one transition after it).
    starts = [0]
    if start_every is not None:
        starts = list(range(0, data["count"], start_every))
    with torch.no_grad():
        total = 0.0
        num_steps = 0
        for start in starts:
            # The memory at the start: the one at the buffer's start, rolled through the real frames before the start.
            state = data["state"]
            if start > 0:
                state = model.sequence_final_state(batch["z"][:, :start], batch["action"][:, :start], state)
            z = batch["mu"][:, start]
            steps = min(data["count"] - start, max_steps)
            for k in range(steps):
                z, state = model.step_mean(z, batch["action"][:, start + k], state)
                normalized = (z - batch["mu"][:, start + k + 1]) / model.change_scale
                total = total + (normalized ** 2).mean().item()
                num_steps = num_steps + 1
    return total / max(num_steps, 1)


def guard_rollout_error(model, data, repair_config):
    # What it does:
    #   The rollout error the rollout guard uses, with the horizon and start spacing of the config (rollout_guard_horizon,
    #   default 20 steps; rollout_guard_start_every, default: from frame 0 only).
    # Inputs: model: the WTM.   data: the repair data.   repair_config: the "repair" config section.
    # Returns: a float.
    return rollout_error(model, data, repair_config.get("rollout_guard_horizon", 20),
                         repair_config.get("rollout_guard_start_every", None))


def normal_world_error(model, normal_batch):
    # What it does:
    #   Ours: the one-step error of the model on a few episodes of the TRAINING world (the memory starts at zero, as in
    #   training). A kept edit may explain the new world, but it must not make the theory absurd on sights it knows.
    # Inputs: model: the WTM.   normal_batch: a sequence batch of normal-world episodes ("z", "mu", "action").
    # Returns: a float.
    return measure_error(model, {"batch": normal_batch, "state": None})


def passes_holdout(model, limits, repair_config):
    # Ours (config normal_guard): the edit must keep the error on the training-world episodes below the limit set at the
    # start of the repair (normal_guard_factor times the larger of the model's own training-world error and its error
    # on the changed-world buffer). A fit from a few dozen transitions of one track can pass the held-out part of the
    # same track and still predict changes a hundred times too large elsewhere (seen on the car); a real repair makes
    # the theory about as wrong on the old world as the change made it on the new one, never absurd.
    if limits.get("normal") is not None:
        if normal_world_error(model, limits["normal"]["batch"]) > limits["normal"]["limit"]:
            return False
    # No held-out part (too few transitions, or the check is switched off), or the simplicity rule decides later.
    if limits["holdout"] is None or limits.get("mode") == "mdl":
        return True
    # Pass only if the held-out error dropped by at least the configured share.
    if holdout_error(model, limits) > limits["holdout"]["error"] * (1.0 - repair_config["holdout_min_improvement"]):
        return False
    # Ours (config rollout_guard): the edit must not make the open-loop rollouts on the buffer worse than before by more
    # than the factor (runaway edits are a thousand times worse, a real repair never is).
    if repair_config.get("rollout_guard", False):
        before = limits["holdout"]["rollout_error"]
        after = guard_rollout_error(model, limits["holdout"]["full_data"], repair_config)
        if after > repair_config.get("rollout_guard_factor", 2.0) * max(before, 1e-6):
            return False
    return True


# What it does:
#   After an edit is kept, the next edit must beat the model WITH that edit: store its held-out error.
# Inputs:
#   model: the model after the kept edit.   limits: dictionary (see passes_holdout).
# Returns: nothing (limits is updated in place).
def update_holdout(model, limits):
    if limits["holdout"] is not None:
        limits["holdout"]["error"] = holdout_error(model, limits)
        limits["holdout"]["rollout_error"] = guard_rollout_error(model, limits["holdout"]["full_data"],
                                                                limits["holdout"]["guard_config"])


# What it does:
#   The error that judges a repair as a whole: on the held-out last part of the buffer if there is one, else on the
#   transitions the repair was fitted to.
# Inputs:
#   model: the model to measure.   limits: dictionary (see repair).
# Returns:
#   A float.
def score_error(model, limits):
    if limits["holdout"] is not None:
        return holdout_error(model, limits)
    return measure_error(model, limits["fit_data"])


# What it does:
#   Simplicity rule ("mdl"): after every kept edit, remember the model, the number of edits so far and its error, so
#   that the repair can keep the best prefix at the end. Does nothing with the threshold rule.
# Inputs:
#   model: the model after the edit.   limits: dictionary (see repair).   edits: the list of kept edits.
# Returns: nothing.
def record_step(model, limits, edits):
    if limits.get("mode") != "mdl":
        return
    limits["trace"].append({"model": copy.deepcopy(model), "edits": len(edits), "error": score_error(model, limits)})


# What it does:
#   Chooses one candidate edit. Without sampling: the one with the lowest error. With sampling (limits["rng"] set):
#   a random one, more likely the lower its error (a softmax of the relative error with temperature T), as NEO's
#   theory programmer samples primitives.
# Inputs:
#   candidates: list of dictionaries, each with "error".   limits: dictionary with "rng" (None or a numpy Generator)
#   and "temperature".
# Returns:
#   One of the candidates, or None if there are none.
def pick(candidates, limits):
    if len(candidates) == 0:
        return None
    lowest = candidates[0]
    for candidate in candidates:
        if candidate["error"] < lowest["error"]:
            lowest = candidate
    if limits is None or limits.get("rng") is None:
        return lowest
    scale = max(lowest["error"], 1e-9) * limits["temperature"]
    weights = []
    for candidate in candidates:
        weights.append(math.exp(-(candidate["error"] - lowest["error"]) / scale))
    total = sum(weights)
    threshold = limits["rng"].random() * total
    running = 0.0
    for index in range(len(candidates)):
        running = running + weights[index]
        if running >= threshold:
            return candidates[index]
    return candidates[-1]


# What it does:
#   Applies a re-link candidate to the model: moves the dimension(s) to their new rule(s) with the gain back to 1, or,
#   for a "reverse" candidate, keeps the link and negates the gain. The caller saves the links and gains first, so
#   the candidate can be undone by copying them back.
# Inputs:
#   model: the model being repaired (changed in place).   candidate: a dictionary from find_best_relink or
#   find_best_swap ("dimension", "rule", "second_dimension", "second_rule", "reverse").
# Returns: nothing.
def fit_bounds(repair_config):
    # What it does:
    #   The bounds of the fits (config keys theta_bound, gain_bound, offset_bound; a missing key = no bound). A setting or
    #   knob fitted from a handful of transitions must stay in the range seen in training: on the car, unbounded fits
    #   from 4 transitions passed the one-transition held-out check and then blew the predictions up.
    # Inputs: repair_config: dictionary.   Returns: theta_bound, gain_bound, offset_bound (floats or None).
    gain_bound = repair_config.get("gain_bound", None)
    offset_bound = repair_config.get("offset_bound", None)
    # Per-dimension ranges (lists in the config) win over the symmetric numbers: a one-sided command (the car's gas and
    # brake, in [0, 1]) may be weakened or switched off, never reversed or pushed below zero.
    if "gain_low" in repair_config:
        gain_bound = (torch.tensor(repair_config["gain_low"], dtype=torch.float32), torch.tensor(repair_config["gain_high"], dtype=torch.float32))
    if "offset_low" in repair_config:
        offset_bound = (torch.tensor(repair_config["offset_low"], dtype=torch.float32), torch.tensor(repair_config["offset_high"], dtype=torch.float32))
    return repair_config.get("theta_bound", None), gain_bound, offset_bound


def apply_relink(model, candidate):
    dimension = candidate["dimension"]
    if candidate["reverse"]:
        model.gain[dimension] = -model.gain[dimension]
        return
    model.link[dimension] = candidate["rule"]
    model.gain[dimension] = 1.0
    model.offset[dimension] = 0.0
    if candidate["second_dimension"] is not None:
        model.link[candidate["second_dimension"]] = candidate["second_rule"]
        model.gain[candidate["second_dimension"]] = 1.0
        model.offset[candidate["second_dimension"]] = 0.0


# What it does:
#   Measures the error of the model with a re-link candidate applied, then undoes the candidate.
# Inputs:
#   model: the model being repaired.   data: the repair data.   candidate: see apply_relink.
# Returns:
#   error: float.
def try_relink(model, data, candidate):
    old_links = model.link.clone()
    old_gain = model.gain.clone()
    old_offset = model.offset.clone()
    apply_relink(model, candidate)
    error = measure_error(model, data)
    model.link.copy_(old_links)
    model.gain.copy_(old_gain)
    model.offset.copy_(old_offset)
    return error


# What it does:
#   Applies a settings candidate to the model: a refitted settings table, or refitted motor knobs.
# Inputs:
#   model: the model being repaired (changed in place).   candidate: dictionary with "theta" (a table or None) and
#   "gain" (a gain tensor or None).
# Returns: nothing.
def apply_refit(model, candidate):
    if candidate["theta"] is not None:
        model.theta = candidate["theta"]
    if candidate["gain"] is not None:
        model.gain.copy_(candidate["gain"])
    if candidate.get("offset") is not None:
        model.offset.copy_(candidate["offset"])


# What it does:
#   Measures the error of the model with a settings candidate applied, then undoes the candidate.
# Inputs:
#   model: the model being repaired.   data: the repair data.   candidate: see apply_refit.
# Returns:
#   error: float.
def try_refit(model, data, candidate):
    saved_theta = model.theta
    saved_gain = model.gain.clone()
    saved_offset = model.offset.clone()
    apply_refit(model, candidate)
    error = measure_error(model, data)
    model.theta = saved_theta
    model.gain.copy_(saved_gain)
    model.offset.copy_(saved_offset)
    return error


# What it does:
#   Finds the swap of two action dimensions' links with the lowest error.
#   (Ours, not in neotm.py: a crossed pair needs TWO single re-links, and the first one alone can make the
#   error worse, so the one-at-a-time search can miss a swap. Trying the pair as one edit fixes that.)
# Inputs:
#   model: the model being repaired.   data: the repair data.
# Returns:
#   best: None, or a dictionary with "error", "dimension", "rule", "second_dimension", "second_rule" and "reverse".
def find_best_swap(model, data, limits=None):
    # Every possible swap, then choose one.
    candidates = []
    # Go through every pair of different action dimensions.
    for first in range(model.action_size):
        for second in range(first + 1, model.action_size):
            # The rules the two dimensions use now.
            first_rule = int(model.link[first])
            second_rule = int(model.link[second])
            # Swapping two equal links changes nothing: skip.
            if first_rule == second_rule:
                continue
            # Try the swap (both gains back to 1), measure the error, and undo it.
            candidate = {"dimension": first, "rule": second_rule, "second_dimension": second, "second_rule": first_rule,
                         "reverse": False}
            candidate["error"] = try_relink(model, data, candidate)
            # Remember the candidate.
            candidates.append(candidate)
    # Give the chosen swap back (the lowest error unless sampling is on).
    return pick(candidates, limits)


# What it does:
#   Finds the single re-link with the lowest error: every action dimension, every other rule or "none", and (with the
#   motor knobs on) the dimension reversed.
# Inputs:
#   model: the model being repaired.   data: the repair data.   limits: see pick.
#   motor_knobs: True to also try reversing each dimension (gain -> -gain, link kept).
# Returns:
#   best: None, or a dictionary with "error", "dimension", "rule" (-1 means unlinked), "second_dimension" = None
#   (a single re-link moves only one dimension), "second_rule" = None and "reverse" (True for a reversal).
def find_best_relink(model, data, limits=None, motor_knobs=False, reversible=None):
    # Every possible re-link, then choose one.
    candidates = []
    # neotm.py line 542 — try every action dimension ...
    for dimension in range(model.action_size):
        old_rule = int(model.link[dimension])
        # neotm.py line 544 — ... with every option: the rules 0..m-1, or -1 for "no rule".
        for rule in list(range(model.action_size)) + [-1]:
            # neotm.py lines 546-547 — skip the option this dimension already uses (unless its gain is not 1: then
            # "the same rule, as trained" is a different theory).
            if rule == old_rule and float(model.gain[dimension]) == 1.0:
                continue
            # neotm.py lines 551-556 — try it, measure the error, and undo it.
            candidate = {"dimension": dimension, "rule": rule, "second_dimension": None, "second_rule": None,
                         "reverse": False}
            candidate["error"] = try_relink(model, data, candidate)
            # neotm.py lines 558-559 — remember the candidate.
            candidates.append(candidate)
        # Ours: the dimension reversed (its rule kept). An unlinked dimension has nothing to reverse, and a one-sided
        # command (reversible[dimension] False) must not be.
        if motor_knobs and old_rule >= 0 and (reversible is None or reversible[dimension]):
            candidate = {"dimension": dimension, "rule": old_rule, "second_dimension": None, "second_rule": None,
                         "reverse": True}
            candidate["error"] = try_relink(model, data, candidate)
            candidates.append(candidate)
    # Give the chosen re-link back (the lowest error unless sampling is on).
    return pick(candidates, limits)


# What it does:
#   The re-link edit: keeps the best single re-link while it helps enough, then repeats (a swap needs two).
#   If the best re-link is "no rule", it first checks whether refitting that rule's setting explains the
#   data better (a weaker pedal should be a setting change, not a dead pedal).
# Inputs:
#   model: the model being repaired (changed in place).   data: the repair data.
#   limits: dictionary for accept_edit.   repair_config: the "repair" config section.
#   edits: list that collects the kept edits.
# Returns: nothing.
def relink_stage(model, data, limits, repair_config, edits):
    # neotm.py line 532 — up to m rounds; each round keeps at most one re-link.
    for round_index in range(model.action_size):
        # neotm.py line 537 — the error to beat this round.
        base_error = measure_error(model, data)
        # Find the best single re-link (or reversal, with the motor knobs on).
        reversible = None
        if "gain_low" in repair_config:
            reversible = []
            for low in repair_config["gain_low"]:
                reversible.append(low < 0.0)
        best = find_best_relink(model, data, limits, repair_config["motor_knobs"], reversible)
        # Ours: also try swapping the links of two dimensions as ONE edit, if the config allows it.
        if repair_config["relink_try_swaps"]:
            best_swap = find_best_swap(model, data, limits)
            # Use the swap if it has a lower error than the best single re-link.
            if best_swap is not None and (best is None or best_swap["error"] < best["error"]):
                best = best_swap
        # neotm.py line 562 — if the best re-link is "no rule" and we have at least 2 transitions,
        # try keeping the link and refitting that rule's setting (or, ours, the motor's gain) instead.
        if best is not None and best["rule"] == -1 and data["count"] >= repair_config["min_transitions_settings"]:
            # neotm.py lines 564-565 — the dimension and the rule it uses now.
            dimension = best["dimension"]
            rule = int(model.link[dimension])
            # neotm.py lines 567-572 — fit only that rule's setting, test it, then undo.
            theta_bound, gain_bound, offset_bound = fit_bounds(repair_config)
            fitted_theta = fit_theta(model, data["batch"], [rule], repair_config["theta_fit_steps"],
                                     repair_config["theta_fit_learning_rate"], data["state"], bound=theta_bound)
            refit = {"theta": fitted_theta, "gain": None, "rule": rule}
            refit["error"] = try_refit(model, data, refit)
            # Ours: a weaker motor should be a gain change, not a dead motor: fit that dimension's gain too.
            if repair_config["motor_knobs"]:
                fitted_gain = fit_gain(model, data["batch"], [dimension], repair_config["theta_fit_steps"],
                                       repair_config["theta_fit_learning_rate"], data["state"], bound=gain_bound)
                gain_refit = {"theta": None, "gain": fitted_gain,
                              "rule": "gain " + str(round(float(fitted_gain[dimension]), 3))}
                gain_refit["error"] = try_refit(model, data, gain_refit)
                if gain_refit["error"] < refit["error"]:
                    refit = gain_refit
            # neotm.py lines 574-577 — if the refit beats unlinking and clearly helps (also held out), keep the refit.
            saved_theta = model.theta
            saved_gain = model.gain.clone()
            apply_refit(model, refit)
            refit_passes = passes_holdout(model, limits, repair_config)
            model.theta = saved_theta
            model.gain.copy_(saved_gain)
            if refit["error"] < best["error"] and accept_edit(refit["error"], base_error, limits) and refit_passes:
                apply_refit(model, refit)
                update_holdout(model, limits)
                edits.append({"type": "settings", "action_dimension": dimension, "rule": refit["rule"],
                              "error_before": base_error, "error_after": refit["error"]})
                record_step(model, limits, edits)
                continue
        # neotm.py lines 579-580 — stop if the best re-link does not clearly beat the base error.
        if best is None or not accept_edit(best["error"], base_error, limits):
            break
        # Apply the re-link (its second half for a swap, or the reversal) and check it on the held-out transitions.
        old_links = model.link.clone()
        old_gain = model.gain.clone()
        old_offset = model.offset.clone()
        apply_relink(model, best)
        if not passes_holdout(model, limits, repair_config):
            # The re-link fits the first transitions but not the later ones: undo it and stop re-linking.
            model.link.copy_(old_links)
            model.gain.copy_(old_gain)
            model.offset.copy_(old_offset)
            break
        # neotm.py line 582 — the re-link is kept; the next edit must beat it. Log it ("reverse" for a reversal).
        update_holdout(model, limits)
        edit_type = "relink"
        if best["reverse"]:
            edit_type = "reverse"
        edits.append({"type": edit_type, "action_dimension": best["dimension"], "rule": best["rule"],
                      "error_before": base_error, "error_after": best["error"]})
        # A swap also moved the second dimension; log it as a second re-link of the same edit.
        if best["second_dimension"] is not None:
            edits.append({"type": "relink", "action_dimension": best["second_dimension"], "rule": best["second_rule"],
                          "error_before": base_error, "error_after": best["error"]})
        record_step(model, limits, edits)


# What it does:
#   The settings edit: refits the setting of one rule (or of the background) at a time, keeps the best
#   refit while it helps enough, then repeats with the other rows.
# Inputs:
#   model: the model being repaired (changed in place).   data: the repair data.
#   limits: dictionary for accept_edit.   repair_config: the "repair" config section.
#   edits: list that collects the kept edits.
# Returns: nothing.
def settings_stage(model, data, limits, repair_config, edits):
    # The bounds of the fits (None = no bound).
    theta_bound, gain_bound, offset_bound = fit_bounds(repair_config)
    # neotm.py line 594 — rows already refitted in this stage; each row is refitted at most once.
    fitted_rows = []
    # neotm.py line 596 — up to m + 1 rounds: the rules of the m action dimensions plus the background.
    for round_index in range(model.action_size + 1):
        # neotm.py line 599 — the error to beat this round.
        base_error = measure_error(model, data)
        # neotm.py line 601 — the rules some action dimension uses right now (unlinked ones left out).
        rows_in_use = []
        for dimension in range(model.action_size):
            rule = int(model.link[dimension])
            if rule >= 0 and rule not in rows_in_use:
                rows_in_use.append(rule)
        # neotm.py line 605 — candidates: every rule in use, plus the background row (row K).
        candidate_rows = rows_in_use + [model.num_slots]
        # Every refit tried this round.
        candidates = []
        for row in candidate_rows:
            # neotm.py lines 607-608 — skip rows already refitted in this stage.
            if row in fitted_rows:
                continue
            # neotm.py line 610 — fit only this row on the changed-world data.
            fitted_theta = fit_theta(model, data["batch"], [row], repair_config["theta_fit_steps"],
                                     repair_config["theta_fit_learning_rate"], data["state"], bound=theta_bound)
            # neotm.py lines 612-621 — try the refitted settings, measure the error, undo, and remember the candidate.
            candidate = {"row": row, "theta": fitted_theta, "gain": None}
            candidate["error"] = try_refit(model, data, candidate)
            candidates.append(candidate)
        # Ours: also try refitting every rule in use and the background TOGETHER as one edit (for example, every motor
        # weaker at once), once per stage. One row at a time, each refit alone may explain too little to be kept.
        if round_index == 0 and repair_config["settings_try_all_rows"]:
            all_rows = rows_in_use + [model.num_slots]
            fitted_theta = fit_theta(model, data["batch"], all_rows, repair_config["theta_fit_steps"],
                                     repair_config["theta_fit_learning_rate"], data["state"], bound=theta_bound)
            candidate = {"row": "all", "rows": all_rows, "theta": fitted_theta, "gain": None}
            candidate["error"] = try_refit(model, data, candidate)
            candidates.append(candidate)
        # Ours: the motor knobs. The gain of each linked dimension on its own, and (once per stage) one common factor on
        # all linked dimensions, so "every motor weaker by the same amount" is a one-number edit.
        if repair_config["motor_knobs"]:
            linked_dimensions = []
            for dimension in range(model.action_size):
                if int(model.link[dimension]) >= 0:
                    linked_dimensions.append(dimension)
            for dimension in linked_dimensions:
                row = "gain " + str(dimension)
                if row in fitted_rows:
                    continue
                fitted_gain = fit_gain(model, data["batch"], [dimension], repair_config["theta_fit_steps"],
                                       repair_config["theta_fit_learning_rate"], data["state"], bound=gain_bound)
                candidate = {"row": row, "dimension": dimension, "theta": None, "gain": fitted_gain}
                candidate["error"] = try_refit(model, data, candidate)
                candidates.append(candidate)
            if round_index == 0 and len(linked_dimensions) > 1:
                fitted_gain = fit_gain(model, data["batch"], linked_dimensions, repair_config["theta_fit_steps"],
                                       repair_config["theta_fit_learning_rate"], data["state"], shared=True, bound=gain_bound)
                candidate = {"row": "gain all", "dimension": -1, "theta": None, "gain": fitted_gain}
                candidate["error"] = try_refit(model, data, candidate)
                candidates.append(candidate)
        # Ours: the offset knobs (config motor_offsets): a command stuck at some value, whatever is asked, is an offset
        # edit of that dimension (the car's stuck steering or stuck gas).
        if repair_config.get("motor_offsets", False):
            for dimension in range(model.action_size):
                if int(model.link[dimension]) < 0:
                    continue
                row = "offset " + str(dimension)
                if row in fitted_rows:
                    continue
                fitted_offset = fit_offset(model, data["batch"], [dimension], repair_config["theta_fit_steps"],
                                           repair_config["theta_fit_learning_rate"], data["state"], bound=offset_bound)
                candidate = {"row": row, "dimension": dimension, "theta": None, "gain": None, "offset": fitted_offset}
                candidate["error"] = try_refit(model, data, candidate)
                candidates.append(candidate)
        # Choose one refit (the lowest error unless sampling is on).
        best = pick(candidates, limits)
        # neotm.py lines 623-624 — stop if nothing was tried or the best refit does not clearly help.
        if best is None or not accept_edit(best["error"], base_error, limits):
            break
        # The refit must also hold on the held-out transitions.
        saved_theta = model.theta
        saved_gain = model.gain.clone()
        saved_offset = model.offset.clone()
        apply_refit(model, best)
        if not passes_holdout(model, limits, repair_config):
            model.theta = saved_theta
            model.gain.copy_(saved_gain)
            model.offset.copy_(saved_offset)
            break
        # neotm.py lines 626-627 — the refit is kept (the next edit must beat it); mark the row(s) as done.
        update_holdout(model, limits)
        if best["row"] == "all":
            fitted_rows.extend(best["rows"])
            edits.append({"type": "settings", "action_dimension": -1, "rule": "all",
                          "error_before": base_error, "error_after": best["error"]})
            record_step(model, limits, edits)
            continue
        fitted_rows.append(best["row"])
        # A motor knob is logged with the dimension (-1 for the common factor) and the new gains.
        if best["gain"] is not None or best.get("offset") is not None:
            knob = best["gain"]
            if knob is None:
                knob = best["offset"]
            edits.append({"type": "settings", "action_dimension": best["dimension"],
                          "rule": best["row"] + " " + str(knob.cpu().numpy().round(3).tolist()),
                          "error_before": base_error, "error_after": best["error"]})
            record_step(model, limits, edits)
            continue
        # Log the edit. The background row is logged with rule = "background" and no action dimension.
        if best["row"] == model.num_slots:
            edits.append({"type": "settings", "action_dimension": -1, "rule": "background",
                          "error_before": base_error, "error_after": best["error"]})
        else:
            edits.append({"type": "settings", "action_dimension": int((model.link == best["row"]).nonzero()[0]),
                          "rule": best["row"], "error_before": base_error, "error_after": best["error"]})
        record_step(model, limits, edits)


# What it does:
#   Builds a trial model in which one action dimension follows a NEW rule in a spare code, and trains
#   only that new rule (its code, then its setting).
# Inputs:
#   model: the model being repaired (not changed).   data: the repair data.
#   dimension: whole number, the action dimension that gets the new rule.   new_slot: the spare code to use.
#   repair_config: the "repair" config section.
# Returns:
#   trial: a copy of the model with the new rule trained.
def train_new_rule(model, data, dimension, new_slot, repair_config):
    # neotm.py line 675 — work on a full copy, so the model stays untouched if the new rule does not help.
    trial = copy.deepcopy(model)
    # The rule this dimension uses now.
    old_rule = int(trial.link[dimension])
    # neotm.py lines 677-679 — start the new rule as a copy of the old one: the same code and setting.
    trial.codes.data[new_slot] = trial.codes.data[old_rule]
    trial.theta[new_slot] = trial.theta[old_rule]
    # neotm.py line 681 — point the dimension at the new rule.
    trial.link[dimension] = new_slot
    # neotm.py lines 683-685 — allow gradients for the codebook only, with its own optimizer.
    trial.codes.requires_grad_(True)
    optimizer = torch.optim.Adam([trial.codes], lr=repair_config["new_rule_learning_rate"])
    # neotm.py line 687 — every other slot: their codes must not change.
    other_slots = []
    for slot in range(trial.num_slots):
        if slot != new_slot:
            other_slots.append(slot)
    # neotm.py line 689 — train the new rule's code on the changed-world data.
    for step_index in range(repair_config["new_rule_steps"]):
        loss = trial.sequence_error(data["batch"], state=data["state"])
        optimizer.zero_grad()
        loss.backward()
        # neotm.py line 694 — wipe the other codes' gradients, so only the new rule moves.
        trial.codes.grad[other_slots] = 0.0
        optimizer.step()
    # neotm.py line 697 — switch the gradients back off.
    trial.codes.requires_grad_(False)
    # neotm.py line 699 — fit the new rule's setting too.
    trial.theta = fit_theta(trial, data["batch"], [new_slot], repair_config["theta_fit_steps"],
                            repair_config["theta_fit_learning_rate"], data["state"], bound=fit_bounds(repair_config)[0])
    # Give the trial model back.
    return trial


# What it does:
#   The new-rule edit: if a lot of error is still left, tries a new rule for each linked action dimension
#   and keeps the best one if it helps enough.
#   (neotm.py picks the joint whose own sensors have the largest error. Latent numbers do not belong to
#   one action, so we try every linked dimension and keep the lowest error, as in Algorithm 1 line 4.)
# Inputs:
#   model: the model being repaired.   data: the repair data.   limits: dictionary for accept_edit.
#   repair_config: the "repair" config section.   edits: list that collects the kept edits.
# Returns:
#   The repaired model (a new object if a rule was added, else the same model).
def new_rule_stage(model, data, limits, repair_config, edits):
    # Paper, Algorithm 1: repeat the new-rule edit until none passes (neotm.py added at most one rule per repair).
    for round_index in range(model.action_size):
        new_model = add_one_new_rule(model, data, limits, repair_config, edits)
        if new_model is model:
            break
        model = new_model
    return model


# What it does:
#   Tries to add ONE new rule (see new_rule_stage).
# Inputs and returns: as new_rule_stage; the same model object comes back if no new rule was kept.
def add_one_new_rule(model, data, limits, repair_config, edits):
    # neotm.py line 648 — the current error.
    base_error = measure_error(model, data)
    # neotm.py lines 652-653 — if less than 20% of the original excess is left, there is nothing to add (threshold rule only).
    if limits.get("mode") != "mdl" and base_error - limits["epsilon_0"] <= repair_config["stop_fraction"] * limits["E0"]:
        return model
    # neotm.py lines 661-663 — the rule slots nobody uses: where the new rule can go.
    free_slots = []
    for slot in range(model.num_slots):
        if not bool((model.link == slot).any()):
            free_slots.append(slot)
    # neotm.py lines 667-668 — give up if no slot is free.
    if len(free_slots) == 0:
        return model
    # Try a new rule for every linked action dimension, then choose one trial.
    candidates = []
    for dimension in range(model.action_size):
        # neotm.py line 667 — an unlinked dimension has no rule to copy.
        if int(model.link[dimension]) < 0:
            continue
        # Train a new rule for this dimension in the first free slot.
        trial = train_new_rule(model, data, dimension, free_slots[0], repair_config)
        # neotm.py line 701 — measure the error with the new rule.
        error = measure_error(trial, data)
        candidates.append({"error": error, "dimension": dimension, "trial": trial})
    best = pick(candidates, limits)
    # neotm.py lines 704-706 — keep the new rule only if it clearly helps (also on the held-out transitions).
    if best is not None and accept_edit(best["error"], base_error, limits) and passes_holdout(best["trial"], limits, repair_config):
        edits.append({"type": "new_rule", "action_dimension": best["dimension"], "rule": free_slots[0],
                      "error_before": base_error, "error_after": best["error"]})
        update_holdout(best["trial"], limits)
        record_step(best["trial"], limits, edits)
        return best["trial"]
    # neotm.py line 708 — otherwise return the model unchanged.
    return model


# What it does:
#   Cuts the repair data into a first part (to train on) and a last part (to check on).
# Inputs:
#   model: a WorldTheoryModel (used to roll the memory to the cut).   data: the repair data.
#   num_heldout: whole number, how many of the LAST transitions are held out.
# Returns:
#   train_data, heldout_data: two repair-data dictionaries. The held-out part starts from the memory the
#   given model has after reading the training part.
def split_data(model, data, num_heldout):
    # The number of training transitions.
    num_train = data["count"] - num_heldout
    # The training part: frames 0..num_train (the last one is only the final "next" frame).
    train_batch = {}
    heldout_batch = {}
    for key in ["z", "mu", "action"]:
        train_batch[key] = data["batch"][key][:, : num_train + 1]
        # The held-out part: frames num_train..n.
        heldout_batch[key] = data["batch"][key][:, num_train:]
    # The memory at the first held-out transition: roll the model through the training transitions.
    with torch.no_grad():
        changes, hidden, heldout_state = model.run_sequence(train_batch["z"][:, :-1], train_batch["action"][:, :-1],
                                                            data["state"])
    # Pack the two parts.
    train_data = {"batch": train_batch, "state": data["state"], "count": num_train}
    heldout_data = {"batch": heldout_batch, "state": heldout_state, "count": num_heldout}
    # Give both back.
    return train_data, heldout_data


# What it does:
#   Ordinary fine-tuning: trains a copy of the whole model (weights, codes, memory) on the given data.
# Inputs:
#   model: the model to copy.   data: the repair data to train on.   learning_rate: float.   num_steps: integer.
# Returns:
#   tuned: the fine-tuned copy, with gradients switched off again.
def fine_tune(model, data, learning_rate, num_steps):
    # neotm.py line 715 — work on a full copy, so the original stays untouched.
    tuned = copy.deepcopy(model)
    # neotm.py lines 717-722 — train everything except the per-episode settings (only used in training),
    # the reward network and reward setting (repair fixes the dynamics only), and the frozen second LSTM bias.
    skipped_names = ["theta_per_episode", "reward_theta", "memory.bias_hh"]
    parameters = []
    for name, parameter in tuned.named_parameters():
        if name in skipped_names or name.startswith("reward_network"):
            continue
        parameter.requires_grad_(True)
        parameters.append(parameter)
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    # neotm.py lines 724-730 — every step uses the whole segment, with the memory rolled through it.
    for step_index in range(num_steps):
        loss = tuned.sequence_error(data["batch"], state=data["state"])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    # neotm.py lines 732-733 — switch the gradients back off.
    freeze_model(tuned)
    # Give the fine-tuned copy back.
    return tuned


# What it does:
#   The fine-tune edit (last resort): fine-tune on the first 80% of the data, check on the last 20%, and
#   keep the result only if the held-out error clearly drops.
# Inputs:
#   model: the model being repaired.   data: the repair data.   limits: dictionary for passes_holdout.
#   repair_config: the "repair" config section.   edits: list that collects the kept edits.
# Returns:
#   The repaired model (a fine-tuned copy if it helped, else the same model).
def fine_tune_stage(model, data, limits, repair_config, edits):
    # neotm.py lines 745-746 — too little data to hold any out: skip.
    if data["count"] < repair_config["min_transitions_fine_tune"]:
        return model
    # neotm.py line 748 — hold out the last 20% (at least 1 transition).
    num_heldout = max(1, int(data["count"] * repair_config["fine_tune_holdout_fraction"]))
    train_data, heldout_data = split_data(model, data, num_heldout)
    # neotm.py lines 750-751 — the held-out error before fine-tuning.
    start_error = measure_error(model, heldout_data)
    # neotm.py line 753 — the best model so far: the one we started with.
    best_model = model
    best_error = start_error
    best_learning_rate = None
    # neotm.py line 755 — try several learning rates.
    for learning_rate in repair_config["fine_tune_learning_rates"]:
        # neotm.py line 757 — fine-tune a copy on the first 80%.
        tuned = fine_tune(model, train_data, learning_rate, repair_config["fine_tune_num_steps"])
        # neotm.py lines 759-760 — its error on the held-out 20% (memory rolled through with the tuned model).
        tuned_train_data, tuned_heldout_data = split_data(tuned, data, num_heldout)
        error = measure_error(tuned, tuned_heldout_data)
        # neotm.py lines 762-763 — keep it only if it is the best so far AND at least 5% better than before.
        if error < best_error and error < (1.0 - repair_config["fine_tune_min_improvement"]) * start_error:
            best_model = tuned
            best_error = error
            best_learning_rate = learning_rate
    # The chosen fine-tune must also lower the error on the outer held-out part, which it never saw.
    if best_learning_rate is not None and not passes_holdout(best_model, limits, repair_config):
        best_model = model
        best_learning_rate = None
    # Log the edit if fine-tuning was kept.
    if best_learning_rate is not None:
        update_holdout(best_model, limits)
        edits.append({"type": "fine_tune", "action_dimension": -1, "rule": "lr " + str(best_learning_rate),
                      "error_before": start_error, "error_after": best_error})
        record_step(best_model, limits, edits)
    # Give the best model back.
    return best_model


# What it does:
#   Runs one kind of edit on the model.
# Inputs:
#   edit_type: string, "settings", "relink", "new_rule" or "fine_tune".   model: the model being repaired.
#   data: the repair data.   limits: dictionary for accept_edit.   repair_config: the "repair" config section.
#   edits: list that collects the kept edits.
# Returns:
#   The model after this kind of edit.
def run_stage(edit_type, model, data, limits, repair_config, edits):
    # The number of transitions decides which edits are allowed.
    count = data["count"]
    if edit_type == "relink":
        # Re-linking from ONE transition picked wrong edits (steer<->gas), so it also needs a minimum
        # (config min_transitions_relink, 2; neotm.py allowed 1).
        if count >= repair_config["min_transitions_relink"]:
            relink_stage(model, data, limits, repair_config, edits)
    elif edit_type == "settings":
        # neotm.py line 799 — fitting a setting from one transition is not trustworthy: need at least 2.
        if count >= repair_config["min_transitions_settings"]:
            settings_stage(model, data, limits, repair_config, edits)
    elif edit_type == "new_rule":
        # neotm.py line 799 — a new rule also needs at least 2 transitions.
        if count >= repair_config["min_transitions_settings"]:
            model = new_rule_stage(model, data, limits, repair_config, edits)
    else:
        # neotm.py line 803 — fine-tuning checks its own minimum (5 transitions).
        model = fine_tune_stage(model, data, limits, repair_config, edits)
    # Give the model back.
    return model


# What it does:
#   Gives a copy of the model more spare rule slots, so that every action dimension can get a new rule. Spare slots
#   get no gradient in training (paper 4.3), so adding them after training changes nothing the model has learned: the
#   new slots start with zero codes and zero settings, and a new rule copies its code from the old rule when used.
# Inputs:
#   model: a WorldTheoryModel.   spare_rules: "motors" (as many spare slots as action dimensions) or a whole number.
# Returns:
#   A copy with at least that many spare slots (the background setting stays the last row of the settings).
def add_spare_slots(model, spare_rules):
    wanted = model.action_size if spare_rules == "motors" else int(spare_rules)
    extra = wanted - (model.num_slots - model.action_size)
    bigger = copy.deepcopy(model)
    if extra <= 0:
        return bigger
    device = bigger.codes.device
    old_slots = bigger.num_slots
    bigger.codes = torch.nn.Parameter(torch.cat([bigger.codes.data, torch.zeros(extra, bigger.codes.shape[1], device=device)]),
                                      requires_grad=False)
    # Insert zero rows for the new slots before the background row (the last row) of every settings table.
    zeros = torch.zeros(extra, bigger.theta_size, device=device)
    bigger.theta = torch.cat([bigger.theta[:old_slots], zeros, bigger.theta[old_slots:]])
    per_episode = bigger.theta_per_episode.data
    zeros_per_episode = torch.zeros(per_episode.shape[0], extra, bigger.theta_size, device=device)
    bigger.theta_per_episode = torch.nn.Parameter(torch.cat([per_episode[:, :old_slots], zeros_per_episode,
                                                             per_episode[:, old_slots:]], dim=1), requires_grad=False)
    bigger.num_slots = old_slots + extra
    bigger.config = dict(bigger.config)
    bigger.config["num_spare_codes"] = bigger.num_slots - bigger.action_size
    return bigger


# What it does:
#   Repairs the model on transitions from the changed world (Algorithm 1 of the paper).
# Inputs:
#   model: the pre-change WorldTheoryModel (never changed).
#   data: the repair data (see the top of this file).   repair_config: the "repair" config section.
#   start_model: None (start from the pre-change model) or an already repaired model to continue from
#   (the previous round's result).   rng: None (deterministic) or a numpy Generator (sample the edits, see pick).
# Returns:
#   repaired: the repaired model (a copy).
#   edits: list of dictionaries, one per kept edit: "type", "action_dimension", "rule", "error_before",
#   "error_after".
def repair(model, data, repair_config, start_model=None, rng=None):
    # neotm.py lines 775-778 — work on a full copy with every parameter frozen.
    if start_model is None:
        start_model = model
    repaired = add_spare_slots(start_model, repair_config["spare_rules_at_repair"])
    # Ours: the range of each command after the knobs (config command_low / command_high; the car's pedals in [0, 1]).
    if "command_low" in repair_config:
        repaired.command_low.copy_(torch.tensor(repair_config["command_low"], dtype=torch.float32))
        repaired.command_high.copy_(torch.tensor(repair_config["command_high"], dtype=torch.float32))
    freeze_model(repaired)
    # The list of kept edits.
    edits = []
    # With no transitions there is nothing to repair.
    if data["count"] == 0:
        # Ours, a test of a hedged start (config prior_gain, default 1 = off): before any data, every motor's gain is
        # scaled down, so the model trusts its action rules less until the data says they still hold.
        prior_gain = repair_config.get("prior_gain", 1.0)
        if prior_gain != 1.0:
            repaired.gain.fill_(prior_gain)
            edits.append({"type": "prior_gain", "action_dimension": -1, "rule": "gain " + str(prior_gain)})
        return repaired, edits
    # The noise floor: the model's held-out error in the normal world.
    epsilon_0 = model.epsilon_0.item()
    # With enough transitions, the LAST part of the buffer is held out: edits are fitted and ranked on the
    # first part, and kept only if the held-out error does not rise (otherwise repair over-fits 5-20 transitions).
    holdout = None
    fit_data = data
    if repair_config["holdout_check"] and data["count"] >= repair_config["holdout_min_transitions"]:
        num_heldout = max(1, int(data["count"] * repair_config["holdout_fraction"]))
        fit_data, holdout_data = split_data(repaired, data, num_heldout)
        # The rollout guard's settings travel with the held-out record, so every later measurement uses the same ones.
        holdout = {"full_data": data, "num_heldout": num_heldout, "error": measure_error(repaired, holdout_data),
                   "guard_config": repair_config, "rollout_error": guard_rollout_error(repaired, data, repair_config)}
    # neotm.py lines 782-783 / Algorithm 1 line 1 — E0: how much the change raised the error above the floor.
    # Ours: at least a share of the error itself. The repair window starts mid-episode with a warm memory, so
    # its error can fall below epsilon_0 (measured from a zero memory); E0 near 0 would let any edit pass.
    fit_error = measure_error(repaired, fit_data)
    excess_before = max(fit_error - epsilon_0, repair_config["min_excess_fraction"] * fit_error, 1e-9)
    # Ours (config normal_guard, see passes_holdout): the limit on the training-world error of every kept edit, from the
    # training-world episodes the caller put in data["normal"] (none: no check).
    normal = None
    if repair_config.get("normal_guard", False) and data.get("normal") is not None:
        error_on_normal = normal_world_error(repaired, data["normal"])
        normal = {"batch": data["normal"],
                  "limit": repair_config.get("normal_guard_factor", 3.0) * max(error_on_normal, fit_error, 1e-9)}
    limits = {"epsilon_0": epsilon_0, "E0": excess_before, "alpha": repair_config["alpha"], "beta": repair_config["beta"],
              "holdout": holdout, "fit_data": fit_data, "mode": repair_config["acceptance"], "rng": rng,
              "temperature": repair_config["sample_temperature"], "normal": normal}
    # Simplicity rule: the repair path starts with the unrepaired model (zero edits).
    limits["trace"] = [{"model": copy.deepcopy(repaired), "edits": 0, "error": score_error(repaired, limits)}]
    # Algorithm 1 line 2 — try the kinds of edit in the configured order.
    for edit_type in repair_config["edit_order"]:
        repaired = run_stage(edit_type, repaired, fit_data, limits, repair_config, edits)
        # The next stage must beat the model as it is now on the held-out part.
        update_holdout(repaired, limits)
        # Algorithm 1 lines 7-8 — stop as soon as less than 20% of the original excess error remains (threshold rule).
        remaining_excess = measure_error(repaired, fit_data) - epsilon_0
        if limits["mode"] != "mdl" and remaining_excess < repair_config["stop_fraction"] * excess_before:
            break
    # Simplicity rule (NEO, Eq. 5): of the repair path, keep the prefix of k edits with the lowest lambda^k x error.
    if limits["mode"] == "mdl":
        best_step = limits["trace"][0]
        best_cost = best_step["error"]
        for step in limits["trace"]:
            cost = (repair_config["mdl_lambda"] ** step["edits"]) * step["error"]
            if cost < best_cost:
                best_cost = cost
                best_step = step
        repaired = best_step["model"]
        edits = edits[: best_step["edits"]]
    # Give the repaired model and the edit log back.
    return repaired, edits


# What it does:
#   Repairs twice: from the pre-change model, and from the previous round's repaired model. The one with the lower
#   error on the held-out last part of the buffer is kept. (World Models' adaptation gets the same two starts.)
#   Starting over each round let wrong early edits come and go; continuing lets a good repair be kept.
# Inputs:
#   model: the pre-change model.   data: the repair data.   repair_config: the "repair" config section.
#   previous: None, or the previous round's repaired model.
# Returns:
#   repaired: the kept model.   edits: its edit log ("continue_previous" first if it started there).
def repair_with_previous(model, data, repair_config, previous=None):
    # Sample and vote (NEO's test-time search): with few enough transitions, many sampled repairs are made and the theory
    # most of them agree on is kept.
    # (From 2 transitions on: with fewer there is nothing to repair, and nothing to score the repairs on.)
    if repair_config["vote_samples"] > 1 and 2 <= data["count"] <= repair_config["vote_max_transitions"]:
        return repair_by_vote(model, data, repair_config, previous)
    repaired, edits = repair(model, data, repair_config)
    # Without a previous model, or too few transitions to hold any out, the fresh repair is kept.
    if previous is None:
        return repaired, edits
    if not repair_config["holdout_check"] or data["count"] < repair_config["holdout_min_transitions"]:
        return repaired, edits
    num_heldout = max(1, int(data["count"] * repair_config["holdout_fraction"]))
    limits = {"holdout": {"full_data": data, "num_heldout": num_heldout}}
    best = {"model": repaired, "edits": edits, "error": holdout_error(repaired, limits)}
    # The other start: the previous round's model, kept only if its repair is better on the held-out part.
    candidate, candidate_edits = repair(model, data, repair_config, start_model=previous)
    error = holdout_error(candidate, limits)
    if error < best["error"]:
        best = {"model": candidate, "edits": [{"type": "continue_previous"}] + candidate_edits, "error": error}
    return best["model"], best["edits"]


# What it does:
#   The theory a repair arrived at, as a short text: the links, and which settings, new rules and fine-tunes it used.
#   Two repairs with the same text explain the world the same way.
# Inputs:
#   model: a repaired model.   edits: its edit log.
# Returns:
#   A string.
def theory_signature(model, edits):
    pieces = ["links" + str(model.link.tolist()), "gains" + str(model.gain.cpu().numpy().round(2).tolist()),
              "offsets" + str(model.offset.cpu().numpy().round(2).tolist())]
    for edit in edits:
        if edit["type"] in ["settings", "new_rule", "fine_tune"]:
            pieces.append(edit["type"] + ":" + str(edit["action_dimension"]) + ":" + str(edit["rule"]))
    pieces = sorted(pieces)
    return "|".join(pieces)


# What it does:
#   Sample and vote: makes the deterministic repair and vote_samples - 1 sampled repairs from each start (the pre-change
#   model and, if there is one, the previous round's model), and keeps the theory that most of them reached. Ties go to
#   the lower error on the held-out part (or on the buffer when there are too few transitions to hold any out).
# Inputs:
#   model: the pre-change model.   data: the repair data.   repair_config: the "repair" config section.
#   previous: None, or the previous round's repaired model.
# Returns:
#   repaired: the kept model.   edits: its edit log ("continue_previous" first if it came from the previous model).
def repair_by_vote(model, data, repair_config, previous):
    starts = [["base", None]]
    if previous is not None:
        starts.append(["previous", previous])
    results = []
    for start_name, start_model in starts:
        for sample_index in range(repair_config["vote_samples"]):
            rng = None
            if sample_index > 0:
                rng = np.random.default_rng(sample_index)
            repaired, edits = repair(model, data, repair_config, start_model=start_model, rng=rng)
            results.append({"start": start_name, "model": repaired, "edits": edits,
                            "signature": theory_signature(repaired, edits)})
    # Count how many repairs reached each theory.
    votes = {}
    for result in results:
        votes[result["signature"]] = votes.get(result["signature"], 0) + 1
    # The error used to break ties.
    tie_limits = {"holdout": None, "fit_data": data}
    if data["count"] >= repair_config["holdout_min_transitions"]:
        tie_limits["holdout"] = {"full_data": data, "num_heldout": max(1, int(data["count"] * repair_config["holdout_fraction"]))}
    best = None
    for result in results:
        result["votes"] = votes[result["signature"]]
        result["error"] = score_error(result["model"], tie_limits)
        if best is None or result["votes"] > best["votes"] or (result["votes"] == best["votes"] and result["error"] < best["error"]):
            best = result
    edits = [{"type": "vote", "action_dimension": -1, "rule": str(best["votes"]) + "/" + str(len(results))}] + best["edits"]
    if best["start"] == "previous":
        edits = [{"type": "continue_previous"}] + edits
    return best["model"], edits
