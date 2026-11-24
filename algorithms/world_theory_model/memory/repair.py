# What this file is for:
#   Repairing the World Theory Model after the world changes (paper section 4.4, Algorithm 1).
#   Given a few real transitions from the changed world, it fixes the model with the cheapest edit that works:
#     settings  - refit the setting of one rule (or of the background),
#     relink    - link an action dimension to another rule, or to none,
#     new_rule  - put a new rule in a spare code,
#     fine_tune - train all weights (last resort).
#   The order of the edits comes from the config. Every repair starts from the pre-change model.
# Which official file it ports:
#   Port of our own .claude/neotm.py, PART 6 (relink_stage, theta_stage, new_rule_stage, fine_tune,
#   fine_tune_stage, repair), adapted to latent sequences with an LSTM memory. Lines copied from it are
#   marked "neotm.py line N". The paper's Algorithm 1 is in references/paper_method_notes.md.
# Which scripts use it:
#   scripts/07_adapt.py --algo wtm.

# copy makes full copies of models, so a trial edit never changes the model being repaired.
import copy
# torch is PyTorch: tensors and automatic gradients.
import torch

# fit_theta refits rows of the settings table; freeze_model switches all gradients off.
from algorithms.world_theory_model.memory.wtm import fit_theta, freeze_model

# The data of a repair is always the same three things, so we pass them around as one dictionary "data":
#   data["batch"]:  dictionary with "z", "mu" (1, n + 1, 32) and "action" (1, n + 1, 3): the n real transitions
#                   collected since the change, in time order (frame n is only used as the last "next" frame),
#   data["state"]:  pair (h, c), each (1, 256): the memory at the first transition,
#   data["count"]:  n, the number of transitions.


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
    # neotm.py line 787 — it must remove at least alpha (10%) of the excess error still left ...
    remaining_excess = max(base_error - limits["epsilon_0"], 1e-9)
    enough_of_remaining = improvement >= limits["alpha"] * remaining_excess
    # neotm.py line 787 — ... and at least beta (5%) of the original excess error. This rejects noise-fitting.
    enough_of_original = improvement >= limits["beta"] * limits["E0"]
    # Both conditions must hold (Eq. 14: improvement >= max of the two thresholds).
    return enough_of_remaining and enough_of_original


# What it does:
#   The held-out check of an edit (W21): with the edit applied to the model, the error on the last part of the
#   buffer (not used for fitting) must not rise. Guards against edits that only fit the first transitions.
# Inputs:
#   model: the model WITH the candidate edit applied.   limits: dictionary; limits["holdout"] is None (no check)
#   or a dictionary with "data" (the held-out repair data) and "error" (the held-out error before the edit).
#   repair_config: the "repair" config section ("holdout_tolerance": allowed relative rise).
# Returns:
#   True if the edit passes (or no check is active), else False.
def passes_holdout(model, limits, repair_config):
    # No held-out part (too few transitions, or the check is switched off): the edit passes.
    if limits["holdout"] is None:
        return True
    # The held-out error with the edit applied; the memory is rolled through the fit part by the edited model.
    error_after = measure_error(model, limits["holdout"]["data"])
    # Pass if the held-out error did not rise by more than the tolerance.
    return error_after <= limits["holdout"]["error"] * (1.0 + repair_config["holdout_tolerance"])


# What it does:
#   Finds the swap of two action dimensions' links with the lowest error.
#   (Ours, not in neotm.py: a crossed pair needs TWO single re-links, and the first one alone can make the
#   error worse, so the one-at-a-time search can miss a swap. Trying the pair as one edit fixes that.)
# Inputs:
#   model: the model being repaired.   data: the repair data.
# Returns:
#   best: None, or a dictionary with "error", "dimension", "rule", "second_dimension" and "second_rule".
def find_best_swap(model, data):
    # The best swap found so far: none yet.
    best = None
    # Go through every pair of different action dimensions.
    for first in range(model.action_size):
        for second in range(first + 1, model.action_size):
            # The rules the two dimensions use now.
            first_rule = int(model.link[first])
            second_rule = int(model.link[second])
            # Swapping two equal links changes nothing: skip.
            if first_rule == second_rule:
                continue
            # Try the swap, measure the error, and undo it.
            model.link[first] = second_rule
            model.link[second] = first_rule
            error = measure_error(model, data)
            model.link[first] = first_rule
            model.link[second] = second_rule
            # Keep it if it is the lowest error so far.
            if best is None or error < best["error"]:
                best = {"error": error, "dimension": first, "rule": second_rule, "second_dimension": second,
                        "second_rule": first_rule}
    # Give the best swap back.
    return best


# What it does:
#   Finds the single re-link with the lowest error: every action dimension, every other rule or "none".
# Inputs:
#   model: the model being repaired.   data: the repair data.
# Returns:
#   best: None, or a dictionary with "error", "dimension", "rule" (-1 means unlinked), and
#   "second_dimension" = None (a single re-link moves only one dimension).
def find_best_relink(model, data):
    # The best re-link found so far: none yet.
    best = None
    # neotm.py line 542 — try every action dimension ...
    for dimension in range(model.action_size):
        # neotm.py line 544 — ... with every option: the rules 0..m-1, or -1 for "no rule".
        for rule in list(range(model.action_size)) + [-1]:
            # neotm.py lines 546-547 — skip the option this dimension already uses.
            old_rule = int(model.link[dimension])
            if rule == old_rule:
                continue
            # neotm.py lines 551-556 — try it, measure the error, and undo it.
            model.link[dimension] = rule
            error = measure_error(model, data)
            model.link[dimension] = old_rule
            # neotm.py lines 558-559 — keep it if it is the lowest error so far.
            if best is None or error < best["error"]:
                best = {"error": error, "dimension": dimension, "rule": rule, "second_dimension": None,
                        "second_rule": None}
    # Give the best re-link back.
    return best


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
        # Find the best single re-link.
        best = find_best_relink(model, data)
        # Ours: also try swapping the links of two dimensions as ONE edit, if the config allows it.
        if repair_config["relink_try_swaps"]:
            best_swap = find_best_swap(model, data)
            # Use the swap if it has a lower error than the best single re-link.
            if best_swap is not None and (best is None or best_swap["error"] < best["error"]):
                best = best_swap
        # neotm.py line 562 — if the best re-link is "no rule" and we have at least 2 transitions,
        # try keeping the link and refitting that rule's setting instead.
        if best is not None and best["rule"] == -1 and data["count"] >= repair_config["min_transitions_settings"]:
            # neotm.py lines 564-565 — the dimension and the rule it uses now.
            dimension = best["dimension"]
            rule = int(model.link[dimension])
            # neotm.py lines 567-572 — fit only that rule's setting, test it, then undo.
            fitted_theta = fit_theta(model, data["batch"], [rule], repair_config["theta_fit_steps"],
                                     repair_config["theta_fit_learning_rate"], data["state"])
            saved_theta = model.theta
            model.theta = fitted_theta
            refit_error = measure_error(model, data)
            model.theta = saved_theta
            # neotm.py lines 574-577 — if the refit beats unlinking and clearly helps (also held out), keep the refit.
            model.theta = fitted_theta
            refit_passes = passes_holdout(model, limits, repair_config)
            model.theta = saved_theta
            if refit_error < best["error"] and accept_edit(refit_error, base_error, limits) and refit_passes:
                model.theta = fitted_theta
                edits.append({"type": "settings", "action_dimension": dimension, "rule": rule,
                              "error_before": base_error, "error_after": refit_error})
                continue
        # neotm.py lines 579-580 — stop if the best re-link does not clearly beat the base error.
        if best is None or not accept_edit(best["error"], base_error, limits):
            break
        # W21 — apply the re-link (and its second half for a swap) and check it on the held-out transitions.
        old_links = model.link.clone()
        model.link[best["dimension"]] = best["rule"]
        if best["second_dimension"] is not None:
            model.link[best["second_dimension"]] = best["second_rule"]
        if not passes_holdout(model, limits, repair_config):
            # The re-link fits the first transitions but not the later ones: undo it and stop re-linking.
            model.link.copy_(old_links)
            break
        # neotm.py line 582 — the re-link is kept; log it.
        edits.append({"type": "relink", "action_dimension": best["dimension"], "rule": best["rule"],
                      "error_before": base_error, "error_after": best["error"]})
        # A swap also moved the second dimension; log it as a second re-link of the same edit.
        if best["second_dimension"] is not None:
            edits.append({"type": "relink", "action_dimension": best["second_dimension"], "rule": best["second_rule"],
                          "error_before": base_error, "error_after": best["error"]})


# What it does:
#   The settings edit: refits the setting of one rule (or of the background) at a time, keeps the best
#   refit while it helps enough, then repeats with the other rows.
# Inputs:
#   model: the model being repaired (changed in place).   data: the repair data.
#   limits: dictionary for accept_edit.   repair_config: the "repair" config section.
#   edits: list that collects the kept edits.
# Returns: nothing.
def settings_stage(model, data, limits, repair_config, edits):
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
        # The best refit found so far this round: none yet.
        best = None
        for row in candidate_rows:
            # neotm.py lines 607-608 — skip rows already refitted in this stage.
            if row in fitted_rows:
                continue
            # neotm.py line 610 — fit only this row on the changed-world data.
            fitted_theta = fit_theta(model, data["batch"], [row], repair_config["theta_fit_steps"],
                                     repair_config["theta_fit_learning_rate"], data["state"])
            # neotm.py lines 612-618 — try the refitted settings, measure the error, and undo.
            saved_theta = model.theta
            model.theta = fitted_theta
            error = measure_error(model, data)
            model.theta = saved_theta
            # neotm.py lines 620-621 — keep it if it is the lowest error so far.
            if best is None or error < best["error"]:
                best = {"error": error, "row": row, "theta": fitted_theta}
        # neotm.py lines 623-624 — stop if nothing was tried or the best refit does not clearly help.
        if best is None or not accept_edit(best["error"], base_error, limits):
            break
        # W21 — the refit must also hold on the held-out transitions.
        saved_theta = model.theta
        model.theta = best["theta"]
        if not passes_holdout(model, limits, repair_config):
            model.theta = saved_theta
            break
        # neotm.py lines 626-627 — the refit is kept; mark the row as done.
        fitted_rows.append(best["row"])
        # Log the edit. The background row is logged with rule = "background" and no action dimension.
        if best["row"] == model.num_slots:
            edits.append({"type": "settings", "action_dimension": -1, "rule": "background",
                          "error_before": base_error, "error_after": best["error"]})
        else:
            edits.append({"type": "settings", "action_dimension": int((model.link == best["row"]).nonzero()[0]),
                          "rule": best["row"], "error_before": base_error, "error_after": best["error"]})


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
                            repair_config["theta_fit_learning_rate"], data["state"])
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
    # neotm.py line 648 — the current error.
    base_error = measure_error(model, data)
    # neotm.py lines 652-653 — if less than 20% of the original excess is left, there is nothing to add.
    if base_error - limits["epsilon_0"] <= repair_config["stop_fraction"] * limits["E0"]:
        return model
    # neotm.py lines 661-663 — the rule slots nobody uses: where the new rule can go.
    free_slots = []
    for slot in range(model.num_slots):
        if not bool((model.link == slot).any()):
            free_slots.append(slot)
    # neotm.py lines 667-668 — give up if no slot is free.
    if len(free_slots) == 0:
        return model
    # Try a new rule for every linked action dimension and remember the best trial.
    best = None
    for dimension in range(model.action_size):
        # neotm.py line 667 — an unlinked dimension has no rule to copy.
        if int(model.link[dimension]) < 0:
            continue
        # Train a new rule for this dimension in the first free slot.
        trial = train_new_rule(model, data, dimension, free_slots[0], repair_config)
        # neotm.py line 701 — measure the error with the new rule.
        error = measure_error(trial, data)
        if best is None or error < best["error"]:
            best = {"error": error, "dimension": dimension, "trial": trial}
    # neotm.py lines 704-706 — keep the new rule only if it clearly helps (also on the held-out transitions, W21).
    if best is not None and accept_edit(best["error"], base_error, limits) and passes_holdout(best["trial"], limits, repair_config):
        edits.append({"type": "new_rule", "action_dimension": best["dimension"], "rule": free_slots[0],
                      "error_before": base_error, "error_after": best["error"]})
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
#   model: the model being repaired.   data: the repair data.   repair_config: the "repair" config section.
#   edits: list that collects the kept edits.
# Returns:
#   The repaired model (a fine-tuned copy if it helped, else the same model).
def fine_tune_stage(model, data, repair_config, edits):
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
    # Log the edit if fine-tuning was kept.
    if best_learning_rate is not None:
        edits.append({"type": "fine_tune", "action_dimension": -1, "rule": "lr " + str(best_learning_rate),
                      "error_before": start_error, "error_after": best_error})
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
        # Re-linking from ONE transition picked wrong edits in the pilot (steer<->gas), so it also needs a minimum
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
        model = fine_tune_stage(model, data, repair_config, edits)
    # Give the model back.
    return model


# What it does:
#   Repairs the model on transitions from the changed world (Algorithm 1 of the paper).
# Inputs:
#   model: the pre-change WorldTheoryModel (never changed; every repair starts from it).
#   data: the repair data (see the top of this file).   repair_config: the "repair" config section.
# Returns:
#   repaired: the repaired model (a copy).
#   edits: list of dictionaries, one per kept edit: "type", "action_dimension", "rule", "error_before",
#   "error_after".
def repair(model, data, repair_config):
    # neotm.py lines 775-778 — work on a full copy with every parameter frozen.
    repaired = copy.deepcopy(model)
    freeze_model(repaired)
    # The list of kept edits.
    edits = []
    # With no transitions there is nothing to repair.
    if data["count"] == 0:
        return repaired, edits
    # The noise floor: the model's held-out error in the normal world.
    epsilon_0 = model.epsilon_0.item()
    # W21 — with enough transitions, the LAST part of the buffer is held out: edits are fitted and ranked on the
    # first part, and kept only if the held-out error does not rise (repair over-fitted 5-20 transitions in the pilot).
    holdout = None
    fit_data = data
    if repair_config["holdout_check"] and data["count"] >= repair_config["holdout_min_transitions"]:
        num_heldout = max(1, int(data["count"] * repair_config["holdout_fraction"]))
        fit_data, holdout_data = split_data(repaired, data, num_heldout)
        holdout = {"data": holdout_data, "error": measure_error(repaired, holdout_data)}
    # neotm.py lines 782-783 / Algorithm 1 line 1 — E0: how much the change raised the error above the floor.
    excess_before = max(measure_error(repaired, fit_data) - epsilon_0, 1e-9)
    limits = {"epsilon_0": epsilon_0, "E0": excess_before, "alpha": repair_config["alpha"], "beta": repair_config["beta"],
              "holdout": holdout}
    # Algorithm 1 line 2 — try the kinds of edit in the configured order.
    for edit_type in repair_config["edit_order"]:
        repaired = run_stage(edit_type, repaired, fit_data, limits, repair_config, edits)
        # The held-out part is replayed by the edited model from the memory after the fit part: refresh its start
        # state and its reference error after each stage.
        if holdout is not None:
            fit_data, holdout_data = split_data(repaired, data, num_heldout)
            holdout["data"] = holdout_data
            holdout["error"] = measure_error(repaired, holdout_data)
        # Algorithm 1 lines 7-8 — stop as soon as less than 20% of the original excess error remains.
        remaining_excess = measure_error(repaired, fit_data) - epsilon_0
        if remaining_excess < repair_config["stop_fraction"] * excess_before:
            break
    # Give the repaired model and the edit log back.
    return repaired, edits
