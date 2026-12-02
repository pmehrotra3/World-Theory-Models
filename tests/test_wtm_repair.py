# What this file is for:
#   Unit test of repair: when the "world" is the model itself with two links swapped, repair must find
#   the swap by re-linking; and with unchanged data repair must change nothing.
# Which official file it ports:
#   None (it checks algorithms/world_theory_model/memory/repair.py).
# Which scripts use it:
#   Run it directly: python tests/test_wtm_repair.py   (it also works with pytest).

# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "tests").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works from any folder.
sys.path.insert(0, PROJECT_ROOT)

# torch is PyTorch: tensors and neural networks.
import torch
# copy makes a full copy of a model.
import copy

# The config reader, the repair function and the helper that builds a small untrained WTM.
from algorithms.world_theory_model.data import load_config
from algorithms.world_theory_model.memory.repair import repair, measure_error, passes_holdout, rollout_error, normal_world_error
from algorithms.world_theory_model.memory.wtm import freeze_model
from tests.test_wtm_zero_action import build_test_model


# What it does:
#   Builds a frozen test model whose actions have STRONG effects. (An untrained model's effects are tiny,
#   about 1e-6, and repair rightly treats such small errors as noise.)
# Inputs: none.
# Returns:
#   model: a frozen WorldTheoryModel with enlarged action effects.
def build_strong_model():
    # Build the small untrained model.
    model = build_test_model()
    # We only overwrite values, so no gradients are needed.
    with torch.no_grad():
        # Enlarge the last layer of the action network and of the mixing network 100 times each.
        model.action_network[4].weight.mul_(100.0)
        model.mixing_network[6].weight.mul_(100.0)
    # Freeze everything, as after training.
    freeze_model(model)
    # Give the model back.
    return model


# What it does:
#   Makes repair data whose "real world" is the model itself with the given links.
# Inputs:
#   model: the WorldTheoryModel.   true_link: tensor (3,), the links of the "real world".
#   num_transitions: whole number n.   true_gain: None (all motors as trained) or tensor (3,), the real motor gains.
# Returns:
#   data: repair data: "batch" with "z", "mu" (1, n + 1, 32), "action" (1, n + 1, 3); "state"; "count".
def make_data_from_model(model, true_link, num_transitions, true_gain=None):
    # Random latents and random actions for n + 1 frames.
    z = torch.randn(1, num_transitions + 1, 32)
    action = torch.rand(1, num_transitions + 1, 3)
    # The memory starts at zero.
    state = model.initial_state(1)
    # What the "real world" does: the model's own prediction with the true links and gains. Shape (1, n, 32).
    with torch.no_grad():
        changes, hidden, final_state = model.run_sequence(z[:, :-1], action[:, :-1], state, link=true_link,
                                                          gain=true_gain)
    # Build latent means whose normalized one-step changes are exactly those predictions.
    mu = torch.zeros(1, num_transitions + 1, 32)
    for time_index in range(num_transitions):
        mu[:, time_index + 1] = mu[:, time_index] + changes[:, time_index] * model.change_scale
    # Pack the repair data.
    data = {"batch": {"z": z, "mu": mu, "action": action}, "state": state, "count": num_transitions}
    # Give it back.
    return data


# What it does:
#   Checks that repair finds a swap of the gas and brake links.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_repair_finds_swapped_links():
    # Build the model, freeze it, and read the repair config.
    model = build_strong_model()
    repair_config = load_config(os.path.join(PROJECT_ROOT, "configs", "carracing", "world_theory_model.yaml"))["repair"]
    # Try the re-link edit first in this test.
    repair_config["edit_order"] = ["relink", "settings", "new_rule", "fine_tune"]
    # The "real world" has gas and brake swapped: links [0, 2, 1]. Use 20 transitions (the car config needs 10 for an edit).
    data = make_data_from_model(model, torch.tensor([0, 2, 1]), 20)
    # The error before repair must be clearly above zero.
    error_before = measure_error(model, data)
    # Repair the model.
    repaired, edits = repair(model, data, repair_config)
    error_after = measure_error(repaired, data)
    # Report what happened.
    print("ok: swap repair: error", round(error_before, 6), "->", round(error_after, 8), "links",
          repaired.link.tolist(), "edits", [edit["type"] for edit in edits])
    # Repair must end with the swapped links and an error far below the error before.
    assert repaired.link.tolist() == [0, 2, 1]
    assert error_after < 1e-3 * error_before
    # Both kept edits must be re-links.
    assert len(edits) == 2
    assert edits[0]["type"] == "relink" and edits[1]["type"] == "relink"
    # The pre-change model must be untouched.
    assert model.link.tolist() == [0, 1, 2]


# What it does:
#   Checks that repair changes nothing when the world did not change.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_repair_keeps_an_unchanged_world():
    # Build the model, freeze it, and read the repair config (default edit order).
    model = build_strong_model()
    repair_config = load_config(os.path.join(PROJECT_ROOT, "configs", "carracing", "world_theory_model.yaml"))["repair"]
    # The "real world" is the model with its own links.
    data = make_data_from_model(model, torch.tensor([0, 1, 2]), 10)
    # Repair the model.
    repaired, edits = repair(model, data, repair_config)
    # Report what happened.
    print("ok: unchanged world: edits", edits, "links", repaired.link.tolist())
    # No edit may be kept and the links must be unchanged.
    assert len(edits) == 0
    assert repaired.link.tolist() == [0, 1, 2]


# What it does:
#   Checks that repair unlinks an action dimension that stopped having any effect.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_repair_unlinks_a_dead_action():
    # Build the model, freeze it, and read the repair config with re-link first.
    model = build_strong_model()
    repair_config = load_config(os.path.join(PROJECT_ROOT, "configs", "carracing", "world_theory_model.yaml"))["repair"]
    repair_config["edit_order"] = ["relink", "settings", "new_rule", "fine_tune"]
    # The "real world" has a dead brake: links [0, 1, -1]. Use 20 transitions (the car config needs 10 for an edit).
    data = make_data_from_model(model, torch.tensor([0, 1, -1]), 20)
    # Repair the model.
    repaired, edits = repair(model, data, repair_config)
    # Report what happened.
    print("ok: dead action repair from 20 transitions: links", repaired.link.tolist())
    # The brake must be unlinked.
    assert repaired.link.tolist() == [0, 1, -1]


# What it does:
#   Checks that repair finds a reversed motor with the motor knobs: gain -1, links unchanged.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_repair_reverses_a_flipped_action():
    # Build the model, freeze it, and read the repair config (default edit order, motor knobs on).
    model = build_strong_model()
    repair_config = load_config(os.path.join(PROJECT_ROOT, "configs", "carracing", "world_theory_model.yaml"))["repair"]
    # The "real world" has the STEERING reversed: gains [-1, 1, 1], links unchanged. Use 20 transitions (the car config needs 10 for an edit). (The steering is
    # the car's one symmetric command; the pedals live in [0, 1] and the car's repair config does not let them reverse.)
    data = make_data_from_model(model, torch.tensor([0, 1, 2]), 20, torch.tensor([-1.0, 1.0, 1.0]))
    error_before = measure_error(model, data)
    # Repair the model.
    repaired, edits = repair(model, data, repair_config)
    error_after = measure_error(repaired, data)
    # Report what happened.
    print("ok: reversed motor: error", round(error_before, 6), "->", round(error_after, 8), "gains",
          repaired.gain.tolist(), "edits", [edit["type"] + ":" + str(edit["rule"]) for edit in edits])
    # The steering gain must be close to -1 (found as a reversal or as a fitted gain), the links unchanged, the error tiny.
    assert abs(float(repaired.gain[0]) + 1.0) < 0.15
    assert abs(float(repaired.gain[1]) - 1.0) < 0.15 and abs(float(repaired.gain[2]) - 1.0) < 0.15
    assert repaired.link.tolist() == [0, 1, 2]
    assert error_after < 0.05 * error_before
    # The pre-change model must be untouched.
    assert model.gain.tolist() == [1.0, 1.0, 1.0]


# What it does:
#   Checks that repair finds a weaker motor with the motor knobs: a gain near 0.4 instead of unlinking it.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_repair_fits_a_weak_action():
    # Build the model, freeze it, and read the repair config (default edit order, motor knobs on).
    model = build_strong_model()
    repair_config = load_config(os.path.join(PROJECT_ROOT, "configs", "carracing", "world_theory_model.yaml"))["repair"]
    # The "real world" has the gas at 40% strength: gains [1, 0.4, 1]. Use 20 transitions (the car config needs 10 for an edit).
    data = make_data_from_model(model, torch.tensor([0, 1, 2]), 20, torch.tensor([1.0, 0.4, 1.0]))
    error_before = measure_error(model, data)
    # Repair the model.
    repaired, edits = repair(model, data, repair_config)
    error_after = measure_error(repaired, data)
    # Report what happened.
    print("ok: weak motor: error", round(error_before, 6), "->", round(error_after, 8), "gains",
          repaired.gain.tolist(), "edits", [edit["type"] + ":" + str(edit["rule"]) for edit in edits])
    # The gas must stay linked with a gain near 0.4, and the error must drop a lot.
    assert repaired.link.tolist() == [0, 1, 2]
    assert 0.25 < float(repaired.gain[1]) < 0.55
    assert error_after < 0.1 * error_before


# What it does:
#   Checks the two guards of the sixth car run: the training-world check rejects an edit that makes the theory absurd on
#   training-world episodes, and the rollout guard's many-start rollout error is a sane number.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_guards_reject_an_absurd_edit():
    # Build the model, 20 transitions of its own world, and 30 "training-world" transitions of the same world.
    model = build_strong_model()
    data = make_data_from_model(model, torch.tensor([0, 1, 2]), 20)
    normal_batch = make_data_from_model(model, torch.tensor([0, 1, 2]), 30)["batch"]
    # The limit: three times the model's own training-world error (at least a small number).
    error_on_normal = normal_world_error(model, normal_batch)
    limits = {"holdout": None, "normal": {"batch": normal_batch, "limit": 3.0 * max(error_on_normal, 0.01)}}
    repair_config = {"holdout_min_improvement": 0.02}
    # The model as it is passes.
    assert passes_holdout(model, limits, repair_config)
    # A model whose settings are fifty times too large predicts absurd changes: it must be rejected.
    broken = copy.deepcopy(model)
    with torch.no_grad():
        broken.theta = broken.theta * 50.0
    error_broken = normal_world_error(broken, normal_batch)
    print("ok: training-world check: error", round(error_on_normal, 6), "limit", round(limits["normal"]["limit"], 6),
          "broken", round(error_broken, 3))
    assert error_broken > limits["normal"]["limit"]
    assert not passes_holdout(broken, limits, repair_config)
    # The rollout error with a start every 5 frames and 10-step rollouts is a finite, non-negative number, and the
    # broken model's is far larger.
    error_many_starts = rollout_error(model, data, 10, 5)
    error_many_starts_broken = rollout_error(broken, data, 10, 5)
    print("ok: rollout error, starts every 5 frames:", round(error_many_starts, 6), "broken", round(error_many_starts_broken, 3))
    assert error_many_starts >= 0.0 and error_many_starts == error_many_starts
    assert error_many_starts_broken > 10.0 * max(error_many_starts, 0.01)


# Run every test when this file is run directly.
if __name__ == "__main__":
    test_repair_finds_swapped_links()
    test_repair_keeps_an_unchanged_world()
    test_repair_unlinks_a_dead_action()
    test_repair_reverses_a_flipped_action()
    test_repair_fits_a_weak_action()
    test_guards_reject_an_absurd_edit()
    print("DONE: all WTM repair tests passed")
