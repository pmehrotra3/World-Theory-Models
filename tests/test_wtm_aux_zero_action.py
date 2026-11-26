# What this file is for:
#   Unit test of the World Theory Model: a zero action gives EXACTLY zero effect, and an unlinked
#   action dimension has exactly zero effect whatever its value.
# Which official file it ports:
#   None (it checks Eq. 8 of the paper in algorithms/world_theory_model_aux/memory/wtm.py).
# Which scripts use it:
#   Run it directly: python tests/test_wtm_aux_zero_action.py   (it also works with pytest).

# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "tests").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works from any folder.
sys.path.insert(0, PROJECT_ROOT)

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch

# The config reader and the World Theory Model.
from algorithms.world_theory_model_aux.data import load_config
from algorithms.world_theory_model_aux.memory.wtm import WorldTheoryModel


# What it does:
#   Builds a small untrained WTM with random settings, for the tests.
# Inputs: none.
# Returns:
#   model: a WorldTheoryModel with 4 training episodes and non-zero settings.
def build_test_model():
    # Fix the random numbers so the test is repeatable.
    torch.manual_seed(0)
    # Read the WTM config.
    config = load_config(os.path.join(PROJECT_ROOT, "configs", "carracing", "world_theory_model_aux.yaml"))["wtm"]
    # A change scale of 1 for every latent number, shape (32,).
    change_scale = np.ones(config["z_size"], dtype=np.float32)
    # Build the model with 4 training episodes.
    model = WorldTheoryModel(config, num_episodes=4, change_scale=change_scale)
    # Give the stored settings random values, so the rules really differ. Shape (K + 1, 2).
    model.theta = torch.randn(model.num_slots + 1, model.theta_size)
    # Give the model back.
    return model


# What it does:
#   Checks that a zero action gives exactly zero effect and leaves only the background change.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_zero_action_gives_exactly_zero_effect():
    # Build the model and random inputs: z (8, 32), h and c (8, 256).
    model = build_test_model()
    z = torch.randn(8, 32)
    state = (torch.randn(8, 256), torch.randn(8, 256))
    # An action of all zeros, shape (8, 3).
    zero_action = torch.zeros(8, 3)
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # The per-dimension effects for the zero action. Shape (8, 3, 64).
        theta_table = model.expand_theta(None, 8)
        effects = model.action_effects(z, state[0], zero_action, theta_table, model.link)
        # The full prediction for the zero action.
        change, next_state = model.forward(z, zero_action, state)
        # The background change alone: g([z, h], theta_0).
        z_and_h = torch.cat([z, state[0]], dim=-1)
        background = model.background_network(torch.cat([z_and_h, theta_table[:, model.num_slots]], dim=-1))
    # Every effect must be EXACTLY zero (not just small).
    assert torch.all(effects == 0.0)
    # With no action, the prediction must be EXACTLY the background change.
    assert torch.equal(change, background)
    # Report success.
    print("ok: zero action gives exactly zero effect; largest effect:", effects.abs().max().item())


# What it does:
#   Checks that a non-zero action does have an effect (so the test above is not passing trivially).
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_nonzero_action_has_an_effect():
    # Build the model and random inputs.
    model = build_test_model()
    z = torch.randn(8, 32)
    h = torch.randn(8, 256)
    # A random non-zero action, shape (8, 3).
    action = torch.rand(8, 3) + 0.1
    with torch.no_grad():
        # The per-dimension effects. Shape (8, 3, 64).
        effects = model.action_effects(z, h, action, model.expand_theta(None, 8), model.link)
    # Each action dimension must have a clearly non-zero effect.
    smallest_dimension_effect = effects.abs().amax(dim=(0, 2)).min().item()
    assert smallest_dimension_effect > 1e-6
    # Report success.
    print("ok: non-zero actions have effects; smallest per-dimension effect:", smallest_dimension_effect)


# What it does:
#   Checks that an unlinked action dimension (link = -1) has exactly zero effect, whatever its value.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_unlinked_dimension_has_exactly_zero_effect():
    # Build the model and random inputs.
    model = build_test_model()
    z = torch.randn(8, 32)
    state = (torch.randn(8, 256), torch.randn(8, 256))
    # Unlink action dimension 1 (gas): links [0, -1, 2].
    link = torch.tensor([0, -1, 2])
    # Two actions that differ ONLY in dimension 1. Shape (8, 3).
    action_a = torch.rand(8, 3)
    action_b = action_a.clone()
    action_b[:, 1] = torch.rand(8)
    with torch.no_grad():
        # The effects and the predictions for both actions.
        effects_a = model.action_effects(z, state[0], action_a, model.expand_theta(None, 8), link)
        change_a, next_state_a = model.forward(z, action_a, state, link=link)
        change_b, next_state_b = model.forward(z, action_b, state, link=link)
    # The unlinked dimension's effect must be EXACTLY zero.
    assert torch.all(effects_a[:, 1] == 0.0)
    # Changing the unlinked dimension's value must not change the predicted change of the latent.
    assert torch.equal(change_a, change_b)
    # With memory input "effect" the memory cannot see it either; with "action" the memory reads the raw action.
    if model.memory_input == "effect":
        assert torch.equal(next_state_a[0], next_state_b[0])
    # Report success.
    print("ok: an unlinked action dimension has exactly zero effect")


# Run every test when this file is run directly.
if __name__ == "__main__":
    test_zero_action_gives_exactly_zero_effect()
    test_nonzero_action_has_an_effect()
    test_unlinked_dimension_has_exactly_zero_effect()
    print("DONE: all WTM zero-action tests passed")
