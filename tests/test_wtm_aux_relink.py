# What this file is for:
#   Unit test of the World Theory Model: swapping two links swaps their predicted effects.
#   A rule's effect depends only on (rule, state, action value), not on which action dimension carries it.
# Which official file it ports:
#   None (it checks Eqs. 8-9 of the paper in algorithms/world_theory_model_aux/memory/wtm.py).
# Which scripts use it:
#   Run it directly: python tests/test_wtm_aux_relink.py   (it also works with pytest).

# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "tests").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works from any folder.
sys.path.insert(0, PROJECT_ROOT)

# torch is PyTorch: tensors and neural networks.
import torch

# The helper that builds a small untrained WTM with random settings.
from tests.test_wtm_aux_zero_action import build_test_model


# What it does:
#   Checks that swapping the links of gas and brake swaps their effects.
#   Original links [0, 1, 2] with action (steer, x, y): gas effect = rule 1 on x, brake effect = rule 2 on y.
#   Swapped links [0, 2, 1] with action (steer, y, x): gas effect = rule 2 on y, brake effect = rule 1 on x.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_swapping_links_swaps_effects():
    # Build the model and random inputs: z (8, 32), h (8, 256).
    model = build_test_model()
    z = torch.randn(8, 32)
    h = torch.randn(8, 256)
    # The original action, shape (8, 3).
    action = torch.rand(8, 3)
    # The same action with the gas and brake VALUES exchanged (as a pedal swap does).
    swapped_action = action.clone()
    swapped_action[:, 1] = action[:, 2]
    swapped_action[:, 2] = action[:, 1]
    # The original links and the links with gas and brake exchanged.
    original_link = torch.tensor([0, 1, 2])
    swapped_link = torch.tensor([0, 2, 1])
    # The settings table for the batch. Shape (8, K + 1, 2).
    theta_table = model.expand_theta(None, 8)
    with torch.no_grad():
        # The per-dimension effects in both cases. Shape (8, 3, 64).
        original_effects = model.action_effects(z, h, action, theta_table, original_link)
        swapped_effects = model.action_effects(z, h, swapped_action, theta_table, swapped_link)
    # Steering is untouched: its effect must be the same.
    assert torch.allclose(original_effects[:, 0], swapped_effects[:, 0], atol=1e-6)
    # The gas dimension now produces what the brake dimension produced before, and the other way around.
    assert torch.allclose(swapped_effects[:, 1], original_effects[:, 2], atol=1e-6)
    assert torch.allclose(swapped_effects[:, 2], original_effects[:, 1], atol=1e-6)
    # The total effect E is therefore the same, so the prediction is the same.
    assert torch.allclose(original_effects.sum(dim=1), swapped_effects.sum(dim=1), atol=1e-5)
    # Report success.
    print("ok: swapping the links of gas and brake swaps their effects")


# What it does:
#   Checks that re-linking matters: with the ORIGINAL action, swapped links give different effects.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_relinking_changes_the_prediction():
    # Build the model and random inputs.
    model = build_test_model()
    z = torch.randn(8, 32)
    state = (torch.randn(8, 256), torch.randn(8, 256))
    action = torch.rand(8, 3)
    with torch.no_grad():
        # The prediction with the original links and with gas and brake re-linked.
        change_original, next_state = model.forward(z, action, state, link=torch.tensor([0, 1, 2]))
        change_relinked, next_state = model.forward(z, action, state, link=torch.tensor([0, 2, 1]))
    # The two predictions must differ clearly.
    largest_difference = (change_original - change_relinked).abs().max().item()
    assert largest_difference > 1e-6
    # Report success.
    print("ok: re-linking changes the prediction; largest difference:", largest_difference)


# Run every test when this file is run directly.
if __name__ == "__main__":
    test_swapping_links_swaps_effects()
    test_relinking_changes_the_prediction()
    print("DONE: all WTM re-link tests passed")
