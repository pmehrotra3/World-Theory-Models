# What this file is for:
#   Unit test of the World Theory Model's offset knob and the fit bounds: with every offset at 0 a zero command gives
#   exactly zero effect (as before); an offset of 1 on a motor gives the same effect as commanding 1 with offset 0; the
#   repair's offset fit recovers a stuck command from data made by the model itself; and the bounded settings fit never
#   leaves its range.
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly: python tests/test_wtm_offset.py   (it also works with pytest).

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

# The config reader, the World Theory Model and the fits.
from algorithms.world_theory_model.data import load_config
from algorithms.world_theory_model.memory.wtm import WorldTheoryModel, fit_offset, fit_theta


# What it does:
#   Builds a small untrained car WTM with random weights and settings, for the tests.
# Inputs: none.   Returns: model: a WorldTheoryModel in eval mode.
def build_test_model():
    torch.manual_seed(0)
    config = load_config(os.path.join(PROJECT_ROOT, "configs", "carracing", "world_theory_model.yaml"))["wtm"]
    change_scale = np.ones(config["z_size"], dtype=np.float32)
    model = WorldTheoryModel(config, num_episodes=4, change_scale=change_scale)
    with torch.no_grad():
        model.theta_per_episode.normal_(0.0, 0.5)
    model.theta = model.theta_per_episode[0].detach().clone()
    model.eval()
    return model


# What it does:
#   A zero command with zero offsets gives exactly zero effect; an offset of 1 equals commanding 1.
# Inputs: none.   Returns: nothing (it raises on failure).
def test_offset_acts_like_a_command():
    model = build_test_model()
    z = torch.randn(2, model.z_size)
    h = torch.zeros(2, model.rnn_size)
    theta_table = model.expand_theta(None, 2)
    zero = torch.zeros(2, model.action_size)
    effects = model.action_effects(z, h, zero, theta_table, model.link)
    assert torch.all(effects == 0.0), "a zero command with zero offsets must give exactly zero effect"
    offset = torch.zeros(model.action_size)
    offset[0] = 1.0
    with_offset = model.action_effects(z, h, zero, theta_table, model.link, offset=offset)
    command = zero.clone()
    command[:, 0] = 1.0
    with_command = model.action_effects(z, h, command, theta_table, model.link)
    assert torch.allclose(with_offset, with_command, atol=1e-6), "offset 1 must act like commanding 1"


# What it does:
#   The offset fit recovers a stuck command: the model itself generates a sequence with offset 0.7 on motor 1, and
#   fitting the offset from zero (bounded to [-1, 1]) lands near 0.7.
# Inputs: none.   Returns: nothing.
def test_offset_fit_recovers_a_stuck_command():
    model = build_test_model()
    torch.manual_seed(1)
    length = 12
    z = torch.randn(1, length, model.z_size)
    # Commands in [-1, 0.2], so that command + 0.7 stays inside the model's command range of [-1, 1].
    action = torch.rand(1, length, model.action_size) * 1.2 - 1.0
    true_offset = torch.zeros(model.action_size)
    true_offset[1] = 0.7
    # The real next means: the model's own predicted changes with the true offset (change_scale is 1).
    with torch.no_grad():
        changes, hidden, final_state = model.run_sequence(z[:, :-1], action[:, :-1], model.initial_state(1),
                                                          offset=true_offset)
    # The means: a walk whose steps are exactly those changes (the target of a fit is mu[t + 1] - mu[t]).
    mu = z.clone()
    for t in range(length - 1):
        mu[:, t + 1] = mu[:, t] + changes[:, t]
    batch = {"z": z, "mu": mu, "action": action}
    fitted = fit_offset(model, batch, [1], 200, 0.05, bound=1.0)
    assert abs(float(fitted[1]) - 0.7) < 0.15, "the offset fit should recover 0.7, got " + str(float(fitted[1]))
    assert float(fitted[0]) == 0.0 and float(fitted[2]) == 0.0, "only the fitted motor's offset may change"


# What it does:
#   The bounded settings fit never leaves [-bound, bound], even when the data pulls hard.
# Inputs: none.   Returns: nothing.
def test_theta_fit_respects_the_bound():
    model = build_test_model()
    torch.manual_seed(2)
    z = torch.randn(1, 8, model.z_size)
    action = torch.rand(1, 8, model.action_size) * 2.0 - 1.0
    # Targets far away from anything the model predicts: an unbounded fit would run off.
    mu = z + 50.0
    batch = {"z": z, "mu": mu, "action": action}
    fitted = fit_theta(model, batch, [0], 100, 1.0, bound=3.0)
    assert float(fitted.abs().max()) <= 3.0 + 1e-6, "a bounded settings fit left its range"


# Run the tests when this file is run directly.
if __name__ == "__main__":
    test_offset_acts_like_a_command()
    test_offset_fit_recovers_a_stuck_command()
    test_theta_fit_respects_the_bound()
    print("PASS: the offset knob and the fit bounds behave")
