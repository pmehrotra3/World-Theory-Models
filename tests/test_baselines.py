# What this file is for:
#   Unit test of the five baseline memories (algorithms/<name>/, one folder each): every one builds from the config, gives
#   finite losses of the right shape on a random sequence batch, predicts one step and a sequence's final memory in
#   the right shapes, saves and loads back to the same prediction, and fine-tunes one step without error.
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly: python tests/test_baselines.py   (it also works with pytest).

# os builds file paths; sys lets us add the project folder to the import path; tempfile gives a folder to save in.
import os
import sys
import tempfile

# Find the project root folder (the folder above "tests").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works from any folder.
sys.path.insert(0, PROJECT_ROOT)

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch

# importlib loads each baseline's folder by name.
import importlib

# The config reader (every baseline folder has the same one).
from algorithms.dreamer_style.data import load_config

# The five baselines, one folder each under algorithms/.
BASELINE_NAMES = ["dreamer_style", "tdmpc2_style", "rim_style", "dreamerv3_official", "tdmpc2_official"]


# What it does:
#   The config of one baseline for the check: the shared section, the model's section, 4 motors.
# Inputs: algo: string.   Returns: dictionary.
def config_for(algo):
    config_file = load_config(os.path.join(PROJECT_ROOT, "configs", "hopper_stand", "baselines.yaml"))
    config = dict(config_file["shared"])
    config.update(config_file[algo])
    config["algo"] = algo
    config["action_size"] = 4
    return config


# What it does:
#   A random sequence batch of the shape make_sequence_batch gives.
# Inputs: batch_size, length: integers.   action_size: integer.   Returns: dictionary of tensors.
def random_batch(batch_size, length, action_size):
    torch.manual_seed(0)
    mu = torch.randn(batch_size, length, 32)
    return {"z": mu + 0.1 * torch.randn_like(mu), "mu": mu, "logvar": torch.zeros_like(mu),
            "action": torch.rand(batch_size, length, action_size) * 2.0 - 1.0,
            "reward": torch.randn(batch_size, length), "reward_mask": torch.ones(batch_size, length)}


# What it does:
#   Builds one baseline and checks losses, one step, the final memory, save/load and one fine-tune step.
# Inputs: algo: string.   Returns: nothing (it raises on failure).
def check_baseline(algo):
    config = config_for(algo)
    common = importlib.import_module("algorithms." + algo + ".memory.common")
    adapt_module = importlib.import_module("algorithms." + algo + ".memory.adapt")
    change_scale = np.ones(32, dtype=np.float32)
    model = common.build_baseline(algo, config, change_scale)
    batch = random_batch(3, 12, 4)
    # The training loss.
    model.train()
    losses = model.sequence_loss(batch)
    for key in ["loss", "state_loss", "reward_loss", "aux_loss"]:
        assert key in losses, algo + ": missing " + key
        assert torch.isfinite(losses[key]).all(), algo + ": " + key + " is not finite"
    assert losses["loss"].dim() == 0, algo + ": the loss must be a scalar"
    losses["loss"].backward()
    # One step and the final memory, in eval mode.
    model.eval()
    state = model.initial_state(3)
    assert state[0].shape[0] == 3 and state[1].shape[0] == 3, algo + ": the state must have one row per sequence"
    next_mean, next_state = model.step_mean(batch["mu"][:, 0], batch["action"][:, 0], state)
    assert next_mean.shape == (3, 32), algo + ": step_mean shape " + str(next_mean.shape)
    assert next_state[0].shape == state[0].shape and next_state[1].shape == state[1].shape, algo + ": state shape changed"
    final = model.sequence_final_state(batch["z"][:, :5], batch["action"][:, :5])
    assert final[0].shape == state[0].shape, algo + ": final state shape"
    next_z, reward, unused = model.step(batch["mu"][:, 0], batch["action"][:, 0], state)
    assert next_z.shape == (3, 32) and reward.shape == (3,), algo + ": step shapes"
    # Save and load: the same prediction.
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "memory.pt")
        common.save_memory_model(model, path)
        loaded = common.load_memory_model(path, torch.device("cpu"))
        again, unused_state = loaded.step_mean(batch["mu"][:, 0], batch["action"][:, 0], state)
        assert torch.allclose(next_mean, again, atol=1e-5), algo + ": a loaded model predicts differently"
    # One fine-tune step and the held-out errors.
    data = {"batch": batch, "state": model.initial_state(3), "count": 11}
    tuned = adapt_module.fine_tune(model, data, 0.0001, 1)
    errors = adapt_module.heldout_errors(tuned, batch, torch.ones(32), {"horizon": 3, "start_every": 4, "first_start": 2})
    for key in ["state_error", "rollout_error", "native_error", "reward_error"]:
        assert np.isfinite(errors[key]), algo + ": held-out " + key + " is not finite"


# What it does:
#   Runs the check for every baseline.
# Inputs: none.   Returns: nothing.
def test_every_baseline():
    for algo in BASELINE_NAMES:
        check_baseline(algo)


# Run the test when this file is run directly.
if __name__ == "__main__":
    test_every_baseline()
    print("PASS: every baseline builds, trains one step, predicts, saves and loads")
