# What this file is for:
#   A diagnostic (not a pipeline stage): which car-state variables can a linear readout recover from each
#   memory model's features [z, h] (and from h alone)? Speed, turning rate (angular velocity), sideways slip
#   velocity and mean wheel spin, on held-out normal-world episodes. Shows what the WTM's h is missing.
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly on faistos:  python scripts/diag_state_probe.py

# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "scripts").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works.
sys.path.insert(0, PROJECT_ROOT)

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch


# What it does:
#   Fits a linear map from features to a target on training rows and reports R^2 on held-out rows.
# Inputs:
#   train_x (rows, F), train_y (rows,), test_x (rows, F), test_y (rows,).
# Returns:
#   r_squared: float.
def linear_r_squared(train_x, train_y, test_x, test_y):
    # Add a bias column; solve the normal equations with a tiny ridge term, in float64.
    train_inputs = torch.cat([train_x, torch.ones_like(train_x[:, :1])], dim=1).double()
    test_inputs = torch.cat([test_x, torch.ones_like(test_x[:, :1])], dim=1).double()
    gram = train_inputs.T @ train_inputs + 1e-6 * torch.eye(train_inputs.shape[1], dtype=torch.float64, device=train_x.device)
    weights = torch.linalg.solve(gram, train_inputs.T @ train_y.double().unsqueeze(1))
    predicted = (test_inputs @ weights).squeeze(1)
    error = ((predicted - test_y.double()) ** 2).mean()
    variance = ((test_y.double() - test_y.double().mean()) ** 2).mean()
    return 1.0 - (error / variance).item()


# What it does:
#   Computes the target variables from the true car state of a batch of episodes.
# Inputs:
#   true_state: numpy array (episodes, L, 11) (see envs/carracing/base.py TRUE_STATE_NAMES).
# Returns:
#   targets: dictionary name -> numpy array (episodes, L-1) aligned with the memory after frame t (frame t+1).
def make_targets(true_state):
    state = true_state[:, 1:, :]
    angle = state[:, :, 2]
    vx = state[:, :, 3]
    vy = state[:, :, 4]
    # The car's forward direction in the world frame is (-sin(angle), cos(angle)) in CarRacing.
    forward = -vx * np.sin(angle) + vy * np.cos(angle)
    sideways = vx * np.cos(angle) + vy * np.sin(angle)
    return {"speed": state[:, :, 6], "turn_rate": state[:, :, 5], "forward_velocity": forward,
            "slip_velocity": sideways, "wheel_spin": state[:, :, 7:11].mean(axis=2)}


# What it does:
#   Collects [z, h] features and the targets for a model over a set of episodes.
# Inputs:
#   model: the memory model.   series: dictionary from load_series.   indices: numpy array of episodes.
#   make_sequence_batch: the batch function.   device: torch.device.
# Returns:
#   features (rows, 288), targets: dictionary name -> tensor (rows,).
def collect(model, series, indices, make_sequence_batch, device):
    feature_list = []
    target_lists = {}
    for start in range(0, len(indices), 25):
        chunk = indices[start: start + 25]
        batch = make_sequence_batch(series, chunk, device)
        with torch.no_grad():
            hidden = model.sequence_hidden(batch)
        features = torch.cat([batch["z"][:, 1:, :], hidden], dim=2)
        feature_list.append(features.reshape(-1, features.shape[2]))
        targets = make_targets(series["true_state"][chunk])
        for name in targets:
            if name not in target_lists:
                target_lists[name] = []
            target_lists[name].append(torch.from_numpy(targets[name].reshape(-1).astype(np.float32)).to(device))
    joined = {}
    for name in target_lists:
        joined[name] = torch.cat(target_lists[name])
    return torch.cat(feature_list), joined


# What it does:
#   The main function: probe every memory model and print one table.
# Inputs: none.   Returns: nothing (it prints).
def main():
    from algorithms.world_models.data import log_message, load_config, load_series, make_sequence_batch, pick_device
    from algorithms.world_models.memory.mdn_rnn import load_memory_model as load_wm
    from algorithms.world_theory_model.memory.wtm import load_memory_model as load_wtm
    experiment_config = load_config(os.path.join(PROJECT_ROOT, "configs", "experiment_pilot.yaml"))
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    device = pick_device(experiment_config["compute"])
    torch.manual_seed(0)
    # Normal-world episodes: fit on the first 60, test on the held-out 20 (the series' own split).
    series = load_series(os.path.join(experiment_dir, "shared", "0", "series_normal.npz"))
    train_idx = np.where(~series["is_heldout"])[0][:60]
    test_idx = np.where(series["is_heldout"])[0]
    runs = [["wm_cmaes", "wm"], ["wtm_cmaes", "wtm"], ["wtm_actmem", "wtm"], ["wtm_aux", "wtm"]]
    names = ["speed", "turn_rate", "forward_velocity", "slip_velocity", "wheel_spin"]
    log_message("R^2 of a linear readout on held-out normal-world episodes; first from [z, h], then from h alone")
    log_message("%-12s %s" % ("model", "  ".join("%16s" % n for n in names)))
    for run_name, algo in runs:
        path = os.path.join(experiment_dir, run_name, "0", "memory.pt")
        if not os.path.exists(path):
            continue
        if algo == "wm":
            model = load_wm(path, device)
        else:
            model = load_wtm(path, device)
        train_x, train_y = collect(model, series, train_idx, make_sequence_batch, device)
        test_x, test_y = collect(model, series, test_idx, make_sequence_batch, device)
        row_full = []
        row_h = []
        for n in names:
            row_full.append(linear_r_squared(train_x, train_y[n], test_x, test_y[n]))
            row_h.append(linear_r_squared(train_x[:, 32:], train_y[n], test_x[:, 32:], test_y[n]))
        log_message("%-12s %s" % (run_name + " [z,h]", "  ".join("%16.3f" % v for v in row_full)))
        log_message("%-12s %s" % (run_name + " h", "  ".join("%16.3f" % v for v in row_h)))
    log_message("DONE")


# Run the main function when this file is run directly.
if __name__ == "__main__":
    main()
