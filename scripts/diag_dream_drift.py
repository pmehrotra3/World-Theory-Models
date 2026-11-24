# What this file is for:
#   A diagnostic (not a pipeline stage): how realistic are the latents and memories inside each model's dream?
#   From the same real start states and with the REAL actions, each model dreams 20 steps. We print, per step,
#   the mean |z| of the dream (the real latent means have |mu| about 0.25, sampled latents |z| about 0.78),
#   the distance of the dream latent to the real latent mean, and the size of the memory h.
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly on faistos:  python scripts/diag_dream_drift.py --seed 0

# argparse reads the command-line arguments.
import argparse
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
#   Dreams H steps with the real actions from many start frames and reports the statistics per step.
# Inputs:
#   name: string for the printout.   model: the memory model.   batch: dictionary from make_sequence_batch.
#   horizon: integer H.   log_message: the printing helper.
# Returns: nothing (it prints).
def measure(name, model, batch, horizon, log_message):
    # Lists of per-step statistics, one entry per start.
    abs_z = []
    dist = []
    h_norm = []
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Starts every 100 frames, after the zoom-in.
        for start in range(100, batch["z"].shape[1] - horizon, 100):
            # The memory after the real frames 0..start-1.
            state = model.sequence_final_state(batch["z"][:, :start], batch["action"][:, :start])
            # The dream starts from the sampled latent of the start frame.
            z = batch["z"][:, start]
            row_abs = []
            row_dist = []
            row_h = []
            for k in range(horizon):
                # One dream step with the real action (the model's own dream step: WM samples, WTM is deterministic).
                z, reward, state = model.step(z, batch["action"][:, start + k], state)
                row_abs.append(z.abs().mean().item())
                row_dist.append((z - batch["mu"][:, start + k + 1]).pow(2).sum(dim=1).sqrt().mean().item())
                row_h.append(state[0].abs().mean().item())
            abs_z.append(row_abs)
            dist.append(row_dist)
            h_norm.append(row_h)
    # Average over the starts.
    abs_z = np.array(abs_z).mean(axis=0)
    dist = np.array(dist).mean(axis=0)
    h_norm = np.array(h_norm).mean(axis=0)
    # Print the curves at a few steps.
    steps = [0, 1, 4, 9, 19]
    log_message(name + " dream |z| by step " + str(steps) + ": " + str(np.round(abs_z[steps], 3).tolist()))
    log_message(name + " distance to real mu: " + str(np.round(dist[steps], 3).tolist()))
    log_message(name + " mean |h|: " + str(np.round(h_norm[steps], 3).tolist()))


# What it does:
#   The main function: load both models and the normal-world held-out episodes, run the measurement.
# Inputs: none.   Returns: nothing.
def main():
    # Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Dream drift diagnostic.")
    parser.add_argument("--experiment-config", default="configs/experiment_pilot.yaml")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    # The World Models helpers are used for loading (both copies are identical).
    from algorithms.world_models.data import log_message, load_config, load_series, make_sequence_batch, pick_device
    from algorithms.world_models.memory.mdn_rnn import load_memory_model as load_wm
    from algorithms.world_theory_model.memory.wtm import load_memory_model as load_wtm
    experiment_config = load_config(os.path.join(PROJECT_ROOT, args.experiment_config))
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    device = pick_device(experiment_config["compute"])
    torch.manual_seed(0)
    # The normal-world held-out episodes.
    series = load_series(os.path.join(experiment_dir, "shared", str(args.seed), "series_normal.npz"))
    heldout = np.where(series["is_heldout"])[0]
    batch = make_sequence_batch(series, heldout, device)
    # Real statistics for comparison.
    log_message("real: mean |mu| " + str(round(float(batch["mu"].abs().mean()), 3)) + ", mean |z| (sampled) "
                + str(round(float(batch["z"].abs().mean()), 3)) + ", mean |mu_t+1 - mu_t| "
                + str(round(float((batch["mu"][:, 1:] - batch["mu"][:, :-1]).abs().mean()), 4)))
    # Both models.
    wm = load_wm(os.path.join(experiment_dir, "wm", str(args.seed), "memory.pt"), device)
    wtm = load_wtm(os.path.join(experiment_dir, "wtm", str(args.seed), "memory.pt"), device)
    measure("WM ", wm, batch, 20, log_message)
    measure("WTM", wtm, batch, 20, log_message)
    log_message("DONE")


# Run the main function when this file is run directly.
if __name__ == "__main__":
    main()
