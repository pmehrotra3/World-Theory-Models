# What this file is for:
#   Stage 3 of the pipeline: encode every collected frame with the trained VAE and store mu and logvar
#   per frame, together with the actions, rewards, true states, world parameters and episode ids.
#   All episodes go into one file, series.npz, which the memory models are trained on.
# Which official file it ports:
#   Port of WorldModelsExperiments/carracing/series.py.
# Which scripts use it:
#   Run it directly:  python scripts/03_encode.py --env cheetah_run
#   Its output (series.npz) is read by scripts/04_train_memory.py and later stages.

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

# Helpers: timestamped printing, configs, episode files, the train/held-out split and the device choice.
from algorithms.world_models.data import log_message, load_config, save_config, load_episode
from algorithms.world_models.data import list_episode_files, split_episode_files, pick_device
# The VAE.
from algorithms.world_models.vision.vae import ConvVAE


# What it does:
#   Loads the trained VAE from its checkpoint.
# Inputs:
#   path: string, the checkpoint file written by scripts/02_train_vae.py.   device: the torch.device.
# Returns:
#   vae: the ConvVAE with the trained weights, on the device.
def load_vae(path, device):
    # Read the checkpoint (weights and config) onto the device.
    checkpoint = torch.load(path, map_location=device)
    # Build a VAE with the same latent size as the saved one.
    vae = ConvVAE(z_size=checkpoint["vae_config"]["z_size"])
    # Official: series.py line 72 — load the trained weights.
    vae.load_state_dict(checkpoint["state_dict"])
    # Move the VAE to the device.
    vae = vae.to(device)
    # Give the VAE back.
    return vae


# What it does:
#   Encodes all frames of one episode.
# Inputs:
#   vae: the trained VAE.   frames: uint8 numpy array of shape (T, 64, 64, 3).   device: the torch.device.
# Returns:
#   mu: float16 numpy array (T, 32).   logvar: float16 numpy array (T, 32).
def encode_episode(vae, frames, device):
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Official: series.py line 36 — scale the frames to [0, 1]. Shape (T, 64, 64, 3) on the device.
        frames_float = torch.from_numpy(frames).to(device).float() / 255.0
        # Move the channels first, as PyTorch convolutions expect: shape (T, 3, 64, 64).
        images = frames_float.permute(0, 3, 1, 2)
        # Official: series.py line 38 — the whole episode is one batch. mu, logvar have shape (T, 32).
        mu, logvar = vae.encode(images)
    # Official: series.py lines 79-80 — store as float16 to save space.
    mu_array = mu.cpu().numpy().astype(np.float16)
    logvar_array = logvar.cpu().numpy().astype(np.float16)
    # Give both arrays back.
    return mu_array, logvar_array


# What it does:
#   Encodes every episode and collects all arrays of the series.
# Inputs:
#   vae: the trained VAE.   paths: sorted list of episode files.   num_heldout: how many of the LAST
#   episodes are held out.   device: the torch.device.
# Returns:
#   series: dictionary of numpy arrays with N episodes: "mu", "logvar" (N, T, 32), "action" (N, T, 3),
#   "reward" (N, T), "terminated" (N, T), "true_state" (N, T, 11), "world" (N, 5), "seed" (N,), "is_heldout" (N,).
def encode_all(vae, paths, num_heldout, device):
    # One list per array of the series.
    lists = {"mu": [], "logvar": [], "action": [], "reward": [], "terminated": [], "true_state": [],
             "world": [], "seed": [], "is_heldout": []}
    # Official: series.py line 76 — go through the episodes.
    for file_index in range(len(paths)):
        # Load the episode file.
        episode = load_episode(paths[file_index])
        # Official: series.py line 78 — encode its frames.
        mu, logvar = encode_episode(vae, episode["obs"], device)
        # Keep the latents and everything else we need later.
        lists["mu"].append(mu)
        lists["logvar"].append(logvar)
        lists["action"].append(episode["action"])
        lists["reward"].append(episode["reward"])
        lists["terminated"].append(episode["terminated"])
        lists["true_state"].append(episode["true_state"])
        lists["world"].append(episode["world"])
        lists["seed"].append(episode["seed"])
        # The last num_heldout episodes are the held-out ones (same split as the VAE training).
        lists["is_heldout"].append(file_index >= len(paths) - num_heldout)
        # Official: series.py lines 81-82 — report progress every 100 episodes.
        if (file_index + 1) % 100 == 0:
            log_message("encoded " + str(file_index + 1) + "/" + str(len(paths)) + " episodes")
    # Official: series.py lines 84-86 — stack the lists into arrays with one row per episode.
    series = {}
    for key in lists:
        series[key] = np.array(lists[key])
    # Give the series back.
    return series


# What it does:
#   The main function: load the VAE, encode all episodes, save series.npz.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    # Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Encode frames to mu and logvar (official series.py).")
    # The environment: its configs are in configs/<environment>/ and its results in runs/<environment>/.
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"], default="carracing")
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--seed", type=int, default=0)
    # With this flag the script encodes the NORMAL-world episodes (episodes_normal -> series_normal.npz).
    parser.add_argument("--normal-world", action="store_true")
    # With this option the script encodes the Phase 2 held-out set of a changed world
    # (episodes_heldout_<change> -> series_heldout_<change>.npz).
    parser.add_argument("--heldout-change", default=None)
    # Any other episode folder (relative to the project root) and output file name, e.g. a data round's episodes.
    parser.add_argument("--episodes-dir", default=None)
    parser.add_argument("--output-name", default=None)
    # With --episodes-dir: the share of the LAST episodes marked held out (default 0: all of them are training data).
    parser.add_argument("--heldout-fraction", type=float, default=0.0)
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = "configs/" + args.env + "/experiment.yaml"
    # Read the experiment config.
    experiment_config = load_config(os.path.join(PROJECT_ROOT, args.experiment_config))
    # The shared folder of this seed: runs/<experiment>/shared/<seed>.
    shared_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"], "shared", str(args.seed))
    # Save the config used by this run.
    save_config({"seed": args.seed, "experiment": experiment_config}, os.path.join(shared_dir, "encode_config_used.yaml"))
    # Choose the device and load the trained VAE.
    device = pick_device(experiment_config["compute"])
    vae = load_vae(os.path.join(shared_dir, "vae.pt"), device)
    log_message("encoding on device " + str(device))
    # Official: series.py lines 56-58 — list the episode files, sorted by name.
    # Check which set of episodes to encode.
    if args.episodes_dir is not None:
        # A given folder (for example a data round); every episode is training data (none held out).
        episodes_dir = os.path.join(PROJECT_ROOT, args.episodes_dir)
        heldout_fraction = args.heldout_fraction
        output_name = args.output_name
        shared_dir_for_output = os.path.dirname(episodes_dir)
    elif args.normal_world:
        # The normal-world episodes, their own held-out fraction and their own output file.
        episodes_dir = os.path.join(shared_dir, "episodes_normal")
        heldout_fraction = experiment_config["normal_world"]["heldout_fraction"]
        output_name = "series_normal.npz"
    elif args.heldout_change is not None:
        # The Phase 2 held-out episodes of a changed world. All of them are for testing, none for fitting.
        episodes_dir = os.path.join(shared_dir, "episodes_heldout_" + args.heldout_change)
        heldout_fraction = 1.0
        output_name = "series_heldout_" + args.heldout_change + ".npz"
    else:
        # The training-world episodes (the same held-out split as in scripts/02_train_vae.py).
        episodes_dir = os.path.join(shared_dir, "episodes")
        heldout_fraction = experiment_config["collect"]["heldout_fraction"]
        output_name = "series.npz"
    paths = list_episode_files(episodes_dir)
    # Work out which episodes are held out (the last ones).
    train_paths, heldout_paths = split_episode_files(paths, heldout_fraction)
    # Encode everything.
    series = encode_all(vae, paths, len(heldout_paths), device)
    # Official: series.py line 88 — save all arrays in one compressed file.
    output_path = os.path.join(shared_dir, output_name)
    if args.episodes_dir is not None:
        output_path = os.path.join(shared_dir_for_output, output_name)
    np.savez_compressed(output_path, mu=series["mu"], logvar=series["logvar"], action=series["action"],
                        reward=series["reward"], terminated=series["terminated"], true_state=series["true_state"],
                        world=series["world"], seed=series["seed"], is_heldout=series["is_heldout"])
    # Report the shapes and some statistics so the log shows the encoding is sane.
    log_message("saved " + output_path + ": mu shape " + str(series["mu"].shape) + ", held-out episodes "
                + str(int(series["is_heldout"].sum())) + ", mu mean " + str(round(float(series["mu"].astype(np.float32).mean()), 4))
                + ", mu std " + str(round(float(series["mu"].astype(np.float32).std()), 4)) + ", mean sigma "
                + str(round(float(np.exp(series["logvar"].astype(np.float32) / 2.0).mean()), 4)))


# Run the main function when this file is run directly.
if __name__ == "__main__":
    # Catch any error so the log always ends with DONE or FAILED.
    try:
        main()
        # The last line of the log: the script finished.
        log_message("DONE")
    except Exception as error:
        # Say why the script failed, then pass the error on.
        log_message("FAILED: " + repr(error))
        raise
