# What this file is for:
#   Shared helpers for data and bookkeeping: timestamped log lines, reading and saving YAML configs,
#   and saving and loading episode files. (Encoded series and sequence batches are added in the
#   encode / train-memory stage.)
# Which official file it ports:
#   The episode file follows WorldModelsExperiments/carracing/extract.py lines 60-62 (obs + action),
#   with extra entries (reward, true state, world, seed) that our experiments need.
# Which scripts use it:
#   Every script in scripts/ and several tests.
# NOTE: algorithms/world_theory_model/data.py is a separate copy of this file. Each algorithm folder is
#   self-contained on purpose, so a change here must be repeated there by hand.

# os builds file paths and creates folders.
import os
# shutil checks whether the nvidia-smi command exists.
import shutil
# subprocess runs the nvidia-smi command.
import subprocess
# time gives the current time for the log lines.
import time
# numpy handles arrays of numbers and the .npz file format.
import numpy as np
# yaml reads and writes the config files.
import yaml


# The reward used for steps after the car left the playfield (see make_sequence_batch).
# CarRacing's normal step reward is -0.1 plus a bonus for each new tile; off the field there are no tiles.
OFF_FIELD_REWARD = -0.1


# What it does:
#   Prints one progress line that starts with the current date and time.
# Inputs:
#   message: string, what is happening and the current numbers.
# Returns: nothing.
def log_message(message):
    # Format the current time as, for example, "2026-11-20 14:05:33".
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    # Print the time and the message. flush=True writes the line to the log file right away.
    print("[" + timestamp + "] " + message, flush=True)


# What it does:
#   Reads a YAML config file into a dictionary.
# Inputs:
#   path: string, the path of the .yaml file.
# Returns:
#   config: dictionary with the values of the file.
def load_config(path):
    # Open the file for reading.
    with open(path, "r") as config_file:
        # Parse the YAML text into a dictionary.
        config = yaml.safe_load(config_file)
    # Give the dictionary back.
    return config


# What it does:
#   Saves a dictionary as a YAML file, so every run keeps the config it used.
# Inputs:
#   config: dictionary to save.   path: string, where to write the .yaml file.
# Returns: nothing.
def save_config(config, path):
    # Find the folder of the file.
    folder = os.path.dirname(path)
    # Create the folder if it does not exist yet.
    os.makedirs(folder, exist_ok=True)
    # Open the file for writing.
    with open(path, "w") as config_file:
        # Write the dictionary as YAML text, keeping the order of the keys.
        yaml.safe_dump(config, config_file, sort_keys=False)


# What it does:
#   Saves one episode to a compressed .npz file.
# Inputs:
#   path: string, where to write the file.
#   episode: dictionary of lists, one entry per frame (T frames):
#     "obs": frames (64, 64, 3) uint8,      "action": actions (3,),
#     "reward": floats,                      "true_state": arrays (11,),
#     "terminated": bools (the real termination signal),
#   world_vector: float32 array of shape (5,), the world of this episode.
#   seed: integer, the seed of this episode.
# Returns: nothing.
def save_episode(path, episode, world_vector, seed):
    # Official: extract.py line 60 — frames as uint8. obs has shape (T, 64, 64, 3).
    obs = np.array(episode["obs"], dtype=np.uint8)
    # Official: extract.py line 61 — actions as float16. action has shape (T, 3).
    action = np.array(episode["action"], dtype=np.float16)
    # Rewards as float32. reward has shape (T,): reward[t] is received after action[t].
    reward = np.array(episode["reward"], dtype=np.float32)
    # True car states as float32. true_state has shape (T, 11): the state when obs[t] was seen.
    true_state = np.array(episode["true_state"], dtype=np.float32)
    # Real termination signals. terminated has shape (T,).
    terminated = np.array(episode["terminated"], dtype=np.bool_)
    # Write to a temporary file first, so a crash never leaves a half-written episode file.
    temporary_path = path + ".tmp.npz"
    # Official: extract.py line 62 — save everything compressed.
    np.savez_compressed(temporary_path, obs=obs, action=action, reward=reward, true_state=true_state,
                        terminated=terminated, world=world_vector, seed=np.int64(seed))
    # Rename the finished file to its final name.
    os.replace(temporary_path, path)


# What it does:
#   Loads one episode file.
# Inputs:
#   path: string, the path of the .npz file.
# Returns:
#   episode: dictionary of numpy arrays: "obs" (T, 64, 64, 3), "action" (T, 3), "reward" (T,),
#   "true_state" (T, 11), "terminated" (T,), "world" (5,), "seed" (one integer).
def load_episode(path):
    # Open the .npz file.
    with np.load(path) as episode_file:
        # Start an empty dictionary.
        episode = {}
        # Go through every array stored in the file.
        for key in episode_file.files:
            # Copy the array into the dictionary.
            episode[key] = episode_file[key]
    # Give the episode back.
    return episode


# What it does:
#   Lists the episode files of a folder in sorted order.
# Inputs:
#   folder: string, the folder that holds the episode .npz files.
# Returns:
#   paths: list of strings, the full paths, sorted by file name.
def list_episode_files(folder):
    # Official: vae_train.py lines 61-62 — list the files and sort them by name.
    file_names = sorted(os.listdir(folder))
    # Start an empty list for the full paths.
    paths = []
    # Go through every file name.
    for file_name in file_names:
        # Keep only finished episode files (skip temporary files and other files).
        if file_name.startswith("episode_") and file_name.endswith(".npz") and ".tmp" not in file_name:
            # Add the full path to the list.
            paths.append(os.path.join(folder, file_name))
    # Give the list back.
    return paths


# What it does:
#   Splits the sorted episode files into a training part and a held-out part.
#   The LAST episodes are held out, and every stage (VAE, memory models, probes) uses this same split.
# Inputs:
#   paths: list of strings, the sorted episode file paths.
#   heldout_fraction: float between 0 and 1, the share of episodes to hold out (config value).
# Returns:
#   train_paths: list of strings.   heldout_paths: list of strings.
def split_episode_files(paths, heldout_fraction):
    # Work out how many episodes are held out (a whole number).
    num_heldout = int(round(len(paths) * heldout_fraction))
    # The number of training episodes is the rest.
    num_train = len(paths) - num_heldout
    # The first episodes are for training.
    train_paths = paths[:num_train]
    # The last episodes are held out.
    heldout_paths = paths[num_train:]
    # Give both lists back.
    return train_paths, heldout_paths


# What it does:
#   Chooses where training runs: the GPU with the most free memory, or the CPU.
# Inputs:
#   compute_config: dictionary, the "compute" section of configs/<environment>/experiment.yaml
#     ("device": "cuda" or "cpu";  "train_threads": CPU threads used by a training process).
# Returns:
#   device: a torch.device, for example cuda:2 or cpu.
def pick_device(compute_config):
    # torch is imported here because only the training scripts need it.
    import torch
    # Limit the CPU threads of this process (resource limit: all jobs together stay within the core budget).
    torch.set_num_threads(compute_config["train_threads"])
    # The GPUs are shared with other users, so we look for the one with the most free memory. We ask nvidia-smi,
    # because asking through PyTorch would open every GPU, which fails when one of them is full. The choice is made
    # visible as the only GPU of this process. This must happen before PyTorch touches a GPU.
    # A machine without an NVIDIA GPU has no nvidia-smi: nothing to choose, the CPU is used below.
    # WTM_DEVICE (set by DEVICE=... in front of scripts/run.sh) chooses the device: "auto" uses a GPU when the machine
    # has one and the CPU otherwise, "cpu" always uses the CPU, "gpu" stops with an error when no GPU is usable.
    choice = os.environ.get("WTM_DEVICE", "auto")
    wants_gpu = compute_config["device"] == "cuda" and choice != "cpu"
    if wants_gpu and "CUDA_VISIBLE_DEVICES" not in os.environ and shutil.which("nvidia-smi") is not None:
        answer = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=False)
        best_uuid = None
        best_free = -1
        # One line per GPU: its name and its free memory.
        for line in answer.stdout.strip().splitlines():
            pieces = line.split(",")
            if len(pieces) == 2 and int(pieces[1]) > best_free:
                best_free = int(pieces[1])
                best_uuid = pieces[0].strip()
        if best_uuid is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = best_uuid
    # Check whether the config asks for a GPU and one is usable.
    if choice == "gpu" and not torch.cuda.is_available():
        raise SystemExit("DEVICE=gpu was asked for, but PyTorch finds no usable GPU on this machine.")
    if wants_gpu and torch.cuda.is_available():
        # The chosen GPU is the first (and only) visible one.
        device = torch.device("cuda:0")
    else:
        # Otherwise train on the CPU.
        device = torch.device("cpu")
    # Give the device back.
    return device


# What it does:
#   Loads the encoded series file written by scripts/03_encode.py.
# Inputs:
#   path: string, the path of series.npz.
# Returns:
#   series: dictionary of numpy arrays, with N episodes of L = 1000 frames each:
#     "mu" (N, L, 32) and "logvar" (N, L, 32): the latent distribution of every frame,
#     "action" (N, L, 3), "reward" (N, L), "terminated" (N, L), "true_state" (N, L, 11),
#     "world" (N, 5), "seed" (N,), "is_heldout" (N,) (True for the held-out episodes).
def load_series(path):
    # Open the .npz file.
    with np.load(path) as series_file:
        # Start an empty dictionary.
        series = {}
        # Go through every array stored in the file.
        for key in series_file.files:
            # Copy the array into the dictionary.
            series[key] = series_file[key]
    # Official: rnn_train.py lines 64-66 — the latents and actions are used as float32 in training.
    series["mu"] = series["mu"].astype(np.float32)
    series["logvar"] = series["logvar"].astype(np.float32)
    series["action"] = series["action"].astype(np.float32)
    # Give the series back.
    return series


# What it does:
#   Builds one training batch of whole episodes, sampling a fresh z for every frame.
# Inputs:
#   series: dictionary from load_series.
#   episode_indices: numpy array of whole numbers, which episodes go in the batch, shape (batch,).
#   device: the torch.device the tensors are moved to.
# Returns:
#   batch: dictionary of tensors on the device, with L frames per episode:
#     "z" (batch, L, 32) sampled latents,   "mu" (batch, L, 32) latent means,   "logvar" (batch, L, 32),
#     "action" (batch, L, 3),               "reward" (batch, L) reward received after each action,
#     "reward_mask" (batch, L): 1 where the reward is usable (everywhere; off-field rewards are replaced),
#     "episode_index" (batch,): the episode number of each row (the WTM keeps one setting per episode).
def make_sequence_batch(series, episode_indices, device):
    # torch is imported here because only the training scripts need it.
    import torch
    # Official: rnn_train.py lines 30-32 — pick the episodes. mu has shape (batch, L, 32).
    mu = torch.from_numpy(series["mu"][episode_indices]).to(device)
    # logvar has shape (batch, L, 32).
    logvar = torch.from_numpy(series["logvar"][episode_indices]).to(device)
    # action has shape (batch, L, 3).
    action = torch.from_numpy(series["action"][episode_indices]).to(device)
    # reward has shape (batch, L).
    reward = torch.from_numpy(series["reward"][episode_indices]).to(device)
    # terminated has shape (batch, L): True on every step after the car left the playfield.
    terminated = torch.from_numpy(series["terminated"][episode_indices]).to(device)
    # Official: rnn_train.py line 34 — z = mu + exp(logvar / 2) * noise, drawn again for every batch.
    z = mu + torch.exp(logvar / 2.0) * torch.randn_like(mu)
    # Outside the playfield CarRacing gives -100 on EVERY step (data episodes ignore termination).
    # Those are not driving rewards and would swamp the squared error. We replace them by OFF_FIELD_REWARD
    # (-0.1): the reward of a step that visits no new tile, which is what happens off the field.
    # (Skipping these steps instead would leave the reward model undefined off the field, and the dream
    # policy could then be rewarded for driving off the map.)
    off_field_reward = torch.full_like(reward, OFF_FIELD_REWARD)
    reward = torch.where(terminated, off_field_reward, reward)
    # Every reward is usable now, so the mask is 1 everywhere. Shape (batch, L).
    reward_mask = torch.ones_like(reward)
    # The episode number of each row, shape (batch,).
    episode_index = torch.from_numpy(np.asarray(episode_indices)).long().to(device)
    # Collect everything in a dictionary.
    batch = {"z": z, "mu": mu, "logvar": logvar, "action": action, "reward": reward, "reward_mask": reward_mask,
             "episode_index": episode_index}
    # Give the batch back.
    return batch
