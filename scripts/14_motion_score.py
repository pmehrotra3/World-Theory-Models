# What this file does:
#   Scores adapted memories on the SAME held-out episodes as scripts/08_fair_test.py, but in three more ways that
#   separate "did the model understand the motion" from "how close is the latent code":
#     latent   the usual error in latent space (the number of the fair test; repeated here so the rows line up),
#     pose     the error of the body's pose: a fixed read-out network (fit once on normal-world frames, then frozen; the
#              same for every model) turns a latent code into the physical state MuJoCo recorded (joint positions), and
#              the predicted pose is compared with the real pose: as a root-mean-square error in the state's own units
#              (radians, metres) and as a squared error in units of each number's spread in the training data,
#     pixel    the error of the decoded picture against the real frame, and against the VAE's own reconstruction of the
#              real frame (the second removes the shared VAE's limits, which are the same for every model).
#   It also writes the read-out's accuracy (R^2 per state number on held-out normal frames) and the reconstruction
#   floor (the read-out applied to the real frame's own code), so a reader can see what the shared VAE can express.
#   Output: runs/<task>/<output folder>/<change>.csv and <change>_readout.json.
# Inputs: the command line (see main). Needs the shared folder of the task (VAE, series.npz, series_heldout_<change>.npz)
#   and the adapted round folders of the runs (runs/<task>/<run>/0/phase2/<change>/round_<n>/memory.pt).

# argparse reads the command line; json writes the read-out report; multiprocessing collects episodes in parallel.
import argparse
import json
import multiprocessing
# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# The project root folder: the folder above scripts/.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import envs" and "import algorithms" work.
sys.path.insert(0, PROJECT_ROOT)

# numpy for arrays, torch for the models.
import numpy as np
import torch
# gymnasium builds the environments.
import gymnasium
# Importing envs registers every environment ID.
import envs
# The shared helpers of the project (the same ones the fair test uses).
from algorithms.world_models.data import log_message, load_config, load_series, make_sequence_batch, pick_device
from algorithms.world_models.vision.vae import load_vae, frames_to_tensor
from algorithms.world_models.memory.mdn_rnn import load_memory_model as load_world_models
from algorithms.world_theory_model.memory.wtm import load_memory_model as load_world_theory_model
from algorithms.world_models.random_policy import RandomPolicyExplorer
# importlib loads the baselines' loaders by name.
import importlib

# The first seed of the matched test episodes: the same as in scripts/08_fair_test.py, so the episodes are the same.
MATCHED_SEED_START = 950000
# The baseline folders that have their own loader.
BASELINE_NAMES = ["dreamer_style", "tdmpc2_style", "rim_style", "dreamerv3_official", "tdmpc2_official"]
# A state number is used in the pose score only when the read-out explains at least this share of its variance.
READOUT_R2_MINIMUM = 0.5
# How many passes over the normal-world frames the read-out network is trained for.
READOUT_EPOCHS = 8


# What it does:
#   The loader of a baseline's checkpoint, from its own folder.
# Inputs:
#   name: string, one of BASELINE_NAMES.
# Returns:
#   the load_memory_model function of that baseline.
def baseline_loader(name):
    return importlib.import_module("algorithms." + name + ".memory.common").load_memory_model


# What it does:
#   The job of one worker: one episode of the changed world, recording the frames AND the true physical state.
#   With "actions" given, those actions are replayed (the episode is then identical to a recorded one, because the
#   simulators are deterministic for a seed); otherwise the actions are drawn as in scripts/08_fair_test.py.
# Inputs:
#   job: dictionary with "env_id", "seed", "max_frames", "environment_config", "policy", "wm_config" and optionally
#   "actions" (T, m).
# Returns:
#   dictionary with "obs" (T, 64, 64, 3), "action" (T, m), "true_state" (T, s), "terminated" (T,).
def collect_episode(job):
    torch.set_num_threads(1)
    env = gymnasium.make(job["env_id"], full_episode=True)
    observation, info = env.reset(seed=job["seed"])
    random_generator = np.random.default_rng(job["seed"])
    lists = {"obs": [], "action": [], "true_state": [], "terminated": []}
    explorer = None
    if job.get("policy", "uniform") == "official":
        explorer = RandomPolicyExplorer(job["wm_config"], job["seed"])
    given_actions = job.get("actions", None)
    for frame_index in range(job["max_frames"]):
        lists["obs"].append(observation)
        lists["true_state"].append(np.array(info["true_state"], dtype=np.float32))
        if given_actions is not None:
            if frame_index >= len(given_actions):
                break
            action = np.array(given_actions[frame_index], dtype=np.float32)
        elif explorer is not None:
            action = explorer.action(observation)
        elif job["environment_config"]["action_mapping"] == "carracing" and job.get("policy", "uniform") == "driving":
            action = np.array([random_generator.uniform(-1.0, 1.0), random_generator.uniform(0.3, 1.0), 0.0],
                              dtype=np.float32)
        elif job["environment_config"]["action_mapping"] == "carracing":
            action = np.array([random_generator.uniform(-1.0, 1.0), random_generator.uniform(0.0, 1.0),
                               random_generator.uniform(0.0, 1.0)], dtype=np.float32)
        else:
            action = random_generator.uniform(-1.0, 1.0, job["environment_config"]["action_size"]).astype(np.float32)
        lists["action"].append(action)
        observation, reward, terminated, truncated, info = env.step(action)
        lists["terminated"].append(info["real_terminated"])
        if terminated or truncated:
            break
    env.close()
    episode = {}
    for key in lists:
        episode[key] = np.array(lists[key])
    return episode


# What it does:
#   Collects the episodes of one test set in parallel and encodes their frames, keeping frames and true states.
# Inputs:
#   jobs: list of job dictionaries for collect_episode.   workers: integer.   vae: the VAE.   device: torch.device.
# Returns:
#   series: dictionary with "mu", "logvar" (N, T, 32), "action" (N, T, m), "true_state" (N, T, s), "terminated" (N, T),
#   "frames" (N, T, 64, 64, 3) uint8. Episodes are cut to the shortest length so they stack.
def collect_series(jobs, workers, vae, device):
    context = multiprocessing.get_context("spawn")
    with context.Pool(processes=workers) as pool:
        episodes = pool.map(collect_episode, jobs, chunksize=1)
    shortest = None
    for episode in episodes:
        if shortest is None or len(episode["obs"]) < shortest:
            shortest = len(episode["obs"])
    lists = {"mu": [], "logvar": [], "action": [], "true_state": [], "terminated": [], "frames": []}
    for episode in episodes:
        frames = episode["obs"][:shortest]
        with torch.no_grad():
            mu, logvar = vae.encode(frames_to_tensor(frames).to(device))
        lists["mu"].append(mu.cpu().numpy())
        lists["logvar"].append(logvar.cpu().numpy())
        lists["action"].append(episode["action"][:shortest])
        lists["true_state"].append(episode["true_state"][:shortest])
        lists["terminated"].append(episode["terminated"][:shortest])
        lists["frames"].append(frames)
    series = {}
    for key in lists:
        series[key] = np.array(lists[key])
    series["mu"] = series["mu"].astype(np.float32)
    series["logvar"] = series["logvar"].astype(np.float32)
    series["action"] = series["action"].astype(np.float32)
    series["reward"] = np.zeros(series["terminated"].shape, dtype=np.float32)
    return series


# What it does:
#   The read-out network: a small fixed network from a latent code (32 numbers) to the physical state. It is fit once
#   on normal-world frames and then frozen; every model's predicted codes go through the same network.
#   (A linear read-out explained only about half of the joint angles, so the read-out is a two-layer network.)
class Readout(torch.nn.Module):
    # What it does:
    #   Builds the network and the standardisation of its inputs and outputs.
    # Inputs:
    #   code_mean, code_std: (32,).   state_mean, state_std: (s,).   hidden: integer.
    def __init__(self, code_mean, code_std, state_mean, state_std, hidden):
        super().__init__()
        self.register_buffer("code_mean", torch.from_numpy(code_mean.astype(np.float32)))
        self.register_buffer("code_std", torch.from_numpy(code_std.astype(np.float32)))
        self.register_buffer("state_mean", torch.from_numpy(state_mean.astype(np.float32)))
        self.register_buffer("state_std", torch.from_numpy(state_std.astype(np.float32)))
        self.layers = torch.nn.Sequential(torch.nn.Linear(len(code_mean), hidden), torch.nn.ReLU(),
                                          torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                          torch.nn.Linear(hidden, len(state_mean)))

    # What it does:
    #   Turns codes into states.
    # Inputs:
    #   codes: tensor (..., 32).
    # Returns:
    #   tensor (..., s).
    def forward(self, codes):
        standardized = (codes - self.code_mean) / self.code_std
        return self.layers(standardized) * self.state_std + self.state_mean


# What it does:
#   Turns recorded states into the read-out's targets: every state number as it is, except a wrapping angle, which
#   becomes its sine and cosine (two columns).
# Inputs:
#   states: numpy array (N, s).   wraps: list of s booleans.
# Returns:
#   targets: numpy array (N, s + number of wrapping angles).
#   columns: list of s entries; a state number's entry is [column] or [sine column, cosine column].
def state_targets(states, wraps):
    pieces = []
    columns = []
    for index in range(states.shape[1]):
        if wraps[index]:
            columns.append([len(pieces), len(pieces) + 1])
            pieces.append(np.sin(states[:, index]))
            pieces.append(np.cos(states[:, index]))
        else:
            columns.append([len(pieces)])
            pieces.append(states[:, index])
    return np.stack(pieces, axis=1).astype(np.float32), columns


# What it does:
#   Turns the read-out's output back into state numbers: a wrapping angle comes back from its sine and cosine.
# Inputs:
#   outputs: tensor (..., number of target columns).   columns: from state_targets.
# Returns:
#   tensor (..., s).
def targets_to_states(outputs, columns):
    pieces = []
    for entry in columns:
        if len(entry) == 2:
            pieces.append(torch.atan2(outputs[..., entry[0]], outputs[..., entry[1]]))
        else:
            pieces.append(outputs[..., entry[0]])
    return torch.stack(pieces, dim=-1)


# What it does:
#   The difference between two poses, with wrapping angles taken the short way round the circle.
# Inputs:
#   predicted, true: tensors (..., d).   wraps_used: list of d booleans.
# Returns:
#   tensor (..., d).
def pose_difference(predicted, true, wraps_used):
    difference = predicted - true
    pieces = []
    for index in range(len(wraps_used)):
        piece = difference[..., index]
        if wraps_used[index]:
            piece = torch.atan2(torch.sin(piece), torch.cos(piece))
        pieces.append(piece)
    return torch.stack(pieces, dim=-1)


# What it does:
#   Fits the fixed read-out from latent code to physical state on normal-world frames (the training episodes of the
#   series), and measures how much of each state number it explains on the held-out normal episodes.
# Inputs:
#   train_series: the training series (series.npz) with "mu", "true_state" and "is_heldout".
#   max_frames: integer, how many frames to fit on (a random subset keeps it fast).
#   device: torch.device.   wraps: list of s booleans (which state numbers are wrapping angles).
# Returns:
#   readout: the frozen Readout network (its outputs are the target columns of state_targets).
#   r2: numpy array (s,), the share of variance explained per state number on the held-out normal episodes (for a
#   wrapping angle: the mean over its sine and cosine columns).
#   columns: from state_targets.
def fit_readout(train_series, max_frames, device, wraps):
    fit_mask = ~train_series["is_heldout"]
    codes = train_series["mu"][fit_mask].reshape(-1, train_series["mu"].shape[2])
    raw_states = train_series["true_state"][fit_mask].reshape(-1, train_series["true_state"].shape[2])
    states, columns = state_targets(raw_states, wraps)
    random_generator = np.random.default_rng(0)
    if len(codes) > max_frames:
        chosen = random_generator.choice(len(codes), size=max_frames, replace=False)
        codes = codes[chosen]
        states = states[chosen]
    readout = Readout(codes.mean(axis=0), codes.std(axis=0) + 1e-6, states.mean(axis=0), states.std(axis=0) + 1e-6, 256).to(device)
    optimizer = torch.optim.Adam(readout.parameters(), lr=1e-3)
    codes_tensor = torch.from_numpy(codes.astype(np.float32)).to(device)
    states_tensor = torch.from_numpy(states.astype(np.float32)).to(device)
    torch.manual_seed(0)
    batch_size = 1024
    for epoch in range(READOUT_EPOCHS):
        order = torch.randperm(len(codes_tensor), device=device)
        for start in range(0, len(order), batch_size):
            index = order[start: start + batch_size]
            predicted = readout(codes_tensor[index])
            loss = (((predicted - states_tensor[index]) / readout.state_std) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    readout.eval()
    for parameter in readout.parameters():
        parameter.requires_grad_(False)
    # The accuracy on the held-out normal episodes.
    test_codes = torch.from_numpy(train_series["mu"][~fit_mask].reshape(-1, train_series["mu"].shape[2])).to(device)
    test_states, unused = state_targets(train_series["true_state"][~fit_mask].reshape(-1, train_series["true_state"].shape[2]), wraps)
    with torch.no_grad():
        predicted = readout(test_codes).cpu().numpy()
    residual = ((predicted - test_states) ** 2).mean(axis=0)
    variance = test_states.var(axis=0) + 1e-12
    column_r2 = 1.0 - residual / variance
    r2 = []
    for entry in columns:
        total = 0.0
        for column in entry:
            total = total + column_r2[column]
        r2.append(total / len(entry))
    return readout, np.array(r2), columns


# What it does:
#   Applies the read-out to latent codes and gives state numbers back (wrapping angles from their sine and cosine).
# Inputs:
#   readout: the Readout network.   codes: tensor (..., 32).   columns: from state_targets.
# Returns:
#   states: tensor (..., s).
def apply_readout(readout, codes, columns):
    with torch.no_grad():
        return targets_to_states(readout(codes), columns)


# What it does:
#   Which state numbers the pose score uses: the candidate numbers (joint positions for MuJoCo, everything for the car)
#   that the read-out explains well enough. The body's absolute position along the track ("rootx") is left out: the
#   camera follows the body, so no frame shows it, and it is not a pose.
# Inputs:
#   r2: (s,).   position_count: integer, how many leading state numbers are positions (0 = use every number).
#   names: list of strings, a name per state number ("" when unknown).
# Returns:
#   indices: list of integers.
def choose_pose_dims(r2, position_count, names):
    candidates = list(range(len(r2)))
    if position_count > 0:
        candidates = list(range(position_count))
    chosen = []
    for index in candidates:
        if names[index] == "rootx":
            continue
        if r2[index] >= READOUT_R2_MINIMUM:
            chosen.append(index)
    return chosen


# What it does:
#   The number of position coordinates of a MuJoCo task (the state is positions followed by velocities), the name of
#   every state number, and which state numbers are angles that wrap around (hinge joints without limits, such as the
#   reacher's shoulder: their angle is only defined up to a full turn, so the read-out learns its sine and cosine);
#   0, generic names and no wrapping for the car.
# Inputs:
#   env_id: string.   state_size: integer.
# Returns:
#   count: integer.   names: list of strings (positions by joint name, velocities with "_velocity").
#   wraps: list of booleans, one per state number.
def position_count_of(env_id, state_size):
    env = gymnasium.make(env_id)
    count = 0
    names = []
    wraps = []
    inner = getattr(env.unwrapped, "inner_env", None)
    if inner is not None and hasattr(inner, "physics"):
        model = inner.physics.model
        count = int(model.nq)
        if int(model.njnt) == count:
            for index in range(count):
                names.append(model.id2name(index, "joint"))
                # MuJoCo joint type 3 is a hinge; an unlimited hinge wraps around.
                wraps.append(int(model.jnt_type[index]) == 3 and int(model.jnt_limited[index]) == 0)
            for index in range(count):
                names.append(model.id2name(index, "joint") + "_velocity")
                wraps.append(False)
    env.close()
    while len(names) < state_size:
        names.append("state_" + str(len(names)))
        wraps.append(False)
    return count, names[:state_size], wraps[:state_size]


# What it does:
#   Decodes latent codes to pictures in [0, 1].
# Inputs:
#   vae: the VAE.   codes: tensor (N, 32).
# Returns:
#   tensor (N, 3, 64, 64).
def decode_codes(vae, codes):
    with torch.no_grad():
        return vae.decode(codes).clamp(0.0, 1.0)


# What it does:
#   Scores one model on one test set: open-loop rollouts from every start, exactly as the fair test does, measured in
#   latent space, in pose space (through the read-out) and in pixels (for the first pixel_horizon steps).
# Inputs:
#   model: a memory model, or None for "nothing changes".   batch: the sequence batch (tensors).
#   series: the collected series with "true_state" and "frames".   setting: dictionary with "change_scale" (32,),
#   "readout", "pose_dims", "pose_scale" (number of pose dims,), "horizon", "start_every", "first_start",
#   "pixel_horizon", "vae", "device", "recon" (N, T, 3, 64, 64) the VAE's reconstruction of the real frames.
# Returns:
#   result: dictionary of numpy arrays over steps: "latent" (horizon,), "pose" (horizon,), "pose_rmse" (horizon,),
#   "pixel" (pixel_horizon,), "pixel_vs_recon" (pixel_horizon,).
def score_model(model, batch, series, setting):
    device = setting["device"]
    has_pose = len(setting["pose_dims"]) > 0
    true_state = torch.from_numpy(series["true_state"][:, :, setting["pose_dims"]]).to(device)
    # The frames stay as bytes (N, T, 64, 64, 3); one step's frames are turned into floats when needed.
    frames = torch.from_numpy(series["frames"]).to(device)
    pose_scale = torch.from_numpy(setting["pose_scale"]).to(device)
    sums = {"latent": [], "pose": [], "pose_rmse": [], "pixel": [], "pixel_vs_recon": []}
    with torch.no_grad():
        for start in range(setting["first_start"], batch["mu"].shape[1] - setting["horizon"], setting["start_every"]):
            z = batch["mu"][:, start]
            state = None
            if model is not None:
                state = model.sequence_final_state(batch["z"][:, :start], batch["action"][:, :start])
            per_step = {"latent": [], "pose": [], "pose_rmse": [], "pixel": [], "pixel_vs_recon": []}
            for k in range(setting["horizon"]):
                if model is not None:
                    z, state = model.step_mean(z, batch["action"][:, start + k], state)
                normalized = (z - batch["mu"][:, start + k + 1]) / setting["change_scale"]
                per_step["latent"].append((normalized ** 2).mean())
                if has_pose:
                    pose = apply_readout(setting["readout"], z, setting["columns"])[:, setting["pose_dims"]]
                    difference = pose_difference(pose, true_state[:, start + k + 1], setting["pose_wraps"])
                    per_step["pose"].append(((difference / pose_scale) ** 2).mean())
                    per_step["pose_rmse"].append((difference ** 2).mean().sqrt())
                else:
                    per_step["pose"].append(torch.tensor(float("nan")))
                    per_step["pose_rmse"].append(torch.tensor(float("nan")))
                if k < setting["pixel_horizon"]:
                    pictures = decode_codes(setting["vae"], z)
                    real = frames[:, start + k + 1].permute(0, 3, 1, 2).float() / 255.0
                    recon = setting["recon"][:, start + k + 1].float()
                    per_step["pixel"].append(((pictures - real) ** 2).mean())
                    per_step["pixel_vs_recon"].append(((pictures - recon) ** 2).mean())
            for key in per_step:
                sums[key].append(torch.stack(per_step[key]))
    result = {}
    for key in sums:
        result[key] = torch.stack(sums[key]).mean(dim=0).cpu().numpy()
    return result


# What it does:
#   The VAE's reconstruction of every real frame (encode, then decode), kept as a tensor.
# Inputs:
#   vae: the VAE.   series: with "mu" (N, T, 32).   device: torch.device.
# Returns:
#   tensor (N, T, 3, 64, 64) in [0, 1], stored as half precision to save memory.
def reconstruct_all(vae, series, device):
    pieces = []
    for episode_index in range(series["mu"].shape[0]):
        codes = torch.from_numpy(series["mu"][episode_index]).to(device)
        pieces.append(decode_codes(vae, codes).half())
    return torch.stack(pieces)


# What it does:
#   The mean squared pixel difference between the VAE's reconstructions and the real frames, one episode at a time.
# Inputs:
#   recon: tensor (N, T, 3, 64, 64) half.   frames: numpy array (N, T, 64, 64, 3) uint8.   device: torch.device.
# Returns:
#   float.
def pixel_floor(recon, frames, device):
    total = 0.0
    for episode_index in range(frames.shape[0]):
        real = torch.from_numpy(frames[episode_index]).to(device).permute(0, 3, 1, 2).float() / 255.0
        total = total + float(((recon[episode_index].float() - real) ** 2).mean())
    return total / frames.shape[0]


# What it does:
#   The main function: collect both test sets with their true states, fit the read-out, score every saved round of
#   every run, write the CSV and the read-out report.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    parser = argparse.ArgumentParser(description="Pose, pixel and latent scores of adapted memories on held-out episodes.")
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin",
                                          "reacher_easy"], default="cheetah_run")
    parser.add_argument("--change", required=True)
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=30)
    # Pixels are decoded for this many steps only (decoding is the slow part).
    parser.add_argument("--pixel-horizon", type=int, default=10)
    # More run folders to test, as "folder:algorithm" pairs separated by commas.
    parser.add_argument("--extra-runs", default="")
    # Only these rounds (comma separated), or every saved round when empty.
    parser.add_argument("--rounds", default="")
    parser.add_argument("--matched-policy", choices=["uniform", "driving", "official"], default="uniform")
    parser.add_argument("--output-folder", default="motion")
    # How many normal-world frames the read-out is fit on.
    parser.add_argument("--readout-frames", type=int, default=200000)
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = os.path.join("configs", args.env, "experiment.yaml")
    experiment_config = load_config(os.path.join(PROJECT_ROOT, args.experiment_config))
    wm_config = load_config(os.path.join(PROJECT_ROOT, "configs", args.env, "world_models.yaml"))
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    shared_dir = os.path.join(experiment_dir, "shared", str(args.seed))
    rollout = experiment_config["phase2"]["heldout_rollout"]
    device = pick_device(experiment_config["compute"])
    environment_config = experiment_config["environment"]
    env_id = environment_config["id_prefix"] + "-" + args.change + "-v0"
    max_frames = wm_config["collect"]["max_frames"]
    vae = load_vae(os.path.join(shared_dir, "vae.pt"), device)
    vae.eval()
    # The matched test set: the same seeds and policy as the fair test, now with frames and true states.
    jobs = []
    for index in range(args.episodes):
        jobs.append({"env_id": env_id, "seed": MATCHED_SEED_START + index, "max_frames": max_frames,
                     "environment_config": environment_config, "policy": args.matched_policy, "wm_config": wm_config})
    all_series = {"matched": collect_series(jobs, args.workers, vae, device)}
    log_message("matched set collected: " + str(all_series["matched"]["mu"].shape))
    # A check against the saved matched series of the fair test, when it exists (the codes should be the same).
    suffix = ""
    if args.matched_policy != "uniform":
        suffix = "_" + args.matched_policy
    saved_path = os.path.join(shared_dir, "series_matched" + suffix + "_" + args.change + ".npz")
    checks = {}
    if os.path.exists(saved_path):
        saved = load_series(saved_path)
        count = min(saved["mu"].shape[0], all_series["matched"]["mu"].shape[0])
        length = min(saved["mu"].shape[1], all_series["matched"]["mu"].shape[1])
        checks["matched_max_abs_code_difference"] = float(np.abs(saved["mu"][:count, :length] - all_series["matched"]["mu"][:count, :length]).max())
        log_message("matched codes against the saved series: max difference " + str(checks["matched_max_abs_code_difference"]))
    # The official test set: the recorded held-out episodes replayed by seed and actions, so frames come back too.
    heldout = load_series(os.path.join(shared_dir, "series_heldout_" + args.change + ".npz"))
    jobs = []
    for index in range(heldout["mu"].shape[0]):
        jobs.append({"env_id": env_id, "seed": int(heldout["seed"][index]), "max_frames": heldout["action"].shape[1],
                     "environment_config": environment_config, "policy": "uniform", "wm_config": wm_config,
                     "actions": heldout["action"][index]})
    all_series["official"] = collect_series(jobs, args.workers, vae, device)
    length = min(heldout["mu"].shape[1], all_series["official"]["mu"].shape[1])
    checks["official_max_abs_code_difference"] = float(np.abs(heldout["mu"][:, :length] - all_series["official"]["mu"][:, :length]).max())
    checks["official_max_abs_state_difference"] = float(np.abs(heldout["true_state"][:, :length] - all_series["official"]["true_state"][:, :length]).max())
    log_message("official replay against the recorded series: code difference " + str(checks["official_max_abs_code_difference"])
                + ", state difference " + str(checks["official_max_abs_state_difference"]))
    # The read-out and the units.
    train_series = load_series(os.path.join(shared_dir, "series.npz"))
    position_count, state_names, wraps = position_count_of(env_id, train_series["true_state"].shape[2])
    readout, r2, columns = fit_readout(train_series, args.readout_frames, device, wraps)
    pose_dims = choose_pose_dims(r2, position_count, state_names)
    pose_wraps = []
    for index in pose_dims:
        pose_wraps.append(wraps[index])
    if len(pose_dims) == 0:
        # No state number can be read from a frame well enough (the car): the pose score is left empty, the latent and
        # pixel scores are still computed.
        log_message("the read-out explains no state number well enough (R^2 = " + str(np.round(r2, 3).tolist()) + "); pose score skipped")
    train_mu = train_series["mu"][~train_series["is_heldout"]]
    change = train_mu[:, 1:, :] - train_mu[:, :-1, :]
    change_scale = torch.from_numpy((change.reshape(-1, change.shape[2]).std(axis=0) + 1e-6).astype(np.float32)).to(device)
    # The unit of the normalised pose error: the spread (standard deviation) of each pose number in the training data;
    # for a wrapping angle the spread of a uniform angle, pi / sqrt(3).
    train_state = train_series["true_state"][~train_series["is_heldout"]][:, :, pose_dims]
    pose_scale = (train_state.reshape(-1, max(train_state.shape[2], 1)).std(axis=0) + 1e-6).astype(np.float32)
    for position in range(len(pose_dims)):
        if pose_wraps[position]:
            pose_scale[position] = np.pi / np.sqrt(3.0)
    used_names = []
    for index in pose_dims:
        used_names.append(state_names[index])
    log_message("read-out R^2 per state number: " + str(np.round(r2, 3).tolist()) + "; pose numbers used: " + str(used_names))
    # The batches (the same random z for the past as the fair test) and the reconstructions.
    batches = {}
    settings = {}
    for name in all_series:
        torch.manual_seed(args.seed)
        batches[name] = make_sequence_batch(all_series[name], np.arange(len(all_series[name]["mu"])), device)
        settings[name] = {"change_scale": change_scale, "readout": readout, "columns": columns, "pose_dims": pose_dims,
                          "pose_wraps": pose_wraps, "pose_scale": pose_scale,
                          "horizon": args.horizon, "start_every": rollout["start_every"], "first_start": rollout["first_start"],
                          "pixel_horizon": args.pixel_horizon, "vae": vae, "device": device,
                          "recon": reconstruct_all(vae, all_series[name], device)}
    # The floor: the read-out on the real frame's own code, and the VAE's reconstruction against the real frame.
    floors = {}
    for name in all_series:
        codes = torch.from_numpy(all_series[name]["mu"]).to(device)
        if len(pose_dims) > 0:
            pose = apply_readout(readout, codes, columns)[:, :, pose_dims]
            true_state = torch.from_numpy(all_series[name]["true_state"][:, :, pose_dims]).to(device)
            difference = pose_difference(pose, true_state, pose_wraps)
            pose_floor = float(((difference / torch.from_numpy(pose_scale).to(device)) ** 2).mean())
            pose_rmse_floor = float((difference ** 2).mean().sqrt())
            per_number = (difference ** 2).mean(dim=(0, 1)).sqrt().cpu().numpy().tolist()
        else:
            pose_floor = float("nan")
            pose_rmse_floor = float("nan")
            per_number = []
        floors[name] = {"pose": pose_floor,
                        "pose_rmse": pose_rmse_floor,
                        "pose_rmse_per_number": per_number,
                        "pixel": pixel_floor(settings[name]["recon"], all_series[name]["frames"], device)}
    # The models: every saved round of every run, and the baseline that predicts no change.
    entries = [("nothing_changes", "none", 0, None, None)]
    loaders = {"world_models": load_world_models, "world_theory_model": load_world_theory_model}
    for baseline_name in BASELINE_NAMES:
        loaders[baseline_name] = baseline_loader(baseline_name)
    runs = [["world_models", "world_models"], ["world_theory_model", "world_theory_model"]]
    if args.extra_runs != "":
        for pair in args.extra_runs.split(","):
            runs.append(pair.split(":"))
    wanted_rounds = None
    if args.rounds != "":
        wanted_rounds = []
        for piece in args.rounds.split(","):
            wanted_rounds.append(int(piece))
    for run, algo in runs:
        folder = os.path.join(experiment_dir, run, str(args.seed), "phase2", args.change)
        if not os.path.isdir(folder):
            continue
        rounds = []
        for name in os.listdir(folder):
            if name.startswith("round_") and os.path.exists(os.path.join(folder, name, "memory.pt")):
                n = int(name[len("round_"):])
                if wanted_rounds is None or n in wanted_rounds:
                    rounds.append(n)
        for n in sorted(rounds):
            entries.append((run, "settings_first", n, loaders[algo], os.path.join(folder, "round_" + str(n), "memory.pt")))
    # Score them and write the CSV.
    out_dir = os.path.join(experiment_dir, args.output_folder)
    os.makedirs(out_dir, exist_ok=True)
    columns = ["latent_step1", "latent_mean1to10", "latent_mean1to30", "pose_step1", "pose_mean1to10", "pose_mean1to30",
               "pose_rmse_step1", "pose_rmse_mean1to10", "pixel_step1", "pixel_mean1to10", "pixel_vs_recon_step1",
               "pixel_vs_recon_mean1to10"]
    with open(os.path.join(out_dir, args.change + ".csv"), "w") as csv_file:
        csv_file.write("algo,edit_order,n,test_set," + ",".join(columns) + "\n")
        # The floor rows first (the same for every model).
        for name in floors:
            csv_file.write("readout_floor,none,0," + name + ",0,0,0," + str(floors[name]["pose"]) + "," + str(floors[name]["pose"])
                           + "," + str(floors[name]["pose"]) + "," + str(floors[name]["pose_rmse"]) + "," + str(floors[name]["pose_rmse"])
                           + "," + str(floors[name]["pixel"]) + "," + str(floors[name]["pixel"]) + ",0,0\n")
        for algo, order, n, loader, path in entries:
            model = None
            if loader is not None:
                model = loader(path, device)
                model.eval()
            for name in batches:
                result = score_model(model, batches[name], all_series[name], settings[name])
                values = [result["latent"][0], result["latent"][:10].mean(), result["latent"].mean(),
                          result["pose"][0], result["pose"][:10].mean(), result["pose"].mean(),
                          result["pose_rmse"][0], result["pose_rmse"][:10].mean(),
                          result["pixel"][0], result["pixel"][:10].mean(),
                          result["pixel_vs_recon"][0], result["pixel_vs_recon"][:10].mean()]
                texts = []
                for value in values:
                    texts.append(str(float(value)))
                csv_file.write(algo + "," + order + "," + str(n) + "," + name + "," + ",".join(texts) + "\n")
            csv_file.flush()
            log_message("scored " + algo + " n=" + str(n))
    # The read-out report.
    report = {"r2_per_state_number": r2.tolist(), "state_names": state_names, "wraps": wraps, "pose_dims": pose_dims,
              "pose_names": used_names, "pose_wraps": pose_wraps, "position_count": position_count,
              "pose_scale": pose_scale.tolist(), "floors": floors, "checks": checks, "readout_frames": args.readout_frames,
              "readout_epochs": READOUT_EPOCHS, "r2_minimum": READOUT_R2_MINIMUM}
    with open(os.path.join(out_dir, args.change + "_readout.json"), "w") as report_file:
        json.dump(report, report_file, indent=1)
    log_message("scored " + str(len(entries)) + " models in " + args.change)


# Run the main function when this file is run directly.
if __name__ == "__main__":
    # Catch any error so the log always ends with DONE or FAILED.
    try:
        main()
        log_message("DONE")
    except Exception as error:
        log_message("FAILED: " + repr(error))
        raise
