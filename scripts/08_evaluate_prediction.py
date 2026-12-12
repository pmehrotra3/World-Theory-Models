# What this file is for:
#   Stage 8 of the pipeline: an evaluation of the adapted memory models. The models adapt on real transitions with
#   uniformly random actions, so they are tested here on NEW episodes of the same altered world with uniformly random
#   actions ("matched"), and, for comparison, on the held-out episodes of the official random policy ("official").
#   Every saved round of every algorithm is tested, plus the baseline that predicts "nothing changes".
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly after scripts/07_adapt.py:  python scripts/08_evaluate_prediction.py --env cheetah_run --change Swap03
#   It writes runs/<environment>/matched/<change>.csv (or the folder given by --output-folder).

# argparse reads the command-line arguments.
import argparse
# multiprocessing collects several episodes at once.
import multiprocessing
# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "scripts").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import envs" and "import algorithms" work.
sys.path.insert(0, PROJECT_ROOT)

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch
# gymnasium creates the environments.
import gymnasium
# Importing envs registers every environment ID.
import envs

# Shared helpers (the World Models copy; the other copies are identical).
from algorithms.world_models.data import log_message, load_config, load_series, make_sequence_batch, pick_device
# The VAE and the three memory models.
from algorithms.world_models.vision.vae import load_vae, frames_to_tensor
from algorithms.world_models.memory.mdn_rnn import load_memory_model as load_world_models
from algorithms.world_theory_model.memory.wtm import load_memory_model as load_world_theory_model
# The baselines (DreamerV3-style, TD-MPC2-style, RIM-style, official DreamerV3 and TD-MPC2): one folder each.
import importlib
BASELINE_NAMES = ["dreamer_style", "tdmpc2_style", "rim_style", "dreamerv3_official", "tdmpc2_official"]


# What it does:
#   The loader of a baseline's checkpoint, from its own folder.
# Inputs: name: string, one of BASELINE_NAMES.   Returns: the folder's load_memory_model function.
def baseline_loader(name):
    return importlib.import_module("algorithms." + name + ".memory.common").load_memory_model
# The official random policy (the data-collection policy), for --matched-policy official.
from algorithms.world_models.random_policy import RandomPolicyExplorer

# The first seed of the matched test episodes (no other stage uses these seeds).
MATCHED_SEED_START = 950000


# What it does:
#   The job of one worker: one episode with uniformly random actions.
# Inputs:
#   job: dictionary with "env_id", "seed", "max_frames" and "environment_config".
# Returns:
#   dictionary with "obs" (T, 64, 64, 3), "action" (T, m), "reward" (T,), "terminated" (T,).
def collect_episode(job):
    torch.set_num_threads(1)
    env = gymnasium.make(job["env_id"], full_episode=True)
    observation, info = env.reset(seed=job["seed"])
    random_generator = np.random.default_rng(job["seed"])
    lists = {"obs": [], "action": [], "reward": [], "terminated": []}
    # The "official" policy: the data-collection policy itself (one random controller per episode, from the seed).
    explorer = None
    if job.get("policy", "uniform") == "official":
        explorer = RandomPolicyExplorer(job["wm_config"], job["seed"])
    for frame_index in range(job["max_frames"]):
        lists["obs"].append(observation)
        # A uniformly random action: CarRacing steer in [-1, 1], gas and brake in [0, 1]; otherwise all in [-1, 1].
        # The "driving" policy (CarRacing only): gas in [0.3, 1], no brake, so the car moves; with uniformly random pedals
        # it crawls, and a test on such episodes is passed by predicting that nothing changes.
        if explorer is not None:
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
        lists["reward"].append(reward)
        lists["terminated"].append(info["real_terminated"])
        if terminated or truncated:
            break
    env.close()
    episode = {}
    for key in lists:
        episode[key] = np.array(lists[key])
    return episode


# What it does:
#   Collects and encodes the matched test episodes (once; later calls read the saved file).
# Inputs:
#   args: the parsed arguments.   experiment_config: dictionary.   shared_dir: string.   max_frames: integer.
#   device: torch.device.
# Returns:
#   series: dictionary with "mu", "logvar" (N, T, 32), "action" (N, T, m), "reward", "terminated" (N, T).
def matched_series(args, experiment_config, shared_dir, max_frames, device, wm_config=None):
    suffix = ""
    if args.matched_policy != "uniform":
        suffix = "_" + args.matched_policy
    path = os.path.join(shared_dir, "series_matched" + suffix + "_" + args.change + ".npz")
    if os.path.exists(path):
        return load_series(path)
    environment_config = experiment_config["environment"]
    jobs = []
    for index in range(args.episodes):
        jobs.append({"env_id": environment_config["id_prefix"] + "-" + args.change + "-v0",
                     "seed": MATCHED_SEED_START + index, "max_frames": max_frames,
                     "environment_config": environment_config, "policy": args.matched_policy, "wm_config": wm_config})
    context = multiprocessing.get_context("spawn")
    with context.Pool(processes=args.workers) as pool:
        episodes = pool.map(collect_episode, jobs, chunksize=1)
    # Encode the frames with the VAE.
    vae = load_vae(os.path.join(shared_dir, "vae.pt"), device)
    lists = {"mu": [], "logvar": [], "action": [], "reward": [], "terminated": []}
    for episode in episodes:
        with torch.no_grad():
            mu, logvar = vae.encode(frames_to_tensor(episode["obs"]).to(device))
        lists["mu"].append(mu.cpu().numpy())
        lists["logvar"].append(logvar.cpu().numpy())
        for key in ["action", "reward", "terminated"]:
            lists[key].append(episode[key])
    arrays = {}
    for key in lists:
        arrays[key] = np.array(lists[key])
    np.savez_compressed(path, mu=arrays["mu"], logvar=arrays["logvar"], action=arrays["action"],
                        reward=arrays["reward"].astype(np.float32), terminated=arrays["terminated"])
    return load_series(path)


# What it does:
#   The error of open-loop predictions, measured as in scripts/07_adapt.py: from the real latent mean and the memory of
#   the real past, with the real actions, in units of the typical one-step change.
# Inputs:
#   model: a memory model, or None for the baseline that predicts that nothing changes.   batch: dictionary.
#   change_scale: tensor (32,).   horizon, start_every, first_start: integers.
# Returns:
#   curve: numpy array (horizon,), the mean error at every step.
#   accuracy: numpy array (horizon,), the share of predicted numbers within half a typical change (the paper's accuracy).
def error_curve(model, batch, change_scale, horizon, start_every, first_start):
    curves = []
    # The paper's accuracy: the share of predicted numbers within half a typical one-step change of the real ones.
    accuracy_curves = []
    with torch.no_grad():
        for start in range(first_start, batch["mu"].shape[1] - horizon, start_every):
            z = batch["mu"][:, start]
            if model is not None:
                state = model.sequence_final_state(batch["z"][:, :start], batch["action"][:, :start])
            errors = []
            accuracies = []
            for k in range(horizon):
                if model is not None:
                    z, state = model.step_mean(z, batch["action"][:, start + k], state)
                normalized = (z - batch["mu"][:, start + k + 1]) / change_scale
                errors.append((normalized ** 2).mean())
                accuracies.append((normalized.abs() < 0.5).float().mean())
            curves.append(torch.stack(errors))
            accuracy_curves.append(torch.stack(accuracies))
    return torch.stack(curves).mean(dim=0).cpu().numpy(), torch.stack(accuracy_curves).mean(dim=0).cpu().numpy()


# What it does:
#   The main function: build both test sets and test every saved round of every algorithm.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    parser = argparse.ArgumentParser(description="Test adapted memories on matched held-out episodes.")
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin",
                                          "reacher_easy"], default="carracing")
    parser.add_argument("--change", required=True)
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=30)
    # More run folders to test, as "folder:algorithm" pairs separated by commas (for example the runs of a search).
    parser.add_argument("--extra-runs", default="")
    # The policy of the matched test episodes: "uniform" (every command uniformly random) or "driving" (CarRacing: gas
    # in [0.3, 1] and no brake, so the car moves; the file is series_matched_driving_<change>.npz).
    # "official": the data-collection policy itself (a random linear controller per episode): the test episodes then
    # come from the same distribution as the training data (used for CarRacing; series_matched_official_<change>.npz).
    parser.add_argument("--matched-policy", choices=["uniform", "driving", "official"], default="uniform")
    # The folder (inside the experiment folder) the CSV is written to, so two tests can run at once without clashing.
    parser.add_argument("--output-folder", default="matched")
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = os.path.join("configs", args.env, "experiment.yaml")
    experiment_config = load_config(os.path.join(PROJECT_ROOT, args.experiment_config))
    wm_config = load_config(os.path.join(PROJECT_ROOT, "configs", args.env, "world_models.yaml"))
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    shared_dir = os.path.join(experiment_dir, "shared", str(args.seed))
    rollout = experiment_config["phase2"]["heldout_rollout"]
    device = pick_device(experiment_config["compute"])
    # The two test sets.
    all_series = {"matched": matched_series(args, experiment_config, shared_dir, wm_config["collect"]["max_frames"], device, wm_config),
                  "official": load_series(os.path.join(shared_dir, "series_heldout_" + args.change + ".npz"))}
    batches = {}
    for name in all_series:
        torch.manual_seed(args.seed)
        batches[name] = make_sequence_batch(all_series[name], np.arange(len(all_series[name]["mu"])), device)
    # The unit of the error: the typical one-step change in the training data.
    train_series = load_series(os.path.join(shared_dir, "series.npz"))
    train_mu = train_series["mu"][~train_series["is_heldout"]]
    change = train_mu[:, 1:, :] - train_mu[:, :-1, :]
    change_scale = torch.from_numpy((change.reshape(-1, change.shape[2]).std(axis=0) + 1e-6).astype(np.float32)).to(device)
    # The models to test: every round folder of every algorithm (also the runs with re-link first), and the baseline.
    entries = [("nothing_changes", "none", 0, None, None)]
    loaders = {"world_models": load_world_models, "world_theory_model": load_world_theory_model}
    for baseline_name in BASELINE_NAMES:
        loaders[baseline_name] = baseline_loader(baseline_name)
    # Every run folder to test and the algorithm that loads it: the three main ones, plus the extra ones.
    runs = [["world_models", "world_models"], ["world_theory_model", "world_theory_model"]]
    if args.extra_runs != "":
        for pair in args.extra_runs.split(","):
            runs.append(pair.split(":"))
    for run, algo in runs:
        for variant in ["", "_relink_first"]:
            folder = os.path.join(experiment_dir, run, str(args.seed), "phase2", args.change + variant)
            if not os.path.isdir(folder):
                continue
            rounds = []
            for name in os.listdir(folder):
                if name.startswith("round_") and os.path.exists(os.path.join(folder, name, "memory.pt")):
                    rounds.append(int(name[len("round_"):]))
            for n in sorted(rounds):
                entries.append((run, "settings_first" if variant == "" else "relink_first", n, loaders[algo],
                                os.path.join(folder, "round_" + str(n), "memory.pt")))
    # Test them and write the CSV.
    out_dir = os.path.join(experiment_dir, args.output_folder)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, args.change + ".csv"), "w") as csv_file:
        csv_file.write("algo,edit_order,n,test_set,error_step1,error_mean1to10,error_mean1to30,accuracy_step1,accuracy_mean1to10\n")
        for algo, order, n, loader, path in entries:
            model = None
            if loader is not None:
                model = loader(path, device)
                model.eval()
            for name in batches:
                curve, accuracy = error_curve(model, batches[name], change_scale, args.horizon, rollout["start_every"],
                                              rollout["first_start"])
                csv_file.write(algo + "," + order + "," + str(n) + "," + name + "," + str(curve[0]) + ","
                               + str(curve[:10].mean()) + "," + str(curve.mean()) + "," + str(accuracy[0]) + ","
                               + str(accuracy[:10].mean()) + "\n")
            csv_file.flush()
    log_message("tested " + str(len(entries)) + " models in " + args.change)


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
