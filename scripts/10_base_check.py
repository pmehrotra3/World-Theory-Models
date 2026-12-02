# What this file is for:
#   The base-model check: how well does each trained memory (World Models and the World Theory Model, both trained on
#   the normal world only) predict the UNCHANGED normal world, before any change and any adaptation? It scores both
#   memories, and the "nothing changes" baseline, exactly like scripts/08_fair_test.py: 10-step (and 30-step) open-loop
#   prediction error in units of one typical normal-world step, on two sets of normal-world episodes:
#     "official": the held-out episodes of the training series (the official random policy),
#     "matched":  20 new episodes of the normal world with uniformly random actions (the fair test's own policy).
#   A model that is already bad here cannot be rescued by any adaptation, so this separates "the base model is weak"
#   from "the adaptation is weak" (hopper and walker, 1 December 2026).
# Which official file it ports:
#   None.
# How to run it (from the project root, or inside a cluster job after unpacking the code, the shared files and both
# run folders; cluster/run_base.sh does that):
#   python scripts/10_base_check.py --env hopper_stand
#   It writes runs/<env>/base_check/Normal.csv with the columns of the fair-test CSVs.

# argparse reads the command-line arguments.
import argparse
# importlib loads scripts/08_fair_test.py as a module (its name starts with a digit, so "import" cannot).
import importlib.util
# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch


# What it does:
#   Loads scripts/08_fair_test.py from the project folder as a module, so its collect_episode and error_curve can be used.
# Inputs:
#   root: the project folder.
# Returns:
#   the module.
def load_fair_test_module(root):
    path = os.path.join(root, "scripts", "08_fair_test.py")
    spec = importlib.util.spec_from_file_location("fair_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# What it does:
#   Collects 20 new normal-world episodes with uniformly random actions and encodes them with the VAE, the same way the
#   fair test builds its matched set for a changed world (same seeds, same policy).
# Inputs:
#   fair: the loaded fair-test module.   args: the parsed arguments.   experiment_config: dictionary.
#   shared_dir: string.   max_frames: integer.   device: torch.device.   wm_config: the World Models config (the
#   official matched policy needs its sizes).
# Returns:
#   series: dictionary with "mu", "logvar", "action", "reward", "terminated".
def matched_normal_series(fair, args, experiment_config, shared_dir, max_frames, device, wm_config):
    suffix = ""
    if args.matched_policy != "uniform":
        suffix = "_" + args.matched_policy
    path = os.path.join(shared_dir, "series_matched" + suffix + "_Normal.npz")
    if os.path.exists(path):
        return fair.load_series(path)
    environment_config = experiment_config["environment"]
    jobs = []
    for index in range(args.episodes):
        jobs.append({"env_id": environment_config["id_prefix"] + "-v0",
                     "seed": fair.MATCHED_SEED_START + index, "max_frames": max_frames,
                     "environment_config": environment_config, "policy": args.matched_policy, "wm_config": wm_config})
    # One episode after the other (a worker pool cannot ship a function of a module loaded by file name; 20 episodes
    # take a few minutes, which is fine here).
    episodes = []
    for job in jobs:
        episodes.append(fair.collect_episode(job))
        fair.log_message("collected normal-world episode " + str(len(episodes)) + "/" + str(len(jobs)))
    vae = fair.load_vae(os.path.join(shared_dir, "vae.pt"), device)
    lists = {"mu": [], "logvar": [], "action": [], "reward": [], "terminated": []}
    for episode in episodes:
        with torch.no_grad():
            mu, logvar = vae.encode(fair.frames_to_tensor(episode["obs"]).to(device))
        lists["mu"].append(mu.cpu().numpy())
        lists["logvar"].append(logvar.cpu().numpy())
        for key in ["action", "reward", "terminated"]:
            lists[key].append(episode[key])
    arrays = {}
    for key in lists:
        arrays[key] = np.array(lists[key])
    np.savez_compressed(path, mu=arrays["mu"], logvar=arrays["logvar"], action=arrays["action"],
                        reward=arrays["reward"].astype(np.float32), terminated=arrays["terminated"])
    return fair.load_series(path)


# What it does:
#   The main function: build the two normal-world test sets and score both memories and the baseline on them.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    parser = argparse.ArgumentParser(description="Base-model check on the unchanged normal world.")
    parser.add_argument("--env", required=True)
    # The project folder (default: the folder above scripts/).
    parser.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--series", default="series_normal1000.npz")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-heldout", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=30)
    # More run folders to score, as in the fair test: name:algo,name:algo,... (algo = world_models or world_theory_model).
    parser.add_argument("--extra-runs", default="")
    # The policy of the matched episodes (see scripts/08_fair_test.py): "uniform" or "driving" (CarRacing).
    parser.add_argument("--matched-policy", choices=["uniform", "driving", "official"], default="uniform")
    args = parser.parse_args()
    root = os.path.abspath(args.root)
    sys.path.insert(0, root)
    fair = load_fair_test_module(root)
    experiment_config = fair.load_config(os.path.join(root, "configs", args.env, "experiment.yaml"))
    wm_config = fair.load_config(os.path.join(root, "configs", args.env, "world_models.yaml"))
    experiment_dir = os.path.join(root, "runs", experiment_config["experiment_name"])
    shared_dir = os.path.join(experiment_dir, "shared", "0")
    rollout = experiment_config["phase2"]["heldout_rollout"]
    device = fair.pick_device(experiment_config["compute"])
    # The official set: the held-out episodes of the series both memories were trained on.
    train_series = fair.load_series(os.path.join(shared_dir, args.series))
    heldout_indices = np.where(train_series["is_heldout"])[0][:args.max_heldout]
    fair.log_message("official set: " + str(len(heldout_indices)) + " held-out episodes of " + args.series)
    # The matched set: new normal-world episodes with uniformly random actions.
    matched = matched_normal_series(fair, args, experiment_config, shared_dir, wm_config["collect"]["max_frames"], device,
                                    wm_config)
    torch.manual_seed(0)
    batches = {"official": fair.make_sequence_batch(train_series, heldout_indices, device),
               "matched": fair.make_sequence_batch(matched, np.arange(len(matched["mu"])), device)}
    # The unit of the error: the same as in the fair test (series.npz, its training episodes).
    unit_series = fair.load_series(os.path.join(shared_dir, "series.npz"))
    unit_mu = unit_series["mu"][~unit_series["is_heldout"]]
    change = unit_mu[:, 1:, :] - unit_mu[:, :-1, :]
    change_scale = torch.from_numpy((change.reshape(-1, change.shape[2]).std(axis=0) + 1e-6).astype(np.float32)).to(device)
    # The models: the two trained memories and the baseline.
    entries = [["nothing_changes", None, None],
               ["world_models_normal", fair.load_world_models,
                os.path.join(experiment_dir, "world_models_normal", "0", "memory.pt")],
               ["world_theory_model_normal", fair.load_world_theory_model,
                os.path.join(experiment_dir, "world_theory_model_normal", "0", "memory.pt")]]
    loaders = {"world_models": fair.load_world_models, "world_theory_model": fair.load_world_theory_model}
    for baseline_name in fair.BASELINE_NAMES:
        loaders[baseline_name] = fair.baseline_loader(baseline_name)
    if args.extra_runs != "":
        for pair in args.extra_runs.split(","):
            run_name, algo = pair.split(":")
            path = os.path.join(experiment_dir, run_name, "0", "memory.pt")
            if os.path.exists(path):
                entries.append([run_name, loaders[algo], path])
            else:
                fair.log_message("no checkpoint for " + run_name + ", skipped")
    out_dir = os.path.join(experiment_dir, "base_check")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "Normal.csv"), "w") as csv_file:
        csv_file.write("algo,edit_order,n,test_set,error_step1,error_mean1to10,error_mean1to30,accuracy_step1,accuracy_mean1to10\n")
        for name, loader, path in entries:
            model = None
            if loader is not None:
                model = loader(path, device)
                model.eval()
            for set_name in batches:
                curve, accuracy = fair.error_curve(model, batches[set_name], change_scale, args.horizon,
                                                   rollout["start_every"], rollout["first_start"])
                csv_file.write(name + ",none,0," + set_name + "," + str(curve[0]) + "," + str(curve[:10].mean()) + ","
                               + str(curve.mean()) + "," + str(accuracy[0]) + "," + str(accuracy[:10].mean()) + "\n")
                fair.log_message(name + " " + set_name + ": 1-step %.3f, mean 1-10 %.3f, mean 1-30 %.3f"
                                 % (curve[0], curve[:10].mean(), curve.mean()))
            csv_file.flush()


# Run the main function when this file is run directly.
if __name__ == "__main__":
    # Catch any error so the log always ends with DONE or FAILED.
    try:
        main()
        print("DONE", flush=True)
    except Exception as error:
        print("FAILED: " + repr(error), flush=True)
        raise
