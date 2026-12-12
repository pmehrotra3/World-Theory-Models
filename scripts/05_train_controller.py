# What this file is for:
#   Stage 5 of the pipeline: train the linear controller C with CMA-ES in the real environment (both algorithms).
# Which official file it ports:
#   WorldModelsExperiments/carracing/train.py.
# Which scripts use it:
#   Run it directly:  python scripts/05_train_controller.py --env cheetah_run --algo world_models
#   Its output (policy.pt) is read by scripts/06_evaluate_controller.py and scripts/07_adapt.py.

# argparse reads the command-line arguments.
import argparse
# shutil copies files.
import shutil
# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "scripts").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works.
sys.path.insert(0, PROJECT_ROOT)

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors, neural networks and optimizers.
import torch


# What it does:
#   Collects the helpers of the chosen algorithm's own folder (each algorithm folder is self-contained).
# Inputs:
#   algo: string, the name of a folder in algorithms/.
# Returns:
#   parts: dictionary with "log_message", "load_config", "save_config", "load_series", "pick_device",
#   "make_sequence_batch" and "load_memory_model".
def load_algorithm_parts(algo):
    # Check which algorithm was asked for.
    if algo == "world_models":
        from algorithms.world_models import data
        from algorithms.world_models.memory.mdn_rnn import load_memory_model
    else:
        from algorithms.world_theory_model import data
        from algorithms.world_theory_model.memory.wtm import load_memory_model
    # Put everything in one dictionary.
    parts = {"log_message": data.log_message, "load_config": data.load_config, "save_config": data.save_config,
             "load_series": data.load_series, "pick_device": data.pick_device,
             "make_sequence_batch": data.make_sequence_batch, "load_memory_model": load_memory_model}
    # Give it back.
    return parts


# What it does:
#   Names the policy file of a controller seed: policy.pt for seed 0, policy_s1.pt for seed 1, and so on.
# Inputs:
#   policy_seed: integer.
# Returns:
#   string, the file name.
def policy_file_name(policy_seed):
    # The main run keeps the plain name.
    if policy_seed == 0:
        return "policy.pt"
    # Extra runs carry their seed in the name.
    return "policy_s" + str(policy_seed) + ".pt"


# What it does:
#   Trains the linear controller with CMA-ES in the real environment and saves the best one as policy.pt
#   (so 06_evaluate_controller.py and 07_adapt.py load it like any controller).
# Inputs:
#   args: the parsed arguments.   parts: dictionary from load_algorithm_parts.
#   experiment_config: dictionary of configs/<environment>/experiment.yaml.
# Returns: nothing.
def train_with_cmaes(args, parts, experiment_config):
    # Each algorithm folder has its own copy of the CMA-ES code.
    if args.algo == "world_models":
        from algorithms.world_models.controller.cmaes import train_cmaes
    else:
        from algorithms.world_theory_model.controller.cmaes import train_cmaes
    log_message = parts["log_message"]
    # The official numbers live in configs/<environment>/world_models.yaml (section "cmaes"); the budget may be reduced there.
    cmaes_config = parts["load_config"](os.path.join(PROJECT_ROOT, args.cmaes_config))["cmaes"]
    # The folders.
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    shared_dir = os.path.join(experiment_dir, "shared", str(args.seed))
    run_name = args.algo
    if args.run_name is not None:
        run_name = args.run_name
    run_dir = os.path.join(experiment_dir, run_name, str(args.seed))
    # The fixed parts of the agent and the settings of the run.
    paths = {"vae": os.path.join(shared_dir, "vae.pt"), "memory": os.path.join(run_dir, "memory.pt")}
    settings = {"env_id": experiment_config["phase1"]["eval_env_id"], "num_workers": experiment_config["compute"]["num_workers"],
                "run_dir": run_dir, "seed": args.seed * 100 + args.cma_seed,
                "action_mapping": experiment_config["environment"]["action_mapping"], "start_parameters": None}
    # Numbers given on the command line replace the config values.
    if args.generations is not None:
        cmaes_config["max_generations"] = args.generations
    if args.eval_every is not None:
        cmaes_config["eval_every_generations"] = args.eval_every
    if args.sigma is not None:
        cmaes_config["sigma_init"] = args.sigma
    # Retraining in an altered world: its environment, its own output folder, and the trained controller as the start.
    if args.change is not None:
        settings["env_id"] = experiment_config["environment"]["id_prefix"] + "-" + args.change + "-v0"
        checkpoint = torch.load(os.path.join(run_dir, "policy.pt"), map_location="cpu")
        settings["start_parameters"] = checkpoint["parameters"].numpy()
        retrain_name = args.change
        if args.tag is not None:
            retrain_name = args.change + "_" + args.tag
        settings["run_dir"] = os.path.join(run_dir, "retrain", retrain_name)
        # The memory the controller reads its features from.
        if args.memory_file is not None:
            paths["memory"] = os.path.join(PROJECT_ROOT, args.memory_file)
        os.makedirs(settings["run_dir"], exist_ok=True)
    if args.workers is not None:
        settings["num_workers"] = args.workers
    # Save the configs used by this run.
    parts["save_config"]({"seed": args.seed, "algo": args.algo, "method": "cmaes", "cmaes": cmaes_config,
                          "experiment": experiment_config}, os.path.join(settings["run_dir"], "controller_config_used.yaml"))
    log_message("CMA-ES in the real env for " + args.algo + ": population " + str(cmaes_config["population_size"]) + ", "
                + str(cmaes_config["episodes_per_candidate"]) + " episodes per candidate, " + str(cmaes_config["max_generations"])
                + " generations, " + str(settings["num_workers"]) + " workers")
    best_parameters, best_score = train_cmaes(paths, cmaes_config, settings, log_message)
    # Save the best controller as policy.pt, the file the other scripts load.
    shutil.copy(os.path.join(settings["run_dir"], "controller_cmaes_best.pt"), os.path.join(settings["run_dir"], "policy.pt"))
    log_message("best CMA-ES controller: " + str(round(best_score, 1)) + " -> saved as policy.pt")


# What it does:
#   The main function: read the arguments and run the chosen training method.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    # Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Train the linear controller with CMA-ES.")
    parser.add_argument("--algo", choices=["world_models", "world_theory_model"], required=True)
    # The environment: its configs are in configs/<environment>/ and its results in runs/<environment>/.
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"], default="carracing")
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--seed", type=int, default=0)
    # The run folder name under runs/<experiment>/ (default: the algorithm name). Used for variants.
    parser.add_argument("--run-name", default=None)
    # Extra controller seed on the SAME memory model, saved as policy_s<k>.pt (0 = the main run, saved as policy.pt).
    parser.add_argument("--policy-seed", type=int, default=0)
    # Worker processes for CMA-ES (None = the config value).
    parser.add_argument("--workers", type=int, default=None)
    # The config file that holds the "cmaes" section (default: the World Models config).
    parser.add_argument("--cmaes-config", default=None)
    # Extra CMA-ES seed (different search and episode seeds on the same memory model), for error bars.
    parser.add_argument("--cma-seed", type=int, default=0)
    # Retrain the controller in an ALTERED world (CMA-ES only): start at the trained controller policy.pt and search in
    # <id_prefix>-<change>-v0. The result goes to <run folder>/retrain/<change>/ (policy.pt is not touched).
    parser.add_argument("--change", default=None)
    # The memory model of a retraining (path relative to the project root; None = the run's own memory.pt), for example
    # the memory repaired by scripts/07_adapt.py: runs/cheetah_run/world_theory_model/0/phase2/SwapSides/round_500/memory.pt.
    # With --tag, the output folder becomes <run folder>/retrain/<change>_<tag>/.
    parser.add_argument("--memory-file", default=None)
    parser.add_argument("--tag", default=None)
    # Optional CMA-ES numbers of a retraining (None = the config values).
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = "configs/" + args.env + "/experiment.yaml"
    if args.cmaes_config is None:
        args.cmaes_config = "configs/" + args.env + "/world_models.yaml"
    # Get the chosen algorithm's own functions and read the experiment config.
    parts = load_algorithm_parts(args.algo)
    experiment_config = parts["load_config"](os.path.join(PROJECT_ROOT, args.experiment_config))
    # CMA-ES in the real environment (the original World Models training), for either algorithm.
    train_with_cmaes(args, parts, experiment_config)


# Run the main function when this file is run directly.
if __name__ == "__main__":
    # The printing helper for the final line (the World Models copy; both copies are identical).
    from algorithms.world_models.data import log_message as log_final_line
    # Catch any error so the log always ends with DONE or FAILED.
    try:
        main()
        # The last line of the log: the script finished.
        log_final_line("DONE")
    except Exception as error:
        # Say why the script failed, then pass the error on.
        log_final_line("FAILED: " + repr(error))
        raise
