# What this file is for:
#   Stage 5 of the pipeline: train the controller C.
#     --method ppo    PPO inside the dream of the chosen memory model (no real data is used),
#     --method cmaes  the original CMA-ES training in the real env (used by BOTH algorithms for the final results).
# Which official file it ports:
#   The CMA-ES method ports WorldModelsExperiments/carracing/train.py. The PPO method is ours
#   (CleanRL PPO in a batched dream).
# Which scripts use it:
#   Run it directly:  python scripts/05_train_controller.py --env cheetah_run --algo world_models --seed 0
#   Its output (policy.pt) is read by scripts/06_evaluate.py and scripts/07_adapt.py.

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
#   Collects the functions and classes of the chosen algorithm's own folder.
#   (Each algorithm folder is self-contained, so nothing is shared between them.)
# Inputs:
#   algo: string, the name of a folder in algorithms/.
# Returns:
#   parts: dictionary with the helpers ("log_message", "load_config", "save_config", "load_series",
#   "pick_device", "make_sequence_batch"), "load_memory_model", "collect_start_states", "DreamEnv",
#   "ActorCritic", "train_ppo" and "save_policy".
def load_algorithm_parts(algo):
    # Check which algorithm was asked for.
    if algo == "world_models":
        # World Models: everything comes from algorithms/world_models.
        from algorithms.world_models import data
        from algorithms.world_models.memory.mdn_rnn import load_memory_model
        from algorithms.world_models.dream_env import collect_start_states, DreamEnv
        from algorithms.world_models.ppo import ActorCritic, train_ppo, save_policy
    elif algo == "world_theory_model":
        # World Theory Model: everything comes from algorithms/world_theory_model.
        from algorithms.world_theory_model import data
        from algorithms.world_theory_model.memory.wtm import load_memory_model
        from algorithms.world_theory_model.dream_env import collect_start_states, DreamEnv
        from algorithms.world_theory_model.controller.policy import ActorCritic
        from algorithms.world_theory_model.ppo import train_ppo, save_policy
    else:
        # World Theory Model with the auxiliary head: everything comes from algorithms/world_theory_model_aux.
        from algorithms.world_theory_model_aux import data
        from algorithms.world_theory_model_aux.memory.wtm import load_memory_model
        from algorithms.world_theory_model_aux.dream_env import collect_start_states, DreamEnv
        from algorithms.world_theory_model_aux.controller.policy import ActorCritic
        from algorithms.world_theory_model_aux.ppo import train_ppo, save_policy
    # Put everything in one dictionary.
    parts = {"log_message": data.log_message, "load_config": data.load_config, "save_config": data.save_config,
             "load_series": data.load_series, "pick_device": data.pick_device,
             "make_sequence_batch": data.make_sequence_batch, "load_memory_model": load_memory_model,
             "collect_start_states": collect_start_states, "DreamEnv": DreamEnv, "ActorCritic": ActorCritic,
             "train_ppo": train_ppo, "save_policy": save_policy}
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
#   Trains the controller with PPO inside the dream and saves it.
# Inputs:
#   args: the parsed arguments.   parts: dictionary from load_algorithm_parts.
#   experiment_config: dictionary of configs/<environment>/experiment.yaml.
# Returns: nothing.
def train_with_ppo(args, parts, experiment_config):
    # Shorter names for the helpers we use most.
    log_message = parts["log_message"]
    ppo_config = experiment_config["ppo"]
    # The folders: shared data of this seed, and this algorithm's run folder.
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    shared_dir = os.path.join(experiment_dir, "shared", str(args.seed))
    run_name = args.algo
    if args.run_name is not None:
        run_name = args.run_name
    run_dir = os.path.join(experiment_dir, run_name, str(args.seed))
    # Save the config used by this run.
    parts["save_config"]({"seed": args.seed, "algo": args.algo, "method": args.method, "experiment": experiment_config},
                         os.path.join(run_dir, "controller_config_used.yaml"))
    # Seed the random numbers and choose the device.
    torch.manual_seed(args.seed * 1000 + args.policy_seed)
    random_generator = np.random.default_rng(args.seed * 1000 + args.policy_seed)
    device = parts["pick_device"](experiment_config["compute"])
    # Load the trained memory model M (its weights are not changed here).
    model = parts["load_memory_model"](os.path.join(run_dir, "memory.pt"), device)
    # Load the encoded series the dream starts come from (normal world for Phase 1).
    series = parts["load_series"](os.path.join(shared_dir, ppo_config["start_series"]))
    all_episodes = np.arange(len(series["mu"]))
    # Build the pool of real start states (latent + memory).
    log_message("collecting dream start states from " + ppo_config["start_series"] + " on " + str(device))
    starts = parts["collect_start_states"](model, series, all_episodes, ppo_config["num_start_cuts"],
                                           ppo_config["episodes_per_cut"], parts["make_sequence_batch"], device,
                                           random_generator)
    log_message("start pool: " + str(starts["z"].shape[0]) + " states")
    # Build the dream and the policy.
    if args.algo != "world_models":
        # The WTM dream's noise mode ("none" or "vae") comes from the experiment config.
        dream_env = parts["DreamEnv"](model, starts, ppo_config["num_dream_envs"], ppo_config["horizon"],
                                      experiment_config["memory"]["wtm_dream_noise"],
                                      experiment_config["memory"]["wtm_dream_temperature"])
        log_message("wtm dream noise mode: " + experiment_config["memory"]["wtm_dream_noise"] + ", temperature "
                    + str(experiment_config["memory"]["wtm_dream_temperature"]))
    else:
        dream_env = parts["DreamEnv"](model, starts, ppo_config["num_dream_envs"], ppo_config["horizon"])
    feature_size = model.z_size + model.rnn_size
    agent = parts["ActorCritic"](feature_size, model.action_size, ppo_config["hidden_size"],
                                 experiment_config["environment"]["action_mapping"]).to(device)
    # Open the CSV log and write its header.
    log_file = open(os.path.join(run_dir, "ppo_train_log" + policy_file_name(args.policy_seed)[6:-3] + ".csv"), "w")
    log_file.write("imagined_steps,mean_dream_reward,policy_loss,value_loss,entropy,approximate_kl\n")
    # Train with PPO for the Phase 1 budget of imagined steps.
    parts["train_ppo"](agent, dream_env, ppo_config, ppo_config["phase1_total_steps"], log_message, log_file)
    log_file.close()
    # Save the trained policy.
    policy_path = os.path.join(run_dir, policy_file_name(args.policy_seed))
    parts["save_policy"](agent, policy_path)
    log_message("saved " + policy_path)


# What it does:
#   Trains the linear controller with CMA-ES in the real environment and saves the best one as policy.pt
#   (so 06_evaluate.py and 07_adapt.py load it like any controller).
# Inputs:
#   args: the parsed arguments.   parts: dictionary from load_algorithm_parts.
#   experiment_config: dictionary of configs/<environment>/experiment.yaml.
# Returns: nothing.
def train_with_cmaes(args, parts, experiment_config):
    # Each algorithm folder has its own copy of the CMA-ES code.
    if args.algo == "world_models":
        from algorithms.world_models.controller.cmaes import train_cmaes
    elif args.algo == "world_theory_model":
        from algorithms.world_theory_model.controller.cmaes import train_cmaes
    else:
        from algorithms.world_theory_model_aux.controller.cmaes import train_cmaes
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
    parser = argparse.ArgumentParser(description="Train the controller (PPO in the dream, or CMA-ES).")
    parser.add_argument("--algo", choices=["world_models", "world_theory_model", "world_theory_model_aux"], required=True)
    parser.add_argument("--method", choices=["ppo", "cmaes"], default="cmaes")
    # The environment: its configs are in configs/<environment>/ and its results in runs/<environment>/.
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"], default="carracing")
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--seed", type=int, default=0)
    # The run folder name under runs/<experiment>/ (default: the algorithm name). Used for variants.
    parser.add_argument("--run-name", default=None)
    # Extra controller seed: a different PPO run on the SAME memory model, saved as policy_s<k>.pt
    # (0 = the main run, saved as policy.pt). Used to measure the run-to-run noise of PPO.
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
    # Check which training method was asked for.
    if args.method == "ppo":
        # PPO inside the dream.
        train_with_ppo(args, parts, experiment_config)
    else:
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
