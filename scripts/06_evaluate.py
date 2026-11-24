# What this file is for:
#   Stage 6 of the pipeline: evaluate a trained agent on real episodes (100 by default) and report the
#   mean and standard deviation of the return.
# Which official file it ports:
#   Port of the evaluation in WorldModelsExperiments/carracing/model.py lines 274-287 ("norender" mode).
# Which scripts use it:
#   Run it directly:  python scripts/06_evaluate.py --algo world_models --seed 0
#   scripts/10_report.py reads its result file runs/<experiment>/<algo>/<seed>/eval_<env id>.txt.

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


# What it does:
#   The main function: evaluate the agent and write the result file.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    # Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Evaluate an agent on real episodes (official model.py norender).")
    parser.add_argument("--algo", choices=["world_models", "world_theory_model", "world_theory_model_aux"], required=True)
    # The environment: its configs are in configs/<environment>/ and its results in runs/<environment>/.
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"], default="carracing")
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--seed", type=int, default=0)
    # The run folder name under runs/<experiment>/ (default: the algorithm name). Used for variants.
    parser.add_argument("--run-name", default=None)
    # Optional overrides (None means "use the config").
    parser.add_argument("--env-id", default=None)
    parser.add_argument("--episodes", type=int, default=None)
    # Which controller run to evaluate: 0 = policy.pt, k = policy_s<k>.pt (see 05_train_controller.py).
    parser.add_argument("--policy-seed", type=int, default=0)
    # Worker processes (None = the config value).
    parser.add_argument("--workers", type=int, default=None)
    # Sample the actions from the policy instead of using its mean action (how it acted while training).
    parser.add_argument("--stochastic", action="store_true")
    # Explicit checkpoint file names inside the run folder (defaults: memory.pt and the policy of --policy-seed).
    parser.add_argument("--memory-file", default="memory.pt")
    parser.add_argument("--policy-file", default=None)
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = "configs/" + args.env + "/experiment.yaml"
    # Each algorithm folder is self-contained, so take the functions from the chosen algorithm's folder.
    if args.algo == "world_models":
        from algorithms.world_models.data import log_message, load_config
        from algorithms.world_models.real_env import evaluate_policy
    elif args.algo == "world_theory_model":
        from algorithms.world_theory_model.data import log_message, load_config
        from algorithms.world_theory_model.real_env import evaluate_policy
    else:
        from algorithms.world_theory_model_aux.data import log_message, load_config
        from algorithms.world_theory_model_aux.real_env import evaluate_policy
    # Read the experiment config and fill in the settings.
    experiment_config = load_config(os.path.join(PROJECT_ROOT, args.experiment_config))
    env_id = experiment_config["phase1"]["eval_env_id"]
    num_episodes = experiment_config["phase1"]["eval_episodes"]
    if args.env_id is not None:
        env_id = args.env_id
    if args.episodes is not None:
        num_episodes = args.episodes
    # The folders and the three checkpoint files of the agent.
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    run_name = args.algo
    if args.run_name is not None:
        run_name = args.run_name
    run_dir = os.path.join(experiment_dir, run_name, str(args.seed))
    # The policy file of the chosen controller run.
    if args.policy_seed == 0:
        policy_name = "policy.pt"
    else:
        policy_name = "policy_s" + str(args.policy_seed) + ".pt"
    if args.policy_file is not None:
        policy_name = args.policy_file
    paths = {"vae": os.path.join(experiment_dir, "shared", str(args.seed), "vae.pt"),
             "memory": os.path.join(run_dir, args.memory_file), "policy": os.path.join(run_dir, policy_name)}
    # The number of worker processes.
    num_workers = experiment_config["compute"]["num_workers"]
    if args.workers is not None:
        num_workers = args.workers
    # Fixed evaluation seeds: the same tracks for both algorithms.
    seeds = []
    for episode_index in range(num_episodes):
        seeds.append(experiment_config["phase2"]["eval_seed_start"] + episode_index)
    # Run the episodes in parallel worker processes (1 core each).
    log_message("evaluating " + args.algo + " on " + str(num_episodes) + " episodes of " + env_id)
    returns = evaluate_policy(env_id, seeds, paths, num_workers, log_message, args.stochastic)
    # The result file name says which policy file, and whether actions were sampled.
    result_tag = policy_name[6:-3]
    if args.stochastic:
        result_tag = result_tag + "_stochastic"
    # Official: model.py line 287 — the average reward and its standard deviation.
    mean_return = float(np.mean(returns))
    std_return = float(np.std(returns))
    # Write the result file.
    with open(os.path.join(run_dir, "eval_" + env_id + result_tag + ".txt"), "w") as result_file:
        result_file.write("episodes " + str(num_episodes) + "\n")
        result_file.write("mean_return " + str(mean_return) + "\n")
        result_file.write("std_return " + str(std_return) + "\n")
        result_file.write("min_return " + str(float(np.min(returns))) + "\n")
        result_file.write("max_return " + str(float(np.max(returns))) + "\n")
    # Report the result.
    log_message("EVAL RESULT " + args.algo + " " + policy_name + " (" + args.memory_file + ", "
                + ("sampled" if args.stochastic else "mean") + " actions) in " + env_id + ": mean return " + str(round(mean_return, 1)) + " +- "
                + str(round(std_return, 1)) + " over " + str(num_episodes) + " episodes")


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
