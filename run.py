# What this file is for:
#   Runs the whole experiment for one task, or only some of its steps, by calling the scripts in scripts/ in order.
#   Both algorithms (World Models and the World Theory Model) go through exactly the same steps.
#
#   The steps, in order:
#     data       collect random-policy episodes (training worlds, normal world, and one held-out set per altered world)
#     vision     train the VAE that turns each 64x64 frame into 32 numbers
#     encode     turn every collected frame into those 32 numbers
#     memory     train the memory of both algorithms
#     controller train the linear controller of both algorithms with CMA-ES in the real environment
#     score      score both agents on 100 episodes in the normal world and in every altered world
#     adapt      break the world in the middle of an episode and let both memories adapt
#     test       the fair test of every adapted memory, on new episodes of each altered world
#     figures    draw the figures
#
# How to run it (from the project root):
#   python run.py --env cheetah_run                       # every step
#   python run.py --env cheetah_run --steps adapt test    # only these steps
#   python run.py --env cheetah_run --from memory         # this step and every later one
#   python run.py --env cheetah_run --dry-run             # only print the commands
#
# Every step writes its log to runs/logs/<env>/<step>_<name>.log. The run stops at the first step that fails.

# argparse reads the command-line arguments.
import argparse
# os builds file paths.
import os
# subprocess runs the scripts.
import subprocess
# sys gives the Python program that is running this file.
import sys
# time measures how long each command takes.
import time

# yaml reads the experiment config (which altered worlds a task has).
import yaml

# The project folder (the folder of this file).
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# The two algorithms, in the order they are run.
ALGORITHMS = ["world_models", "world_theory_model"]
# Every step, in order.
STEPS = ["data", "vision", "encode", "memory", "controller", "score", "adapt", "test", "figures"]


# What it does:
#   The start of a command: this Python and the script.
# Inputs:
#   name: string, the file name of a script in scripts/.
# Returns:
#   A list of command-line words.
def script(name):
    return [sys.executable, os.path.join("scripts", name)]


# What it does:
#   Builds the list of commands of one step.
# Inputs:
#   step: string, one of STEPS.   env: string, the task.   changes: list of altered-world names.
# Returns:
#   commands: list of [log name, list of command-line words].
def step_commands(step, env, changes):
    commands = []
    if step == "data":
        commands.append(["01_collect", script("01_collect.py") + ["--env", env]])
        commands.append(["01_collect_normal", script("01_collect.py") + ["--env", env, "--normal-world"]])
        for change in changes:
            commands.append(["01_collect_" + change, script("01_collect.py") + ["--env", env, "--heldout-change", change]])
    elif step == "vision":
        commands.append(["02_train_vae", script("02_train_vae.py") + ["--env", env]])
    elif step == "encode":
        commands.append(["03_encode", script("03_encode.py") + ["--env", env]])
        commands.append(["03_encode_normal", script("03_encode.py") + ["--env", env, "--normal-world"]])
        for change in changes:
            commands.append(["03_encode_" + change, script("03_encode.py") + ["--env", env, "--heldout-change", change]])
    elif step == "memory":
        for algo in ALGORITHMS:
            commands.append(["04_train_memory_" + algo, script("04_train_memory.py") + ["--env", env, "--algo", algo]])
    elif step == "controller":
        for algo in ALGORITHMS:
            commands.append(["05_" + algo, script("05_train_controller.py") + ["--env", env, "--algo", algo]])
    elif step == "score":
        prefix = read_experiment(env)["environment"]["id_prefix"]
        for algo in ALGORITHMS:
            commands.append(["06_" + algo, script("06_evaluate.py") + ["--env", env, "--algo", algo]])
            for change in changes:
                commands.append(["06_" + algo + "_" + change, script("06_evaluate.py")
                                 + ["--env", env, "--algo", algo, "--env-id", prefix + "-" + change + "-v0"]])
    elif step == "adapt":
        for algo in ALGORITHMS:
            for change in changes:
                commands.append(["07_" + algo + "_" + change, script("07_adapt.py") + ["--env", env, "--algo", algo,
                                                                                       "--change", change]])
    elif step == "test":
        for change in changes:
            commands.append(["11_" + change, script("11_matched_heldout.py") + ["--env", env, "--change", change]])
    elif step == "figures":
        commands.append(["08_figures", script("08_figures.py") + ["--env", env]])
    return commands


# What it does:
#   Reads configs/<env>/experiment.yaml.
# Inputs:
#   env: string, the task.
# Returns:
#   The config as a dictionary.
def read_experiment(env):
    with open(os.path.join(PROJECT_ROOT, "configs", env, "experiment.yaml")) as config_file:
        return yaml.safe_load(config_file)


# What it does:
#   The main function: work out the steps, then run (or print) their commands one by one.
# Inputs: none (it reads the command line).   Returns: nothing (exits with 1 if a command fails).
def main():
    parser = argparse.ArgumentParser(description="Run the whole experiment for one task, or some of its steps.")
    parser.add_argument("--env", required=True,
                        choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"])
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=None, help="only these steps")
    parser.add_argument("--from", dest="from_step", choices=STEPS, default=None, help="this step and every later one")
    parser.add_argument("--dry-run", action="store_true", help="only print the commands")
    args = parser.parse_args()
    # Which steps to run, always in pipeline order.
    chosen = STEPS
    if args.steps is not None:
        chosen = []
        for step in STEPS:
            if step in args.steps:
                chosen.append(step)
    elif args.from_step is not None:
        chosen = STEPS[STEPS.index(args.from_step):]
    # The altered worlds of this task.
    changes = read_experiment(args.env)["phase2"]["changes"]
    log_dir = os.path.join(PROJECT_ROOT, "runs", "logs", args.env)
    os.makedirs(log_dir, exist_ok=True)
    for step in chosen:
        print("== step " + step, flush=True)
        for log_name, command in step_commands(step, args.env, changes):
            print("   " + " ".join(command[1:]), flush=True)
            if args.dry_run:
                continue
            start = time.time()
            with open(os.path.join(log_dir, log_name + ".log"), "w") as log_file:
                result = subprocess.run(command, cwd=PROJECT_ROOT, stdout=log_file, stderr=subprocess.STDOUT)
            minutes = round((time.time() - start) / 60.0, 1)
            if result.returncode != 0:
                print("   FAILED after " + str(minutes) + " min, see runs/logs/" + args.env + "/" + log_name + ".log", flush=True)
                sys.exit(1)
            print("   done in " + str(minutes) + " min", flush=True)
    print("ALL DONE", flush=True)


# Run the main function when this file is run directly.
if __name__ == "__main__":
    main()
