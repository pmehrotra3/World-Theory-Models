# What this file is for:
#   Stage 1 of the pipeline: collect episodes with a random policy, in parallel worker processes.
#   Each episode draws a fresh random controller, VAE and MDN-RNN, and the controller drives on those
#   random features. One .npz file is written per episode.
# Which official file it ports:
#   Port of WorldModelsExperiments/carracing/extract.py (and extract.bash, which starts 64 workers).
# Which scripts use it:
#   Run it directly:  python scripts/01_collect.py --env cheetah_run
#   Its output is read by scripts/02_train_vae.py and scripts/03_encode.py.
#   scripts/07_adapt.py imports collect-style helpers for the held-out set later.

# argparse reads the command-line arguments.
import argparse
# multiprocessing runs several worker processes at once.
import multiprocessing
# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys
# time measures how long the collection takes.
import time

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

# Helpers: timestamped printing, configs, episode files.
from algorithms.world_models.data import log_message, load_config, save_config, save_episode
# The three parts of the World Models agent, used here with random weights.
from algorithms.world_models.vision.vae import ConvVAE, frames_to_tensor
from algorithms.world_models.memory.mdn_rnn import MDNRNN
from algorithms.world_models.controller.linear import LinearController


# What it does:
#   Builds the random policy of one episode: a VAE, an MDN-RNN and a controller with random weights.
# Inputs:
#   wm_config: dictionary, the contents of configs/<environment>/world_models.yaml.
#   random_generator: a numpy random Generator seeded with the episode seed.
# Returns:
#   vae, rnn, controller: the three models with random Cauchy weights.
def build_random_policy(wm_config, random_generator):
    # Official: extract.py line 36 — stdev = rand() * 0.01, drawn once per episode.
    stdev = random_generator.random() * wm_config["collect"]["random_stdev_max"]
    # Build the VAE with the official latent size.
    vae = ConvVAE(z_size=wm_config["vae"]["z_size"])
    # Build the MDN-RNN from its config section.
    rnn = MDNRNN(wm_config["mdn_rnn"])
    # Build the linear controller (288 inputs, one output per action dimension).
    controller = LinearController(wm_config["controller"]["input_size"], wm_config["controller"]["action_size"],
                                  wm_config["controller"]["action_mapping"])
    # Official: model.py lines 147-148 — random Cauchy weights for the controller.
    controller.set_random_parameters(random_generator, stdev)
    # Official: vae/vae.py line 150 and rnn/rnn.py line 226 — set_model_params divides the values it is
    # given by 10000 (it expects the integer format of the JSON files). The official random policy passes
    # the raw Cauchy values, so the random VAE and MDN-RNN weights really are 10000 times smaller.
    # The controller (model.py line 131) has no such division. We copy this behaviour exactly.
    stdev_after_division = stdev / 10000.0
    # Official: model.py lines 149-150 — random Cauchy weights for the VAE (then divided by 10000).
    vae.set_random_parameters(random_generator, stdev_after_division)
    # Official: model.py lines 151-152 — random Cauchy weights for the MDN-RNN (then divided by 10000).
    rnn.set_random_parameters(random_generator, stdev_after_division)
    # Give the three models back.
    return vae, rnn, controller


# What it does:
#   Chooses the action for one frame with the random policy, and updates the memory.
# Inputs:
#   observation: uint8 array of shape (64, 64, 3).
#   vae, rnn, controller: the three models.
#   state: pair (h, c), each of shape (1, 256), the memory before this frame.
# Returns:
#   action: float32 numpy array of shape (3,): (steer, gas, brake).
#   next_state: pair (h, c), each of shape (1, 256), the memory after this frame.
def choose_action(observation, vae, rnn, controller, state):
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Official: model.py lines 89-90 — scale the frame to [0, 1]. images has shape (1, 3, 64, 64).
        images = frames_to_tensor(observation[np.newaxis])
        # Official: model.py line 91 — encode the frame. mu and logvar have shape (1, 32).
        mu, logvar = vae.encode(images)
        # Official: model.py line 95 — sample z = mu + exp(logvar / 2) * noise. z has shape (1, 32).
        z = vae.sample_z(mu, logvar)
        # Official: model.py line 99 and rnn.py line 326 — the features are [z, h]. Shape (1, 288).
        features = torch.cat([z, state[0]], dim=1)
        # Official: model.py lines 111-114 — the controller gives (steer, gas, brake). Shape (1, 3).
        action_tensor = controller(features)
        # Ours: random Cauchy weights can overflow to inf or NaN, which would crash the physics engine.
        # Replace such values by 0 (do nothing).
        action_tensor = torch.nan_to_num(action_tensor, nan=0.0, posinf=0.0, neginf=0.0)
        # Official: model.py line 116 — update the memory with (z, action).
        next_state = rnn.observe(z, action_tensor, state)
    # Turn the action into a numpy array of shape (3,).
    action = action_tensor[0].numpy().astype(np.float32)
    # Give the action and the new memory back.
    return action, next_state


# What it does:
#   Runs one episode with the random policy and records every frame.
# Inputs:
#   env: the environment (full_episode=True).   seed: integer, the episode seed.
#   vae, rnn, controller: the three random models.   max_frames: integer (1000).
# Returns:
#   episode: dictionary of lists ("obs", "action", "reward", "true_state", "terminated").
#   world_vector: float32 array of shape (5,), the world of this episode.
def run_episode(env, seed, vae, rnn, controller, max_frames):
    # Start empty lists for everything we record.
    episode = {"obs": [], "action": [], "reward": [], "true_state": [], "terminated": []}
    # Official: extract.py lines 33, 39 — seed the env and reset. observation has shape (64, 64, 3).
    observation, info = env.reset(seed=seed)
    # Remember the world of this episode, shape (5,).
    world_vector = info["world_vector"]
    # Official: extract.py line 38 — the memory starts at zero. Each part has shape (1, 256).
    state = rnn.initial_state(1)
    # Official: extract.py line 41 — at most max_frames (1000) frames.
    for frame_index in range(max_frames):
        # Official: extract.py line 47 — record the frame the policy sees.
        episode["obs"].append(observation)
        # Record the true car state that belongs to this frame, shape (11,).
        episode["true_state"].append(info["true_state"])
        # Official: extract.py lines 49-50 — encode the frame and choose the action.
        action, state = choose_action(observation, vae, rnn, controller, state)
        # Official: extract.py line 52 — record the action.
        episode["action"].append(action)
        # Official: extract.py line 53 — step the environment.
        observation, reward, terminated, truncated, info = env.step(action)
        # Record the reward received after this action.
        episode["reward"].append(reward)
        # Record the real termination signal (full_episode hides it from "terminated").
        episode["terminated"].append(info["real_terminated"])
        # Official: extract.py lines 55-56 — stop when the episode is over (the 1000-step time limit).
        if terminated or truncated:
            break
    # Give the recorded episode and its world back.
    return episode, world_vector


# What it does:
#   The job of one worker: collect one episode and save it. Skips the episode if its file exists.
# Inputs:
#   job: dictionary with "seed", "env_id", "output_path" and "wm_config".
# Returns:
#   result: dictionary with "seed", "num_frames", "return" and "skipped".
def collect_one_episode(job):
    # Use one CPU thread per worker, so the workers together never use more cores than workers.
    torch.set_num_threads(1)
    # Check whether this episode was already collected (so the stage can be rerun safely).
    if os.path.exists(job["output_path"]):
        # Report that nothing had to be done.
        return {"seed": job["seed"], "num_frames": 0, "return": 0.0, "skipped": True}
    # Official: extract.py line 32 — seed the random numbers of this episode.
    random_generator = np.random.default_rng(job["seed"])
    # Seed PyTorch too (it draws the noise in z).
    torch.manual_seed(job["seed"])
    # Official: extract.py line 36 — a fresh random policy for every episode.
    vae, rnn, controller = build_random_policy(job["wm_config"], random_generator)
    # Official: extract.py line 24 — full_episode=True, so every episode runs 1000 frames.
    env = gymnasium.make(job["env_id"], full_episode=True)
    # Run the episode and record it: with the trained agent of a data round, or with the random policy.
    max_frames = job["wm_config"]["collect"]["max_frames"]
    if job["policy"] is not None:
        episode, world_vector = run_policy_episode(env, job["seed"], job["policy"], max_frames)
    else:
        episode, world_vector = run_episode(env, job["seed"], vae, rnn, controller, max_frames)
    # Close the environment to free its resources.
    env.close()
    # Official: extract.py lines 60-62 — save the episode as a compressed .npz file.
    save_episode(job["output_path"], episode, world_vector, job["seed"])
    # The return of the episode is the sum of its rewards.
    episode_return = float(np.sum(episode["reward"]))
    # Report what was collected.
    return {"seed": job["seed"], "num_frames": len(episode["obs"]), "return": episode_return, "skipped": False}


# What it does:
#   Reads the command-line arguments.
# Inputs: none (it reads sys.argv).
# Returns:
#   args: the parsed arguments.
def parse_arguments():
    # Create the argument reader.
    parser = argparse.ArgumentParser(description="Collect random-policy episodes (official extract.py).")
    # The experiment config (seeds, counts, workers).
    # The environment: its configs are in configs/<environment>/ and its results in runs/<environment>/.
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"], default="carracing")
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    # The World Models config (network sizes, collection numbers).
    parser.add_argument("--wm-config", default=None)
    # The experiment seed; outputs go to runs/<experiment>/shared/<seed>/episodes.
    parser.add_argument("--seed", type=int, default=0)
    # Optional overrides of the config values (None means "use the config").
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--env-id", default=None)
    parser.add_argument("--output-dir", default=None)
    # The first episode seed is experiment seed * 1,000,000 + this (None = the default of the chosen data set).
    parser.add_argument("--seed-offset", type=int, default=None)
    # With this flag the script collects the NORMAL-world episodes (standard car) instead of the training
    # worlds: env, count and seeds come from the "normal_world" section of the experiment config.
    parser.add_argument("--normal-world", action="store_true")
    # With this option the script collects the fixed HELD-OUT set of Phase 2 in a changed world
    # (for example --heldout-change SwapPedals): env, count and seeds come from the "phase2" config section.
    parser.add_argument("--heldout-change", default=None)
    # Iterative training (World Models paper, "Iterative Training Procedure"; our paper, Algorithm 2 line 5):
    # collect episodes with a TRAINED agent instead of the random policy. The value is the run folder under
    # runs/<experiment>/ (for example wtm_fresh_noise); the agent is that folder's memory.pt and policy file.
    parser.add_argument("--policy-run", default=None)
    parser.add_argument("--policy-algo", choices=["world_models", "world_theory_model"], default=None)
    parser.add_argument("--policy-file", default="policy.pt")
    # The data round number (1, 2, ...): sets the output folder episodes_round<k> and the seed offset.
    parser.add_argument("--round", type=int, default=1)
    # Read the arguments.
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = "configs/" + args.env + "/experiment.yaml"
    if args.wm_config is None:
        args.wm_config = "configs/" + args.env + "/world_models.yaml"
    # Give them back.
    return args


# What it does:
#   Fills in the settings of this run from the configs and the command-line overrides.
# Inputs:
#   args: the parsed arguments.   experiment_config: dictionary of configs/<environment>/experiment.yaml.
# Returns:
#   settings: dictionary with "num_episodes", "num_workers", "env_id", "output_dir".
def resolve_settings(args, experiment_config):
    # Start from the config values.
    settings = {}
    settings["num_episodes"] = experiment_config["collect"]["num_episodes"]
    settings["num_workers"] = experiment_config["compute"]["num_workers"]
    settings["env_id"] = experiment_config["collect"]["env_id"]
    # Default output folder: runs/<experiment>/shared/<seed>/episodes (shared by both algorithms).
    settings["output_dir"] = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"],
                                          "shared", str(args.seed), "episodes")
    # By default the episode seeds start at experiment seed * 1,000,000.
    settings["seed_offset"] = 0
    # Check whether the normal-world episodes were asked for.
    if args.normal_world:
        # Use the normal-world env, count, folder and seed offset from the config.
        settings["num_episodes"] = experiment_config["normal_world"]["num_episodes"]
        settings["env_id"] = experiment_config["normal_world"]["env_id"]
        settings["seed_offset"] = experiment_config["normal_world"]["seed_offset"]
        settings["output_dir"] = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"],
                                              "shared", str(args.seed), "episodes_normal")
    # Check whether the Phase 2 held-out set of a changed world was asked for.
    if args.heldout_change is not None:
        # Use the changed env, and the count and fixed seeds of the held-out set from the config.
        settings["num_episodes"] = experiment_config["phase2"]["heldout_episodes"]
        settings["env_id"] = experiment_config["environment"]["id_prefix"] + "-" + args.heldout_change + "-v0"
        settings["seed_offset"] = experiment_config["phase2"]["heldout_seed_start"]
        settings["output_dir"] = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"],
                                              "shared", str(args.seed), "episodes_heldout_" + args.heldout_change)
    # Check whether episodes with a trained policy were asked for (a data round).
    if args.policy_run is not None:
        # Normal-world episodes, count and seeds from the "phase1" config section.
        settings["num_episodes"] = experiment_config["phase1"]["episodes_per_data_round"]
        settings["env_id"] = experiment_config["phase1"]["eval_env_id"]
        settings["seed_offset"] = 100000 * args.round
        settings["output_dir"] = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"],
                                              args.policy_run, str(args.seed), "episodes_round" + str(args.round))
    # Replace each value that was given on the command line.
    if args.num_episodes is not None:
        settings["num_episodes"] = args.num_episodes
    if args.num_workers is not None:
        settings["num_workers"] = args.num_workers
    if args.env_id is not None:
        settings["env_id"] = args.env_id
    if args.output_dir is not None:
        settings["output_dir"] = args.output_dir
    if args.seed_offset is not None:
        settings["seed_offset"] = args.seed_offset
    # The trained agent to collect with (None = the random policy).
    settings["policy"] = None
    if args.policy_run is not None:
        experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
        run_dir = os.path.join(experiment_dir, args.policy_run, str(args.seed))
        settings["policy"] = {"algo": args.policy_algo, "vae": os.path.join(experiment_dir, "shared", str(args.seed), "vae.pt"),
                              "memory": os.path.join(run_dir, "memory.pt"), "policy": os.path.join(run_dir, args.policy_file)}
    # Give the settings back.
    return settings


# What it does:
#   Runs one episode with a TRAINED agent (sampling its actions, so the data has some exploration) and records
#   every frame, in the same format as the random-policy episodes.
# Inputs:
#   env: the environment (full_episode=True).   seed: integer.   policy: dictionary with "algo" and the three
#   checkpoint files.   max_frames: integer (1000).
# Returns:
#   episode: dictionary of lists ("obs", "action", "reward", "true_state", "terminated").   world_vector: (5,).
def run_policy_episode(env, seed, policy, max_frames):
    # Each algorithm folder is self-contained: take the agent loader and step function from the right one.
    if policy["algo"] == "world_models":
        from algorithms.world_models.real_env import load_agent, agent_step
    else:
        from algorithms.world_theory_model.real_env import load_agent, agent_step
    # Load the agent on the CPU.
    vae, memory, agent = load_agent(policy, torch.device("cpu"))
    # Start empty lists for everything we record.
    episode = {"obs": [], "action": [], "reward": [], "true_state": [], "terminated": []}
    # Reset the env and the memory.
    observation, info = env.reset(seed=seed)
    world_vector = info["world_vector"]
    state = memory.initial_state(1)
    # Drive for at most max_frames frames.
    for frame_index in range(max_frames):
        # Record the frame and the true state.
        episode["obs"].append(observation)
        episode["true_state"].append(info["true_state"])
        # The agent's own action, SAMPLED from its policy (deterministic=False).
        action, state, latents = agent_step(observation, vae, memory, agent, state, False)
        episode["action"].append(action)
        # Step the environment and record the reward and the real termination flag.
        observation, reward, terminated, truncated, info = env.step(action)
        episode["reward"].append(reward)
        episode["terminated"].append(info["real_terminated"])
        if terminated or truncated:
            break
    # Give the recorded episode and its world back.
    return episode, world_vector


# What it does:
#   Builds the list of jobs, one per episode.
# Inputs:
#   settings: dictionary from resolve_settings.   wm_config: dictionary of configs/<environment>/world_models.yaml.
#   experiment_seed: integer, the seed of the experiment.
# Returns:
#   jobs: list of dictionaries, each with "seed", "env_id", "output_path", "wm_config".
def build_jobs(settings, wm_config, experiment_seed):
    # Start an empty list of jobs.
    jobs = []
    # Go through the episode numbers.
    for episode_index in range(settings["num_episodes"]):
        # Each episode gets its own seed: experiment seed * 1,000,000 + seed offset + episode number.
        episode_seed = experiment_seed * 1000000 + settings["seed_offset"] + episode_index
        # The file name contains the seed, padded with zeros so that sorting by name sorts by seed.
        file_name = "episode_" + str(episode_seed).zfill(10) + ".npz"
        # The full path of the episode file.
        output_path = os.path.join(settings["output_dir"], file_name)
        # Describe the job.
        job = {"seed": episode_seed, "env_id": settings["env_id"], "output_path": output_path, "wm_config": wm_config,
               "policy": settings["policy"]}
        # Add it to the list.
        jobs.append(job)
    # Give the list back.
    return jobs


# What it does:
#   Runs all jobs in a pool of worker processes and prints progress.
# Inputs:
#   jobs: list of job dictionaries.   num_workers: integer, the number of worker processes.
# Returns: nothing.
def run_jobs(jobs, num_workers):
    # Remember when we started.
    start_time = time.time()
    # Count finished episodes and recorded frames.
    num_finished = 0
    total_frames = 0
    # Start the pool of worker processes (official extract.bash starts 64 workers).
    with multiprocessing.Pool(processes=num_workers) as pool:
        # Hand out the jobs; results come back in the order in which they finish.
        for result in pool.imap_unordered(collect_one_episode, jobs):
            # Count this episode and its frames.
            num_finished = num_finished + 1
            total_frames = total_frames + result["num_frames"]
            # Print a progress line every 10 episodes (and for the last one).
            if num_finished % 10 == 0 or num_finished == len(jobs):
                # Minutes since the start.
                minutes = (time.time() - start_time) / 60.0
                # Official: extract.py line 59 — report the recorded frames.
                log_message("collected " + str(num_finished) + "/" + str(len(jobs)) + " episodes, "
                            + str(total_frames) + " new frames, last return " + str(round(result["return"], 1))
                            + ", " + str(round(minutes, 1)) + " min")


# What it does:
#   The main function: read the configs, save them, and collect all episodes.
# Inputs: none.   Returns: nothing.
def main():
    # Read the command-line arguments.
    args = parse_arguments()
    # Read the two config files.
    experiment_config = load_config(os.path.join(PROJECT_ROOT, args.experiment_config))
    wm_config = load_config(os.path.join(PROJECT_ROOT, args.wm_config))
    # Work out the settings of this run.
    settings = resolve_settings(args, experiment_config)
    # Create the output folder.
    os.makedirs(settings["output_dir"], exist_ok=True)
    # Save the configs and settings used by this run next to the data.
    used_config = {"seed": args.seed, "settings": settings, "experiment": experiment_config, "world_models": wm_config}
    save_config(used_config, os.path.join(os.path.dirname(settings["output_dir"]),
                                          os.path.basename(settings["output_dir"]) + "_collect_config_used.yaml"))
    # Say what is about to happen.
    log_message("collecting " + str(settings["num_episodes"]) + " episodes in " + settings["env_id"] + " with "
                + str(settings["num_workers"]) + " workers (1 core each) into " + settings["output_dir"])
    # Build the jobs and run them.
    jobs = build_jobs(settings, wm_config, args.seed)
    run_jobs(jobs, settings["num_workers"])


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
