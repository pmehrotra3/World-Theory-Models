# What this file is for:
#   Running the whole agent (V, M, C) in the REAL environment: one episode at a time, or many episodes in
#   parallel worker processes for evaluation. It can also record every transition with the memory (h, c)
#   the agent had at that moment, which Phase 2 needs to adapt the memory model.
# NOTE: algorithms/world_models/real_env.py is a separate copy of this file. Each algorithm folder is
#   self-contained on purpose, so a change here must be repeated there by hand.
# Which official file it ports:
#   The episode loop follows WorldModelsExperiments/carracing/model.py lines 154-239 (function simulate).
# Which scripts use it:
#   scripts/06_evaluate.py and scripts/07_adapt.py when run with --algo world_theory_model_aux.

# multiprocessing runs several evaluation episodes at once.
import multiprocessing
# os builds file paths.
import os
# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch
# gymnasium creates the environments.
import gymnasium
# Importing envs registers every environment ID.
import envs

# The three parts of the agent and their loaders.
from algorithms.world_theory_model_aux.vision.vae import load_vae, frames_to_tensor
from algorithms.world_theory_model_aux.memory.wtm import load_memory_model
from algorithms.world_theory_model_aux.ppo import load_policy
from algorithms.world_theory_model_aux.controller.linear import LinearController


# What it does:
#   Loads the three parts of a trained agent.
# Inputs:
#   paths: dictionary with "vae", "memory" and "policy" (the three checkpoint files).
#   device: the torch.device to load onto.
# Returns:
#   vae, memory, agent: the VAE, the memory model and the PPO policy.
def load_agent(paths, device):
    # Load the vision model V.
    vae = load_vae(paths["vae"], device)
    # Load the memory model M.
    memory = load_memory_model(paths["memory"], device)
    # Load the controller C: a PPO policy, or the linear CMA-ES controller (checkpoint with "controller": "linear").
    checkpoint = torch.load(paths["policy"], map_location=device)
    if "controller" in checkpoint and checkpoint["controller"] == "linear":
        # Checkpoints without the entry are CarRacing controllers.
        action_mapping = "carracing"
        if "action_mapping" in checkpoint:
            action_mapping = checkpoint["action_mapping"]
        agent = LinearController(checkpoint["input_size"], checkpoint["action_size"], action_mapping)
        agent.set_parameters_from_vector(checkpoint["parameters"].cpu().numpy())
        agent = agent.to(device)
    else:
        agent = load_policy(paths["policy"], device)
    # Give the three parts back.
    return vae, memory, agent


# What it does:
#   One step of the agent: encode the frame, choose the action, update the memory.
# Inputs:
#   observation: uint8 array (64, 64, 3).   vae, memory, agent: the three parts.
#   state: pair (h, c), each (1, 256), the memory before this frame.
#   deterministic: bool; True uses the mean of the policy, False samples from it.
# Returns:
#   action: float32 numpy array (3,).   next_state: pair (h, c).
#   latents: dictionary of numpy arrays "z", "mu", "logvar", each (32,).
def agent_step(observation, vae, memory, agent, state, deterministic):
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Official: model.py lines 89-91 — encode the frame. mu and logvar have shape (1, 32).
        images = frames_to_tensor(observation[np.newaxis])
        mu, logvar = vae.encode(images)
        # Official: model.py line 95 — the controller sees a SAMPLED z. Shape (1, 32).
        z = vae.sample_z(mu, logvar)
        # Official: model.py line 99 — the features are [z, h]. Shape (1, 288).
        features = torch.cat([z, state[0]], dim=1)
        # Choose the action with the PPO policy.
        if deterministic:
            # The mean action, without sampling noise (used for evaluation).
            action_tensor = agent.deterministic_env_action(features)
        elif isinstance(agent, LinearController):
            # The linear controller has no sampling: its action is deterministic.
            action_tensor = agent.deterministic_env_action(features)
        else:
            # A sampled action (used when collecting data with the current policy).
            gaussian_action, log_prob, entropy, value = agent.get_action_and_value(features)
            action_tensor = agent.to_env_action(gaussian_action)
        # Official: model.py line 116 — update the memory with (z, action).
        next_state = memory.observe(z, action_tensor, state)
    # Turn the action and the latents into numpy arrays.
    action = action_tensor[0].numpy().astype(np.float32)
    latents = {"z": z[0].numpy(), "mu": mu[0].numpy(), "logvar": logvar[0].numpy()}
    # Give everything back.
    return action, next_state, latents


# What it does:
#   Runs one real episode with the agent and records every frame.
# Inputs:
#   env: the environment.   seed: integer.   vae, memory, agent: the three parts (on the CPU).
#   max_steps: integer, the most steps to run.   deterministic: bool, see agent_step.
# Returns:
#   record: dictionary of numpy arrays with one row per step: "z", "mu", "logvar" (T, 32), "action" (T, 3),
#   "reward" (T,), "h", "c" (T, 256) (the memory BEFORE each step), "true_state" (T, 11), "terminated" (T,),
#   and "return" (one float). The latents of the frame AFTER the last step are in "last_mu" and "last_z" (32,).
def run_real_episode(env, seed, vae, memory, agent, max_steps, deterministic):
    # Lists for everything we record.
    lists = {"z": [], "mu": [], "logvar": [], "action": [], "reward": [], "h": [], "c": [], "true_state": [],
             "terminated": []}
    # Official: model.py lines 173-175 — reset the env and the memory.
    observation, info = env.reset(seed=seed)
    state = memory.initial_state(1)
    # Official: model.py line 187 — step until the episode ends or max_steps is reached.
    for step_index in range(max_steps):
        # Record the memory the agent has before this step, and the true car state.
        lists["h"].append(state[0][0].numpy())
        lists["c"].append(state[1][0].numpy())
        lists["true_state"].append(info["true_state"])
        # Official: model.py lines 194-195 — encode, choose the action, update the memory.
        action, state, latents = agent_step(observation, vae, memory, agent, state, deterministic)
        # Official: model.py line 201 — step the environment.
        observation, reward, terminated, truncated, info = env.step(action)
        # Record the latents, the action, the reward and the termination signal.
        lists["z"].append(latents["z"])
        lists["mu"].append(latents["mu"])
        lists["logvar"].append(latents["logvar"])
        lists["action"].append(action)
        lists["reward"].append(reward)
        lists["terminated"].append(info["real_terminated"])
        # Official: model.py lines 215-216 — stop when the episode is done.
        if terminated or truncated:
            break
    # Encode the frame after the last step too, so the last transition has a "next" latent.
    action, state, latents = agent_step(observation, vae, memory, agent, state, deterministic)
    # Stack the lists into arrays.
    record = {}
    for key in lists:
        record[key] = np.array(lists[key])
    record["last_mu"] = latents["mu"]
    record["last_z"] = latents["z"]
    # Official: model.py line 213 — the return is the sum of the rewards.
    record["return"] = float(np.sum(record["reward"]))
    # Give the record back.
    return record


# What it does:
#   The job of one evaluation worker: run one real episode and report its return.
# Inputs:
#   job: dictionary with "env_id", "seed", "paths" (checkpoint files) and "max_steps".
# Returns:
#   result: dictionary with "seed", "return" and "num_steps".
def evaluate_one_episode(job):
    # Use one CPU thread per worker, so the workers together never use more cores than workers.
    torch.set_num_threads(1)
    # Seed PyTorch, which draws the noise in z.
    torch.manual_seed(job["seed"])
    # Load the agent on the CPU (real episodes run one frame at a time, which is fast enough on a CPU).
    vae, memory, agent = load_agent(job["paths"], torch.device("cpu"))
    # Create the environment (episodes may end early, as in the official evaluation).
    env = gymnasium.make(job["env_id"], full_episode=False)
    # Run one episode: with the mean action of the policy (deterministic) or with sampled actions.
    record = run_real_episode(env, job["seed"], vae, memory, agent, job["max_steps"], not job["stochastic"])
    # Close the environment.
    env.close()
    # Report the return and the number of steps.
    return {"seed": job["seed"], "return": record["return"], "num_steps": len(record["reward"])}


# What it does:
#   Evaluates an agent on many real episodes in parallel.
# Inputs:
#   env_id: string.   seeds: list of integers, one per episode.   paths: dictionary of checkpoint files.
#   num_workers: integer, the number of worker processes.   log_message: the printing helper.
#   stochastic: bool; False = the policy's mean action (default), True = actions sampled from the policy.
# Returns:
#   returns: numpy array with one return per episode (in the order the episodes finished).
def evaluate_policy(env_id, seeds, paths, num_workers, log_message, stochastic=False):
    # One job per episode.
    jobs = []
    for seed in seeds:
        jobs.append({"env_id": env_id, "seed": seed, "paths": paths, "max_steps": 1000, "stochastic": stochastic})
    # A list for the returns.
    returns = []
    # Start the pool of worker processes. "spawn" starts clean processes (safe with PyTorch and CUDA).
    context = multiprocessing.get_context("spawn")
    with context.Pool(processes=min(num_workers, len(jobs))) as pool:
        # Run the episodes; results come back as they finish.
        for result in pool.imap_unordered(evaluate_one_episode, jobs):
            returns.append(result["return"])
            # Report every 10 episodes (and the last one).
            if len(returns) % 10 == 0 or len(returns) == len(jobs):
                log_message("evaluated " + str(len(returns)) + "/" + str(len(jobs)) + " episodes in " + env_id
                            + ", mean return so far " + str(round(float(np.mean(returns)), 1)))
    # Give the returns back as an array.
    return np.array(returns)
