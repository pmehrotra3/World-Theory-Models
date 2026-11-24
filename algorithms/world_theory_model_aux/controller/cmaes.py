# What this file is for:
#   The World Theory Model agent trained like the original World Models agent: CMA-ES on the 867 parameters
#   of the linear controller, with the fitness measured in the REAL environment (no dream). The WTM only
#   supplies the features h that the controller sees next to z.
# NOTE: algorithms/world_models/controller/cmaes.py is a separate copy of this file. Each algorithm folder
#   is self-contained on purpose, so a change here must be repeated there by hand.
# Which official file it ports:
#   Port of WorldModelsExperiments/carracing/train.py (master loop, antithetic seeds, evaluation every
#   eval_steps generations) and es.py (class CMAES, compute_weight_decay). Lines copied are marked "Official:".
# Which scripts use it:
#   scripts/05_train_controller.py --method cmaes.

# json saves the best parameters in the official format (a list of floats).
import json
# multiprocessing runs the real episodes of a generation in parallel worker processes.
import multiprocessing
# os builds file paths.
import os
# time measures how long each generation takes.
import time
# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch
# gymnasium creates the environments.
import gymnasium
# cma is the pycma package the official code uses.
import cma
# Importing envs registers every environment ID.
import envs

# The three parts of the agent: the VAE, the memory model and the linear controller.
from algorithms.world_theory_model_aux.vision.vae import load_vae, frames_to_tensor
from algorithms.world_theory_model_aux.memory.wtm import load_memory_model
from algorithms.world_theory_model_aux.controller.linear import LinearController

# Each worker process loads the VAE and the memory model ONCE and keeps them here (loading them for every
# episode would cost more than the episode itself). This dictionary is filled by worker_setup and only read
# afterwards, so it never changes during the work.
WORKER_MODELS = {}


# What it does:
#   Runs once in every worker process: loads the VAE and the memory model and creates the environment.
# Inputs:
#   paths: dictionary with "vae" and "memory" (checkpoint files).   env_id: string.
#   action_mapping: string, see controller/linear.py.
# Returns: nothing (it fills WORKER_MODELS).
def worker_setup(paths, env_id, action_mapping):
    # One CPU thread per worker.
    torch.set_num_threads(1)
    # Load the two fixed parts of the agent on the CPU.
    WORKER_MODELS["vae"] = load_vae(paths["vae"], torch.device("cpu"))
    WORKER_MODELS["memory"] = load_memory_model(paths["memory"], torch.device("cpu"))
    # The environment (episodes may end early, as in the official training).
    WORKER_MODELS["env"] = gymnasium.make(env_id, full_episode=False)
    # The controller whose parameters are set anew for every job.
    WORKER_MODELS["controller"] = LinearController(WORKER_MODELS["memory"].z_size + WORKER_MODELS["memory"].rnn_size,
                                                   WORKER_MODELS["memory"].action_size, action_mapping)


# What it does:
#   Runs one real episode with the given controller parameters.
# Inputs:
#   parameter_vector: numpy array (867,).   seed: integer.   max_steps: integer.
# Returns:
#   episode_return: float.   num_steps: integer.
def run_episode_with_parameters(parameter_vector, seed, max_steps):
    # The models of this worker.
    vae = WORKER_MODELS["vae"]
    memory = WORKER_MODELS["memory"]
    controller = WORKER_MODELS["controller"]
    env = WORKER_MODELS["env"]
    # Official: model.py lines 131-132 — load the candidate's parameters into the controller.
    controller.set_parameters_from_vector(parameter_vector)
    # Seed PyTorch (the noise in z) and reset the env and the memory.
    torch.manual_seed(seed)
    observation, info = env.reset(seed=seed)
    state = memory.initial_state(1)
    episode_return = 0.0
    num_steps = 0
    # Official: model.py lines 187-216 — the episode loop.
    with torch.no_grad():
        for step_index in range(max_steps):
            # Encode the frame and sample z. Shape (1, 32).
            mu, logvar = vae.encode(frames_to_tensor(observation[np.newaxis]))
            z = vae.sample_z(mu, logvar)
            # Official: model.py line 99 — the features [z, h]. Shape (1, 288).
            features = torch.cat([z, state[0]], dim=1)
            # Official: model.py lines 111-114 — the linear controller's action.
            action_tensor = controller(features)
            # Official: model.py line 116 — update the memory with (z, action).
            state = memory.observe(z, action_tensor, state)
            # Step the real environment.
            observation, reward, terminated, truncated, info = env.step(action_tensor[0].numpy().astype(np.float32))
            episode_return = episode_return + reward
            num_steps = num_steps + 1
            if terminated or truncated:
                break
    # Give the return and the length back.
    return float(episode_return), num_steps


# What it does:
#   The job of one worker: several real episodes with one candidate, consecutive seeds, mean return.
# Inputs:
#   job: dictionary with "parameters" (867,), "seed" (first seed), "num_episodes", "max_steps", "index".
# Returns:
#   result: dictionary with "index", "mean_return", "mean_steps".
def evaluate_candidate(job):
    # Returns and lengths of the episodes.
    returns = []
    lengths = []
    # Official: model.py simulate — num_episode episodes after seeding once; we use consecutive seeds.
    for episode_index in range(job["num_episodes"]):
        episode_return, num_steps = run_episode_with_parameters(job["parameters"], job["seed"] + episode_index,
                                                                job["max_steps"])
        returns.append(episode_return)
        lengths.append(num_steps)
    # Official: train.py line 40, batch_mode = 'mean' — the fitness is the mean return.
    return {"index": job["index"], "mean_return": float(np.mean(returns)), "mean_steps": float(np.mean(lengths))}


# What it does:
#   Makes the antithetic seeds of one generation: pairs of candidates share the same seeds.
# Inputs:
#   seeder: dictionary with "next" (the next unused seed).   population_size: integer (even).
#   num_episodes: integer, episodes per candidate (each candidate uses this many consecutive seeds).
# Returns:
#   seeds: list of population_size first seeds.
def next_generation_seeds(seeder, population_size, num_episodes):
    # Official: train.py lines 304-306 — half the population gets new seeds, the other half the same ones.
    half = population_size // 2
    seeds = []
    for candidate_index in range(half):
        seeds.append(seeder["next"])
        seeder["next"] = seeder["next"] + num_episodes
    # The second half repeats the first half's seeds (antithetic sampling).
    return seeds + seeds


# What it does:
#   Evaluates a whole list of candidates in the worker pool.
# Inputs:
#   pool: the multiprocessing pool.   candidates: list of parameter vectors.   seeds: list of first seeds.
#   num_episodes: integer.   max_steps: integer.
# Returns:
#   mean_returns: numpy array (population,).   mean_steps: float, the average episode length.
def evaluate_population(pool, candidates, seeds, num_episodes, max_steps):
    # One job per candidate.
    jobs = []
    for index in range(len(candidates)):
        jobs.append({"parameters": candidates[index], "seed": seeds[index], "num_episodes": num_episodes,
                     "max_steps": max_steps, "index": index})
    # Run the jobs; collect the results by candidate index.
    mean_returns = np.zeros(len(candidates))
    steps = []
    for result in pool.imap_unordered(evaluate_candidate, jobs):
        mean_returns[result["index"]] = result["mean_return"]
        steps.append(result["mean_steps"])
    # Give the fitness values and the mean length back.
    return mean_returns, float(np.mean(steps))


# What it does:
#   Saves the parameters in the official JSON format ([parameters, score]) and as a PyTorch checkpoint
#   that real_env.load_agent can read.
# Inputs:
#   parameters: numpy array (867,).   score: float.   run_dir: string.   name: string, file name without extension.
#   input_size, action_size: integers.   action_mapping: string, see controller/linear.py.
# Returns: nothing.
def save_controller(parameters, score, run_dir, name, input_size, action_size, action_mapping):
    # Official: train.py line 372 — json.dump([params, score]).
    with open(os.path.join(run_dir, name + ".json"), "w") as json_file:
        json.dump([parameters.tolist(), float(score)], json_file)
    # The PyTorch form: the controller type, its sizes and the flat vector.
    checkpoint = {"controller": "linear", "input_size": input_size, "action_size": action_size,
                  "action_mapping": action_mapping,
                  "parameters": torch.from_numpy(parameters.astype(np.float32)), "score": float(score)}
    torch.save(checkpoint, os.path.join(run_dir, name + ".pt"))


# What it does:
#   The CMA-ES training loop in the real environment.
# Inputs:
#   paths: dictionary with "vae" and "memory".   cmaes_config: the "cmaes" config section.
#   settings: dictionary with "env_id", "num_workers", "run_dir", "seed", "action_mapping" and
#   "start_parameters" (None, or the parameters the search starts at).   log_message: the printing helper.
# Returns:
#   best_parameters: numpy array (867,), the best evaluated mean solution.   best_score: float.
def train_cmaes(paths, cmaes_config, settings, log_message):
    # The controller sizes: [z, h] -> 3 actions.
    memory = load_memory_model(paths["memory"], torch.device("cpu"))
    input_size = memory.z_size + memory.rnn_size
    action_size = memory.action_size
    num_parameters = input_size * action_size + action_size
    # Official: es.py lines 100-103 — CMA-ES from zero with sigma_init and the population size.
    # A retraining starts at the trained controller instead.
    start = num_parameters * [0.0]
    if settings["start_parameters"] is not None:
        start = settings["start_parameters"].tolist()
    strategy = cma.CMAEvolutionStrategy(start, cmaes_config["sigma_init"],
                                        {"popsize": cmaes_config["population_size"], "seed": settings["seed"] + 1})
    # Official: train.py line 279 — the seeder starts at seed_start (we offset by the experiment seed).
    seeder = {"next": settings["seed"] * 10000000 + 1}
    # The worker pool, each worker with the models loaded once.
    context = multiprocessing.get_context("spawn")
    pool = context.Pool(processes=settings["num_workers"], initializer=worker_setup, initargs=(paths, settings["env_id"], settings["action_mapping"]))
    # The CSV log of the generations.
    log_file = open(os.path.join(settings["run_dir"], "cmaes_log.csv"), "w")
    log_file.write("generation,mean_fitness,best_fitness,mean_steps,eval_return,seconds\n")
    best_score = -1e9
    best_parameters = None
    start_time = time.time()
    # Official: train.py lines 300-380 — the generations.
    for generation in range(1, cmaes_config["max_generations"] + 1):
        generation_start = time.time()
        # Official: es.py line 111 — ask for the candidates.
        candidates = np.array(strategy.ask())
        # Antithetic seeds for this generation.
        seeds = next_generation_seeds(seeder, len(candidates), cmaes_config["episodes_per_candidate"])
        # Fitness in the real environment.
        mean_returns, mean_steps = evaluate_population(pool, candidates, seeds, cmaes_config["episodes_per_candidate"],
                                                       cmaes_config["max_episode_steps"])
        # Official: es.py lines 115-119 — reward = return - weight_decay * mean(param^2); CMA-ES minimizes -reward.
        weight_decay_penalty = cmaes_config["weight_decay"] * np.mean(candidates * candidates, axis=1)
        fitness = mean_returns - weight_decay_penalty
        strategy.tell(candidates, (-fitness).tolist())
        # Every eval_every_generations generations: evaluate the current MEAN solution on fixed seeds.
        eval_return = float("nan")
        if generation % cmaes_config["eval_every_generations"] == 0 or generation == cmaes_config["max_generations"]:
            # Official: es.py line 122 — the mean solution; train.py line 260 — seeds 0..popsize-1.
            mean_solution = np.array(strategy.result[5])
            eval_seeds = []
            for index in range(cmaes_config["eval_episodes"]):
                eval_seeds.append(settings["seed"] * 10000000 + 5000000 + index)
            eval_returns, eval_steps = evaluate_population(pool, [mean_solution] * cmaes_config["eval_episodes"], eval_seeds, 1,
                                                           cmaes_config["max_episode_steps"])
            eval_return = float(np.mean(eval_returns))
            # Official: train.py lines 364-372 — keep the best evaluated solution.
            if eval_return > best_score:
                best_score = eval_return
                best_parameters = mean_solution
                save_controller(best_parameters, best_score, settings["run_dir"], "controller_cmaes_best", input_size, action_size,
                                settings["action_mapping"])
            # Always save the latest mean solution too.
            save_controller(mean_solution, eval_return, settings["run_dir"], "controller_cmaes_latest", input_size, action_size,
                            settings["action_mapping"])
            log_message("EVAL generation " + str(generation) + ": mean solution on " + str(cmaes_config["eval_episodes"])
                        + " episodes = " + str(round(eval_return, 1)) + " (best so far " + str(round(best_score, 1)) + ")")
        # Log the generation.
        seconds = time.time() - generation_start
        log_file.write(str(generation) + "," + str(float(np.mean(mean_returns))) + "," + str(float(np.max(mean_returns))) + ","
                       + str(mean_steps) + "," + str(eval_return) + "," + str(round(seconds, 1)) + "\n")
        log_file.flush()
        log_message("generation " + str(generation) + "/" + str(cmaes_config["max_generations"]) + ": population mean return "
                    + str(round(float(np.mean(mean_returns)), 1)) + ", best " + str(round(float(np.max(mean_returns)), 1))
                    + ", mean episode length " + str(round(mean_steps)) + ", " + str(round(seconds)) + " s ("
                    + str(round((time.time() - start_time) / 60.0, 1)) + " min total)")
    # Close the pool and the log.
    pool.close()
    pool.join()
    log_file.close()
    # Give the best solution back.
    return best_parameters, best_score


# What it does:
#   Adapts the linear controller inside the ADAPTED dream with CMA-ES, starting from the Phase 1 controller
#   (Phase 2; the paper's procedure for Doom). Every candidate drives the same batch of dream rollouts from the
#   real states since the change; the fitness is the mean imagined return. Same budget for both algorithms.
# Inputs:
#   model: the adapted memory model (on the device).   dream_env: a DreamEnv built on it (num_envs rollouts).
#   start_parameters: numpy array (867,), the Phase 1 controller.   config: the "dream_cmaes" config section.
#   seed: integer.   log_message: the printing helper.   action_mapping: string, see controller/linear.py.
# Returns:
#   best_parameters: numpy array (867,), the best candidate found.   best_fitness: float.
def adapt_in_dream(model, dream_env, start_parameters, config, seed, log_message, action_mapping):
    # The controller that is evaluated with each candidate's parameters, on the model's device.
    device = next(model.parameters()).device
    controller = LinearController(model.z_size + model.rnn_size, model.action_size, action_mapping).to(device)
    # Official: es.py lines 100-103 — CMA-ES, here started AT the Phase 1 solution with a small spread.
    strategy = cma.CMAEvolutionStrategy(start_parameters.tolist(), config["sigma_init"],
                                        {"popsize": config["population_size"], "seed": seed + 1})
    best_parameters = np.array(start_parameters)
    best_fitness = -1e9
    # Go through the generations.
    for generation in range(1, config["generations"] + 1):
        candidates = np.array(strategy.ask())
        fitness = np.zeros(len(candidates))
        # Every candidate drives the same dream starts (the dream reseeds its random choice of starts per reset).
        for index in range(len(candidates)):
            controller.set_parameters_from_vector(candidates[index])
            torch.manual_seed(seed * 1000 + generation)
            z, h = dream_env.reset()
            total_reward = torch.zeros(dream_env.num_envs, device=device)
            with torch.no_grad():
                for step_index in range(dream_env.horizon):
                    action = controller(torch.cat([z, h], dim=1))
                    z, h, reward, done = dream_env.step(action)
                    total_reward = total_reward + reward
            fitness[index] = total_reward.mean().item()
        # CMA-ES minimizes, so it is told the negative fitness.
        strategy.tell(candidates, (-fitness).tolist())
        # Keep the best candidate seen.
        best_index = int(np.argmax(fitness))
        if fitness[best_index] > best_fitness:
            best_fitness = float(fitness[best_index])
            best_parameters = candidates[best_index]
        if generation == 1 or generation % 5 == 0 or generation == config["generations"]:
            log_message("dream CMA-ES generation " + str(generation) + "/" + str(config["generations"]) + ": mean imagined return "
                        + str(round(float(fitness.mean()), 2)) + ", best " + str(round(float(fitness.max()), 2)))
    # Give the best candidate back.
    return best_parameters, best_fitness
