# What this file is for:
#   Phase 2 of the experiment: the world changes, and the agent adapts in rounds.
#   One real episode is driven. After a short warm-up in the normal world the car is changed in place
#   (for example gas and brake are swapped). Then, at n = 0, 1, 5, 20, 50, 100 real transitions since the change:
#     1. adapt the memory model on those n transitions (WTM: repair; World Models: fine-tune),
#     2. optionally adapt the controller inside the adapted dream (config adapt_controller; off by default),
#     3. measure the held-out prediction errors and the real return in the changed world.
#   Every adaptation starts from the pre-change model and the pre-change policy.
# Which official file it ports:
#   None (the official World Models code has no changed worlds). It follows Algorithm 2 of the paper
#   with rounds at fixed n instead of an error trigger.
# Which scripts use it:
#   Run it directly:  python scripts/07_adapt.py --env cheetah_run --algo world_theory_model --change FlipAll
#   It needs the held-out set of the change first:
#     python scripts/01_collect.py --env cheetah_run --heldout-change SwapPedals
#     python scripts/03_encode.py  --seed 0 --heldout-change SwapPedals
#   Its CSV is read by scripts/09_figures.py.

# argparse reads the command-line arguments.
import argparse
# copy makes full copies of models.
import copy
# shutil copies files.
import shutil
# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys
# time measures how long each round takes.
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


# What it does:
#   Gives the function that switches the world of a running environment, from the chosen environment's own folder.
# Inputs:
#   env_name: string, the name of a folder in envs/.
# Returns:
#   the function apply_change_to_env(env, change_name) of that folder.
def load_change_function(env_name):
    if env_name == "carracing":
        from envs.carracing.changed import apply_change_to_env
    elif env_name == "cheetah_run":
        from envs.cheetah_run.changed import apply_change_to_env
    elif env_name == "walker_walk":
        from envs.walker_walk.changed import apply_change_to_env
    elif env_name == "hopper_stand":
        from envs.hopper_stand.changed import apply_change_to_env
    elif env_name == "finger_spin":
        from envs.finger_spin.changed import apply_change_to_env
    else:
        from envs.reacher_easy.changed import apply_change_to_env
    return apply_change_to_env


# What it does:
#   Draws one uniformly random environment action.
# Inputs:
#   exploration: a numpy Generator.   environment_config: the "environment" config section.
# Returns:
#   action: list of numbers. CarRacing: steer in [-1, 1], gas and brake in [0, 1]. Otherwise every number in [-1, 1].
def random_environment_action(exploration, environment_config, observation=None):
    # The official random policy (phase2.exploration_policy: official): it needs the current frame.
    if hasattr(exploration, "action"):
        return exploration.action(observation).tolist()
    if environment_config["action_mapping"] == "carracing":
        return [exploration.uniform(-1.0, 1.0), exploration.uniform(0.0, 1.0), exploration.uniform(0.0, 1.0)]
    action = []
    for dimension in range(environment_config["action_size"]):
        action.append(exploration.uniform(-1.0, 1.0))
    return action


# What it does:
#   Collects the functions of the chosen algorithm's own folder.
#   (Each algorithm folder is self-contained, so nothing is shared between them.)
# Inputs:
#   algo: string, the name of a folder in algorithms/.
# Returns:
#   parts: dictionary of functions and classes, with the same keys for both algorithms.
def load_algorithm_parts(algo):
    # Check which algorithm was asked for.
    if algo == "world_models":
        # World Models: everything comes from algorithms/world_models.
        from algorithms.world_models import data
        from algorithms.world_models.vision.vae import load_vae, frames_to_tensor
        from algorithms.world_models.memory.mdn_rnn import load_memory_model, save_memory_model
        from algorithms.world_models.dream_env import DreamEnv
        from algorithms.world_models.real_env import evaluate_policy, load_agent
        from algorithms.world_models.controller.linear import LinearController
        from algorithms.world_models.controller.cmaes import adapt_in_dream, save_controller
    elif algo != "world_theory_model":
        # A baseline: its memory comes from its own folder algorithms/<algo>/; the dream, the real environment and the
        # controller are World Models' (the baselines are compared on prediction, so these are only here for completeness).
        import importlib
        data = importlib.import_module("algorithms." + algo + ".data")
        baseline_common = importlib.import_module("algorithms." + algo + ".memory.common")
        from algorithms.world_models.vision.vae import load_vae, frames_to_tensor
        load_memory_model = baseline_common.load_memory_model
        save_memory_model = baseline_common.save_memory_model
        from algorithms.world_models.dream_env import DreamEnv
        from algorithms.world_models.real_env import evaluate_policy, load_agent
        from algorithms.world_models.controller.linear import LinearController
        from algorithms.world_models.controller.cmaes import adapt_in_dream, save_controller
    else:
        # World Theory Model: everything comes from algorithms/world_theory_model.
        from algorithms.world_theory_model import data
        from algorithms.world_theory_model.vision.vae import load_vae, frames_to_tensor
        from algorithms.world_theory_model.memory.wtm import load_memory_model, save_memory_model
        from algorithms.world_theory_model.dream_env import DreamEnv
        from algorithms.world_theory_model.real_env import evaluate_policy, load_agent
        from algorithms.world_theory_model.controller.linear import LinearController
        from algorithms.world_theory_model.controller.cmaes import adapt_in_dream, save_controller
    # Put everything in one dictionary.
    parts = {"log_message": data.log_message, "load_config": data.load_config, "save_config": data.save_config,
             "load_series": data.load_series, "pick_device": data.pick_device,
             "make_sequence_batch": data.make_sequence_batch, "load_vae": load_vae,
             "frames_to_tensor": frames_to_tensor, "load_memory_model": load_memory_model,
             "save_memory_model": save_memory_model, "DreamEnv": DreamEnv,
             "evaluate_policy": evaluate_policy,
             "load_agent": load_agent, "LinearController": LinearController, "adapt_in_dream": adapt_in_dream,
             "save_controller": save_controller}
    # Give it back.
    return parts


# What it does:
#   Loads the linear CMA-ES controller file.
# Inputs:
#   parts: the algorithm parts.   paths: dictionary with "vae", "memory", "policy".   device: torch.device.
# Returns:
#   agent: the linear controller (LinearController), on the device.
def load_controller(parts, paths, device):
    # A prediction-only run (--skip-returns, random exploration actions) needs no controller: without the file, None.
    if not os.path.exists(paths["policy"]):
        return None
    # real_env.load_agent knows both checkpoint formats; only the controller is needed here.
    vae, memory, agent = parts["load_agent"](paths, device)
    return agent


# What it does:
#   Says whether the controller is the linear CMA-ES one (no action sampling, adapted by CMA-ES in the dream).
# Inputs:
#   agent: the controller.   parts: the algorithm parts.
# Returns:
#   True for the linear controller.
def is_linear(agent, parts):
    return isinstance(agent, parts["LinearController"])


# What it does:
#   Adapts the memory model to the changed world with the chosen algorithm's own method.
# Inputs:
#   algo: string, the name of a folder in algorithms/.   base_model: the pre-change memory model (never changed).
#   data: dictionary with "batch", "state" and "count" (the transitions since the change).
#   configs: dictionary with "experiment" and "repair" (the WTM repair config, or None for World Models).
#   change_scale: tensor (32,), the typical one-step change of each latent mean.
#   previous: None, or the previous round's adapted model (both algorithms may continue from it).
# Returns:
#   adapted: the adapted memory model (a copy).   edits: list of dictionaries describing what was done.
def adapt_memory(algo, base_model, data, configs, change_scale, previous):
    # Check which algorithm is being adapted.
    if algo == "world_models":
        # World Models: fine-tune the MDN-RNN on the transitions since the change.
        from algorithms.world_models.memory.adapt import adapt
        adapted, edits = adapt(base_model, data, configs["experiment"]["phase2"], change_scale, previous)
    elif algo != "world_theory_model":
        # A baseline: fine-tune under World Models' rule (algorithms/<algo>/memory/adapt.py).
        import importlib
        adapt = importlib.import_module("algorithms." + algo + ".memory.adapt").adapt
        adapted, edits = adapt(base_model, data, configs["experiment"]["phase2"], change_scale, previous)
    else:
        # World Theory Model: repair the theory (settings, links, new rule, fine-tune).
        from algorithms.world_theory_model.memory.repair import repair_with_previous
        adapted, edits = repair_with_previous(base_model, data, configs["repair"], previous)
    # Give the adapted model and the edit log back.
    return adapted, edits


# What it does:
#   Measures the two held-out errors with the chosen algorithm's own function.
# Inputs:
#   algo: string, the name of a folder in algorithms/.   model: the memory model.   heldout_batch: batch of held-out changed-world episodes.
#   change_scale: tensor (32,), the typical one-step change of each latent mean (used by World Models).
#   rollout_config: the "heldout_rollout" config section.
# Returns:
#   errors: dictionary of floats: "state_error", "rollout_error", "native_error", "reward_error".
def measure_heldout(algo, model, heldout_batch, change_scale, rollout_config):
    # Check which algorithm is being measured.
    if algo == "world_models":
        # World Models: the fair rollout errors, plus the mixture mean's own error.
        from algorithms.world_models.memory.adapt import heldout_errors
        errors = heldout_errors(model, heldout_batch, change_scale, rollout_config)
    elif algo != "world_theory_model":
        # A baseline: the fair rollout errors, plus its own one-step error.
        import importlib
        heldout_errors = importlib.import_module("algorithms." + algo + ".memory.adapt").heldout_errors
        errors = heldout_errors(model, heldout_batch, change_scale, rollout_config)
    else:
        # World Theory Model: the fair rollout errors, plus the predicted change's own error.
        from algorithms.world_theory_model.memory.wtm import heldout_errors
        errors = heldout_errors(model, heldout_batch, rollout_config)
    # Give the errors back.
    return errors


# What it does:
#   Builds the exploration of the change episode: uniformly random actions (a numpy Generator), or, with
#   phase2.exploration_policy "official", the data-collection policy itself (algorithms/world_models/random_policy.py),
#   so that the transitions after the change come from the same distribution of driving as the training data.
# Inputs:
#   phase2_config: the "phase2" config section.   env_name: string, the task (its World Models config gives the sizes).
#   seed: integer.
# Returns:
#   a numpy Generator, or a RandomPolicyExplorer.
def make_exploration(phase2_config, env_name, seed):
    if phase2_config.get("exploration_policy", "uniform") == "official":
        from algorithms.world_models.data import load_config
        from algorithms.world_models.random_policy import RandomPolicyExplorer
        wm_config = load_config(os.path.join(PROJECT_ROOT, "configs", env_name, "world_models.yaml"))
        return RandomPolicyExplorer(wm_config, seed)
    return np.random.default_rng(seed)


# What it does:
#   Encodes the current real frame and stores its latents in the driver.
# Inputs:
#   driver: dictionary that holds the real episode (see start_real_episode).   parts: the algorithm parts.
#   observation: uint8 array (64, 64, 3), the current frame.
# Returns: nothing (driver["z"] and driver["mu"] are set, each a tensor of shape (1, 32)).
def encode_current_frame(driver, parts, observation):
    # Keep the raw frame too: the official exploration policy reads it.
    driver["observation"] = observation
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Scale the frame to [0, 1] and encode it. mu and logvar have shape (1, 32).
        images = parts["frames_to_tensor"](observation[np.newaxis])
        mu, logvar = driver["vae"].encode(images)
        # The agent sees a SAMPLED z, as in the official code. Shape (1, 32).
        z = driver["vae"].sample_z(mu, logvar)
    # Store the latents of the current frame.
    driver["z"] = z
    driver["mu"] = mu


# What it does:
#   Drives the real episode for some steps with the given memory model and policy.
# Inputs:
#   driver: dictionary that holds the real episode.   parts: the algorithm parts.
#   memory: the memory model used for acting (on the CPU).   agent: the policy (on the CPU).
#   num_steps: whole number of real steps to take.
#   buffer: None, or a dictionary of lists ("z", "mu", "action", "reward") that the transitions are added to.
#   exploration: None, or a numpy Generator: then the actions are drawn uniformly at random instead of coming from the controller.
# Returns: nothing (the driver and the buffer are updated in place).
def drive_real_steps(driver, parts, memory, agent, num_steps, buffer, exploration=None):
    # Take the requested number of real steps.
    for step_index in range(num_steps):
        # No training here, so no gradients are needed.
        with torch.no_grad():
            # The features the controller sees: [z, h]. Shape (1, 288).
            features = torch.cat([driver["z"], driver["state"][0]], dim=1)
            if exploration is not None:
                # Exploration: a uniformly random action, the same for both algorithms (fixed seeds).
                random_action = random_environment_action(exploration, driver["environment_config"], driver["observation"])
                action_tensor = torch.tensor([random_action], dtype=torch.float32)
            else:
                # The linear controller has no sampling: its action is its only action.
                action_tensor = agent.deterministic_env_action(features)
            # Update the memory with (z, action).
            next_state = memory.observe(driver["z"], action_tensor, driver["state"])
        # Step the real environment.
        action = action_tensor[0].numpy().astype(np.float32)
        observation, reward, terminated, truncated, info = driver["env"].step(action)
        # Record the transition if a buffer was given: the latents the agent saw, its action and the reward.
        if buffer is not None:
            buffer["z"].append(driver["z"])
            buffer["mu"].append(driver["mu"])
            buffer["action"].append(action_tensor)
            buffer["reward"].append(float(reward))
        # Move on: the new memory and the latents of the new frame.
        driver["state"] = next_state
        encode_current_frame(driver, parts, observation)


# What it does:
#   Starts the real episode: drives the warm-up in the normal world, then switches the world.
# Inputs:
#   parts: the algorithm parts.   paths: dictionary with the "vae", "memory" and "policy" checkpoint files.
#   change: string, the name of the change.   phase2_config: the "phase2" config section.
#   environment_config: the "environment" config section.   env_name: string, the name of a folder in envs/.
# Returns:
#   driver: dictionary with "env", "vae", "z", "mu" (latents of the current frame), "state" (the acting
#   memory) and "start_state" (the memory at the moment of the change).
def start_real_episode(parts, paths, change, phase2_config, environment_config, env_name):
    # The acting models live on the CPU (one frame at a time is fast enough there).
    cpu = torch.device("cpu")
    driver = {"vae": parts["load_vae"](paths["vae"], cpu), "environment_config": environment_config}
    base_memory = parts["load_memory_model"](paths["memory"], cpu)
    base_agent = load_controller(parts, paths, cpu)
    # The episode starts in the NORMAL world. full_episode=True: it never ends early.
    driver["env"] = gymnasium.make(environment_config["id_prefix"] + "-v0", full_episode=True)
    observation, info = driver["env"].reset(seed=phase2_config["episode_seed"])
    # The memory starts at zero; encode the first frame.
    driver["state"] = base_memory.initial_state(1)
    encode_current_frame(driver, parts, observation)
    # Warm-up: drive in the normal world with uniformly random actions from a fixed seed (nothing is recorded).
    # They are the same for every algorithm, so every algorithm meets the change in the same state and adapts on the
    # same frames. (Driving with each agent's own controller put the world in a different state for each.)
    warmup_actions = make_exploration(phase2_config, env_name, phase2_config["episode_seed"] + 2)
    drive_real_steps(driver, parts, base_memory, base_agent, phase2_config["warmup_steps"], None, warmup_actions)
    # THE CHANGE: switch the world of the running environment in place.
    apply_change_to_env = load_change_function(env_name)
    apply_change_to_env(driver["env"], change)
    # Remember the memory at the moment of the change: every adaptation replays the buffer from here.
    driver["start_state"] = driver["state"]
    # Give the driver back.
    return driver


# What it does:
#   Turns the buffer of real transitions into the data dictionary that adaptation uses.
# Inputs:
#   buffer: dictionary of lists with n transitions.   driver: the real-episode driver.   device: torch.device.
# Returns:
#   data: dictionary with "batch" ("z", "mu" (1, n + 1, 32), "action" (1, n + 1, 3), "reward",
#   "reward_mask" (1, n + 1)), "state" (memory at the first transition), "count" (n) and "total_count" (also n).
def build_adaptation_data(buffer, driver, device):
    # The number of transitions since the change.
    count = len(buffer["z"])
    # The latents of frames 0..n: the n recorded ones plus the current frame. Shape (1, n + 1, 32).
    z = torch.cat(buffer["z"] + [driver["z"]], dim=0).unsqueeze(0).to(device)
    mu = torch.cat(buffer["mu"] + [driver["mu"]], dim=0).unsqueeze(0).to(device)
    # The actions of frames 0..n-1, plus zeros for frame n (never used). Shape (1, n + 1, 3).
    action = torch.cat(buffer["action"] + [torch.zeros(1, driver["environment_config"]["action_size"])], dim=0).unsqueeze(0).to(device)
    # The rewards after each action, plus a zero for frame n (never used). Shape (1, n + 1).
    reward = torch.tensor(buffer["reward"] + [0.0], dtype=torch.float32).unsqueeze(0).to(device)
    # Every reward is usable. Shape (1, n + 1).
    reward_mask = torch.ones_like(reward)
    # The memory at the first transition, moved to the device.
    state = (driver["start_state"][0].to(device), driver["start_state"][1].to(device))
    # Pack everything.
    batch = {"z": z, "mu": mu, "action": action, "reward": reward, "reward_mask": reward_mask}
    data = {"batch": batch, "state": state, "count": count, "total_count": count}
    # Give the data back.
    return data


# What it does:
#   Builds the dream start states from the real states since the change: each frame's latent with the
#   memory the ADAPTED model has at that frame.
# Inputs:
#   model: the adapted memory model.   data: dictionary from build_adaptation_data.
# Returns:
#   starts: dictionary with "z" (n + 1, 32), "h" (n + 1, 256), "c" (n + 1, 256).
#   state: pair (h, c), the memory the adapted model has at the last frame (the agent's acting memory).
def build_dream_starts(model, data):
    # Lists for the start latents and memories.
    z_list = []
    h_list = []
    c_list = []
    # Begin at the memory of the first transition.
    state = data["state"]
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Go through frames 0..n.
        for frame_index in range(data["count"] + 1):
            # This frame's latent and the memory before it are one start state.
            z = data["batch"]["z"][:, frame_index]
            z_list.append(z)
            h_list.append(state[0])
            c_list.append(state[1])
            # Roll the memory forward with the real action (not needed after the last frame).
            if frame_index < data["count"]:
                state = model.observe(z, data["batch"]["action"][:, frame_index], state)
    # Stack the start states. The final memory is the agent's acting memory after the buffer.
    starts = {"z": torch.cat(z_list, dim=0), "h": torch.cat(h_list, dim=0), "c": torch.cat(c_list, dim=0)}
    # Give the starts and the memory after the last transition back.
    return starts, state


# What it does:
#   Adapts the pre-change controller inside the adapted dream (no real data is used):
#   CMA-ES in the dream for the linear controller. Saves the result as policy.pt in the round folder.
# Inputs:
#   parts: the algorithm parts.   adapted: the adapted memory model.   starts: dream start states.
#   paths: dictionary with the pre-change checkpoint files.   experiment_config: dictionary.   device: torch.device.
#   round_dir: string, the round's output folder.   seed: integer.
# Returns:
#   agent: the adapted controller (on the device).
def finetune_policy(parts, adapted, starts, paths, experiment_config, device, round_dir, seed):
    # Every round starts from the pre-change controller.
    agent = load_controller(parts, paths, device)
    if is_linear(agent, parts):
        # The linear controller: CMA-ES inside the adapted dream, same budget for both algorithms.
        config = experiment_config["phase2"]["dream_cmaes"]
        dream_env = parts["DreamEnv"](adapted, starts, config["rollouts_per_candidate"], config["horizon"])
        start_parameters = torch.load(paths["policy"], map_location="cpu")["parameters"].cpu().numpy()
        best_parameters, best_fitness = parts["adapt_in_dream"](adapted, dream_env, start_parameters, config, seed,
                                                                parts["log_message"], agent.action_mapping)
        agent.set_parameters_from_vector(best_parameters)
        # Save it in the linear-controller format (policy.pt in the round folder).
        parts["save_controller"](best_parameters, best_fitness, round_dir, "policy", agent.input_size, agent.action_size,
                                 agent.action_mapping)
        return agent
    # Only the linear controller is used.
    raise ValueError("not a linear controller: " + paths["policy"])


# What it does:
#   Says whether an adaptation changed the memory model at all.
# Inputs:
#   edits: list of dictionaries from adapt_memory.
# Returns:
#   True if at least one real edit was kept, False if the model is the pre-change model.
def model_was_changed(edits):
    # Go through the edits.
    for edit in edits:
        # "no_fine_tune" (World Models) is a note that nothing was done, not an edit. ("continue_previous" is an
        # edit: the model is the previous round's adapted model.)
        if edit["type"] != "no_fine_tune":
            return True
    # No real edit: the model is unchanged.
    return False


# What it does:
#   Turns the edit log into one short text for the CSV (no commas inside).
# Inputs:
#   edits: list of dictionaries.
# Returns:
#   text: string, for example "relink:dim1->rule2;relink:dim2->rule1".
def describe_edits(edits):
    # A list of short texts, one per edit.
    pieces = []
    for edit in edits:
        # Start with the type of the edit.
        piece = str(edit["type"])
        # Add the action dimension and the rule if the edit has them (WTM edits).
        if "action_dimension" in edit:
            piece = piece + ":dim" + str(edit["action_dimension"]) + "->rule" + str(edit["rule"])
        # Add the learning rate if the edit has one (World Models fine-tuning).
        if "learning_rate" in edit:
            piece = piece + ":lr" + str(edit["learning_rate"])
        pieces.append(piece)
    # Join the pieces with semicolons. A knob edit's rule holds a list of numbers ("gain all [0.5, 0.5]"): its commas
    # become slashes, so the text stays one CSV column.
    return ";".join(pieces).replace(", ", "/").replace(",", "/")


# What it does:
#   Runs one round: adapt the memory, fine-tune the policy, save both, measure errors and real return.
# Inputs:
#   context: dictionary with everything that stays the same over the rounds ("args", "parts", "configs",
#   "device", "paths", "base_model", "heldout_batch", "change_scale", "phase2_dir").
#   data: dictionary from build_adaptation_data (the transitions since the change).
# Returns:
#   result: dictionary with the CSV values of this round, plus "memory" and "agent" (CPU copies for acting)
#   and "state" (the acting memory after the buffer, on the CPU).
def run_round(context, data):
    # Shorter names.
    parts = context["parts"]
    args = context["args"]
    experiment_config = context["configs"]["experiment"]
    start_time = time.time()
    # The World Theory Model's repair also gets the training-world episodes its edits are checked against (None when
    # the repair config does not ask for them).
    if args.algo == "world_theory_model":
        data["normal"] = context["normal_batch"]
    # 1. Adapt the memory model (from the pre-change model or from the previous round's model, whichever is better).
    adapted, edits = adapt_memory(args.algo, context["base_model"], data, context["configs"], context["change_scale"],
                                  context["previous_model"])
    context["previous_model"] = adapted
    # The dream starts and the acting memory under the adapted model.
    starts, acting_state = build_dream_starts(adapted, data)
    # 2. Fine-tune the policy in the adapted dream. If the memory model did not change (nothing known yet at
    #    n = 0, or every edit rejected), there is nothing new to learn from: keep the pre-change policy.
    #    (With the config flag off, the policy is fine-tuned in every round with n > 0 anyway.)
    phase2_config = experiment_config["phase2"]
    changed = model_was_changed(edits)
    # This round's output folder.
    round_dir = os.path.join(context["phase2_dir"], "round_" + str(data["total_count"]))
    os.makedirs(round_dir, exist_ok=True)
    round_paths = {"vae": context["paths"]["vae"], "memory": os.path.join(round_dir, "memory.pt"),
                   "policy": os.path.join(round_dir, "policy.pt")}
    if data["count"] == 0 or (phase2_config["skip_controller_if_model_unchanged"] and not changed) or not phase2_config["adapt_controller"]:
        # Keep the pre-change controller (copied into the round folder for the evaluation workers).
        agent = load_controller(parts, context["paths"], context["device"])
        if agent is not None:
            shutil.copy(context["paths"]["policy"], round_paths["policy"])
        policy_was_finetuned = False
    else:
        agent = finetune_policy(parts, adapted, starts, context["paths"], experiment_config, context["device"],
                                round_dir, args.seed)
        policy_was_finetuned = True
    # Save this round's memory model, so the evaluation workers can load it.
    parts["save_memory_model"](adapted, round_paths["memory"])
    # 3a. Held-out prediction errors in the changed world (the same fixed set for both algorithms).
    errors = measure_heldout(args.algo, adapted, context["heldout_batch"], context["change_scale"],
                             phase2_config["heldout_rollout"])
    # 3b. Real return in the changed world, with fixed evaluation seeds. If neither the model nor the policy
    #     changed, the agent is the same as in the last unchanged round, so that evaluation is reused.
    #     (The controller reads h from the memory model, so a changed model must be evaluated again even when
    #     the controller itself is kept: with adapt_controller false this is the whole point of Figure 2.)
    if args.skip_returns:
        # Prediction-only experiments: no real evaluation episodes (the return is written as "nan").
        returns = [float("nan")]
    elif not policy_was_finetuned and not changed and context["unchanged_returns"] is not None:
        returns = context["unchanged_returns"]
    else:
        seeds = []
        for episode_index in range(phase2_config["eval_episodes"]):
            seeds.append(phase2_config["eval_seed_start"] + episode_index)
        returns = parts["evaluate_policy"](experiment_config["environment"]["id_prefix"] + "-" + args.change + "-v0", seeds, round_paths,
                                           phase2_config["eval_workers"], parts["log_message"])
        # Remember the evaluation of the unchanged agent (same memory, same controller) for later unchanged rounds.
        if not policy_was_finetuned and not changed:
            context["unchanged_returns"] = returns
    # Collect the results of this round.
    # The theory after repair, for the log: the links and the rounded settings (WTM only).
    theory = ""
    if hasattr(adapted, "link"):
        theory = "links" + str(adapted.link.tolist()).replace(",", "/").replace(" ", "") + " theta" + str(
            [round(float(x), 2) for x in adapted.theta.flatten().tolist()]).replace(",", "/").replace(" ", "")
    result = {"n": data["total_count"], "theory": theory, "heldout_state_error": errors["state_error"],
              "heldout_rollout_error": errors["rollout_error"], "heldout_native_error": errors["native_error"],
              "heldout_reward_error": errors["reward_error"], "return_mean": float(np.mean(returns)),
              "return_std": float(np.std(returns)), "edits": describe_edits(edits),
              "policy_finetuned": int(policy_was_finetuned), "wall_time_s": time.time() - start_time}
    # CPU copies of the adapted model and policy, and the acting memory, for the next real steps.
    result["memory"] = copy.deepcopy(adapted).to(torch.device("cpu"))
    result["agent"] = None
    if agent is not None:
        result["agent"] = copy.deepcopy(agent).to(torch.device("cpu"))
    result["state"] = (acting_state[0].cpu(), acting_state[1].cpu())
    # Give the result back.
    return result


# What it does:
#   Collects whole real episodes in the altered world with random actions (the same for every algorithm) and cuts them
#   into short segments, so that adapting to thousands of transitions stays fast.
# Inputs:
#   context: dictionary (see run_round).   driver: the real-episode driver.   exploration: a numpy Generator.
#   episodes: list of earlier episodes (dictionaries "z", "mu", "action", "reward"); new ones are added to it.
#   num_episodes: integer, how many episodes the list must hold afterwards.
# Returns: nothing.
def collect_whole_episodes(context, driver, exploration, episodes, num_episodes):
    phase2_config = context["configs"]["experiment"]["phase2"]
    environment_config = context["configs"]["experiment"]["environment"]
    # The altered world from the first frame on.
    env = gymnasium.make(environment_config["id_prefix"] + "-" + context["args"].change + "-v0", full_episode=True)
    while len(episodes) < num_episodes:
        episode = {"z": [], "mu": [], "action": [], "reward": []}
        # Every episode has its own fixed seed, after the one of the first real episode.
        observation, info = env.reset(seed=phase2_config["episode_seed"] + 1 + len(episodes))
        # A new random controller per episode, as the data collection does.
        if hasattr(exploration, "reseed"):
            exploration.reseed(phase2_config["episode_seed"] + 1 + len(episodes))
        encode_current_frame(driver, context["parts"], observation)
        finished = False
        while not finished:
            # A random action, as in the first rounds.
            action = random_environment_action(exploration, environment_config, driver["observation"])
            action_tensor = torch.tensor([action], dtype=torch.float32)
            episode["z"].append(driver["z"])
            episode["mu"].append(driver["mu"])
            episode["action"].append(action_tensor)
            observation, reward, terminated, truncated, info = env.step(action_tensor[0].numpy())
            episode["reward"].append(float(reward))
            encode_current_frame(driver, context["parts"], observation)
            finished = terminated or truncated
        # The frame after the last action, so the last transition has a next frame.
        episode["z"].append(driver["z"])
        episode["mu"].append(driver["mu"])
        episode["action"].append(torch.zeros(1, environment_config["action_size"]))
        episode["reward"].append(0.0)
        episodes.append(episode)
    env.close()


# What it does:
#   Turns whole episodes into the data dictionary that adaptation uses: one row per segment, each with the memory the
#   pre-change model has at the start of the segment.
# Inputs:
#   context: dictionary (see run_round).   episodes: list from collect_whole_episodes.
# Returns:
#   data: dictionary with "batch" (segments, length + 1, ...), "state" (one memory per segment) and "count" (the length
#   of a segment), and "total_count" (all transitions).
def build_episode_data(context, episodes):
    device = context["device"]
    model = context["base_model"]
    length = context["configs"]["experiment"]["phase2"]["episode_segment_length"]
    # Lists of the segments' tensors and start memories.
    lists = {"z": [], "mu": [], "action": [], "reward": []}
    h_list = []
    c_list = []
    total_count = 0
    for episode in episodes:
        # The whole episode, each with a leading batch dimension of 1.
        z = torch.cat(episode["z"], dim=0).unsqueeze(0).to(device)
        mu = torch.cat(episode["mu"], dim=0).unsqueeze(0).to(device)
        action = torch.cat(episode["action"], dim=0).unsqueeze(0).to(device)
        reward = torch.tensor(episode["reward"], dtype=torch.float32).unsqueeze(0).to(device)
        num_transitions = z.shape[1] - 1
        state = model.initial_state(1)
        with torch.no_grad():
            for start in range(0, num_transitions - length + 1, length):
                # Frames start .. start + length are one segment.
                lists["z"].append(z[:, start: start + length + 1])
                lists["mu"].append(mu[:, start: start + length + 1])
                lists["action"].append(action[:, start: start + length + 1])
                lists["reward"].append(reward[:, start: start + length + 1])
                h_list.append(state[0])
                c_list.append(state[1])
                total_count = total_count + length
                # The memory at the start of the next segment.
                state = model.sequence_final_state(z[:, start: start + length], action[:, start: start + length], state)
    batch = {}
    for key in lists:
        batch[key] = torch.cat(lists[key], dim=0)
    batch["reward_mask"] = torch.ones_like(batch["reward"])
    state = (torch.cat(h_list, dim=0), torch.cat(c_list, dim=0))
    return {"batch": batch, "state": state, "count": length, "total_count": total_count}


# What it does:
#   Loads everything that stays the same over the rounds.
# Inputs:
#   args: the parsed arguments.   parts: the algorithm parts.
# Returns:
#   context: dictionary (see run_round).
def build_context(args, parts):
    # Read the experiment config and work out the folders.
    experiment_config = parts["load_config"](os.path.join(PROJECT_ROOT, args.experiment_config))
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    shared_dir = os.path.join(experiment_dir, "shared", str(args.seed))
    run_name = args.algo
    if args.run_name is not None:
        run_name = args.run_name
    run_dir = os.path.join(experiment_dir, run_name, str(args.seed))
    # The WTM repair config; the optional flag puts the re-link edit first.
    repair_file = "world_theory_model.yaml"
    repair_path = os.path.join(PROJECT_ROOT, "configs", args.env, repair_file)
    if args.repair_config is not None:
        repair_path = os.path.join(PROJECT_ROOT, args.repair_config)
    repair_config = parts["load_config"](repair_path)["repair"]
    run_name = args.change
    if args.relink_first:
        repair_config["edit_order"] = ["relink", "settings", "new_rule", "fine_tune"]
        run_name = args.change + "_relink_first"
    # The output folder of this run and the checkpoint files of the pre-change agent.
    phase2_dir = os.path.join(run_dir, "phase2", run_name)
    os.makedirs(phase2_dir, exist_ok=True)
    paths = {"vae": os.path.join(shared_dir, "vae.pt"), "memory": os.path.join(run_dir, "memory.pt"),
             "policy": os.path.join(run_dir, "policy.pt")}
    # Seed the random numbers and choose the device.
    torch.manual_seed(args.seed)
    device = parts["pick_device"](experiment_config["compute"])
    # The pre-change memory model on the device.
    base_model = parts["load_memory_model"](paths["memory"], device)
    # The fixed held-out set of this change (random policy, fixed seeds, the same for both algorithms).
    heldout_series = parts["load_series"](os.path.join(shared_dir, "series_heldout_" + args.change + ".npz"))
    # Building the model used up random numbers (differently for each algorithm): seed again, so the sampled
    # latents of the held-out batch are the same for every algorithm.
    torch.manual_seed(args.seed)
    heldout_batch = parts["make_sequence_batch"](heldout_series, np.arange(len(heldout_series["mu"])), device)
    # A repeat of the same run draws other random numbers from here on (sampled latents, fine-tuning batches), with the
    # same held-out set, world, warm-up and actions. Repeat 0 changes nothing.
    if args.repeat > 0:
        torch.manual_seed(args.seed + 1000 * args.repeat)
    # The typical one-step change of each latent mean, from the Phase 1 training episodes. Shape (32,).
    train_series = parts["load_series"](os.path.join(shared_dir, "series.npz"))
    train_mu = train_series["mu"][~train_series["is_heldout"]]
    change = train_mu[:, 1:, :] - train_mu[:, :-1, :]
    change_scale = torch.from_numpy((change.reshape(-1, change.shape[2]).std(axis=0) + 1e-6).astype(np.float32)).to(device)
    # Ours (WTM repair config normal_guard): a few training-world episodes (the first ones not held out in training) that
    # the repair checks every kept edit against, so an edit fitted on one track cannot make the theory absurd elsewhere.
    normal_batch = None
    if repair_config is not None and repair_config.get("normal_guard", False):
        normal_indices = np.nonzero(~train_series["is_heldout"])[0][: repair_config.get("normal_guard_episodes", 8)]
        normal_batch = parts["make_sequence_batch"](train_series, normal_indices, device)
    # Save the configs used by this run.
    configs = {"experiment": experiment_config, "repair": repair_config}
    parts["save_config"]({"seed": args.seed, "algo": args.algo, "change": args.change, "configs": configs},
                         os.path.join(phase2_dir, "adapt_config_used.yaml"))
    # Pack the context.
    context = {"args": args, "parts": parts, "configs": configs, "device": device, "paths": paths,
               "base_model": base_model, "heldout_batch": heldout_batch, "change_scale": change_scale,
               "normal_batch": normal_batch, "phase2_dir": phase2_dir, "unchanged_returns": None, "previous_model": None}
    # Give it back.
    return context


# What it does:
#   Writes one CSV row and prints the same numbers.
# Inputs:
#   csv_file: the open CSV file.   args: the parsed arguments.   result: dictionary from run_round.
#   log_message: the printing helper.
# Returns: nothing.
def write_result(csv_file, args, result, log_message):
    csv_file.write(args.algo + "," + args.change + "," + str(args.seed) + "," + str(result["n"]) + ","
                   + str(result["heldout_state_error"]) + "," + str(result["heldout_rollout_error"]) + ","
                   + str(result["heldout_native_error"]) + "," + str(result["heldout_reward_error"]) + ","
                   + str(result["return_mean"]) + "," + str(result["return_std"]) + "," + result["edits"] + ","
                   + str(result["policy_finetuned"]) + "," + result["theory"] + "," + str(round(result["wall_time_s"], 1)) + "\n")
    csv_file.flush()
    log_message("ROUND n=" + str(result["n"]) + " " + args.algo + " " + args.change + ": held-out 1-step error "
                + str(round(result["heldout_state_error"], 4)) + ", rollout error "
                + str(round(result["heldout_rollout_error"], 4)) + ", native error "
                + str(round(result["heldout_native_error"], 5)) + ", reward error "
                + str(round(result["heldout_reward_error"], 5)) + ", real return "
                + str(round(result["return_mean"], 1)) + " +- " + str(round(result["return_std"], 1))
                + ", edits [" + result["edits"] + "], " + str(round(result["wall_time_s"], 1)) + " s")


# What it does:
#   The main function: drive the real episode, and run one round at each n of the config.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    # Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Phase 2: adapt to a changed world in rounds.")
    parser.add_argument("--algo", choices=["world_models", "world_theory_model", "dreamer_style", "tdmpc2_style", "rim_style",
                                           "dreamerv3_official", "tdmpc2_official"], required=True)
    parser.add_argument("--change", required=True)
    # The environment: its configs are in configs/<environment>/ and its results in runs/<environment>/.
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"], default="carracing")
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--seed", type=int, default=0)
    # Repeat number, to measure how much the result moves with the random numbers alone (use another --run-name too).
    parser.add_argument("--repeat", type=int, default=0)
    # WTM only: try the re-link edit before the settings edit.
    parser.add_argument("--relink-first", action="store_true")
    # WTM only: another World Theory Model config to take the repair section from (None = configs/<env>/world_theory_model.yaml).
    parser.add_argument("--repair-config", default=None)
    # Skip the real evaluation episodes of every round (for experiments that only compare predictions).
    parser.add_argument("--skip-returns", action="store_true")
    # The run folder name under runs/<experiment>/ (default: the algorithm name).
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = "configs/" + args.env + "/experiment.yaml"
    # Get the chosen algorithm's functions and everything that stays the same over the rounds.
    parts = load_algorithm_parts(args.algo)
    log_message = parts["log_message"]
    context = build_context(args, parts)
    phase2_config = context["configs"]["experiment"]["phase2"]
    # Start the real episode: warm-up in the normal world, then the change.
    driver = start_real_episode(parts, context["paths"], args.change, phase2_config,
                                context["configs"]["experiment"]["environment"], args.env)
    log_message("the world changed to " + args.change + " after " + str(phase2_config["warmup_steps"]) + " warm-up steps")
    # The buffer of real transitions since the change, and the CSV file.
    buffer = {"z": [], "mu": [], "action": [], "reward": []}
    csv_file = open(os.path.join(context["phase2_dir"], "adapt_results.csv"), "w")
    csv_file.write("algo,change,seed,n,heldout_state_error,heldout_rollout_error,heldout_native_error,"
                   + "heldout_reward_error,return_mean,return_std,edits,policy_finetuned,theory,wall_time_s\n")
    # The acting model and policy start as the pre-change ones (CPU copies).
    cpu = torch.device("cpu")
    acting_memory = parts["load_memory_model"](context["paths"]["memory"], cpu)
    acting_agent = load_controller(parts, context["paths"], cpu)
    # The random numbers of the exploration actions (fixed seed: the same actions for both algorithms).
    exploration = None
    if phase2_config["buffer_actions"] == "exploration":
        exploration = make_exploration(phase2_config, context["args"].env, phase2_config["episode_seed"] + 1)
    # Go through the rounds: n = 0, 1, 5, 20, 50, 100 real transitions since the change.
    for target_count in phase2_config["rounds"]:
        # Collect real transitions until the buffer holds n (exploration actions, or the agent's own controller).
        drive_real_steps(driver, parts, acting_memory, acting_agent, target_count - len(buffer["z"]), buffer, exploration)
        # Adapt, fine-tune the policy, and measure.
        data = build_adaptation_data(buffer, driver, context["device"])
        result = run_round(context, data)
        write_result(csv_file, args, result, log_message)
        # The agent now acts with the adapted model and policy; its memory is the replayed one.
        acting_memory = result["memory"]
        acting_agent = result["agent"]
        driver["state"] = result["state"]
    # The long rounds: whole episodes in the altered world. Their transitions do not include the short rounds' ones.
    episodes = []
    for num_episodes in phase2_config["episode_rounds"]:
        collect_whole_episodes(context, driver, exploration, episodes, num_episodes)
        result = run_round(context, build_episode_data(context, episodes))
        write_result(csv_file, args, result, log_message)
    # Close the CSV file and the environment.
    csv_file.close()
    driver["env"].close()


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
