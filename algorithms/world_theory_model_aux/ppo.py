# What this file is for:
#   PPO inside the dream: trains the policy and value function of algorithms/world_theory_model_aux/controller/
#   policy.py on imagined rollouts in the World Theory Model.
# NOTE: algorithms/world_models/ppo.py is a separate copy of this code. Each algorithm folder is
#   self-contained on purpose, so a change here must be repeated there by hand.
# Which official file it ports:
#   Adapted from CleanRL's ppo_continuous_action.py (https://github.com/vwxyzjn/cleanrl) to a batched dream.
#   Lines copied from it are marked "CleanRL:". Not part of the official World Models code.
# Which scripts use it:
#   scripts/05_train_controller.py, scripts/06_evaluate.py and scripts/07_adapt.py when run with --algo world_theory_model_aux.

# os renames files.
import os
# torch is PyTorch: tensors and automatic gradients.
import torch
# torch.nn holds the neural network layers.
import torch.nn as nn

# The policy and value networks of the World Theory Model agent.
from algorithms.world_theory_model_aux.controller.policy import ActorCritic


# What it does:
#   Runs the current policy in the dream for H steps and records everything PPO needs.
# Inputs:
#   agent: the ActorCritic.   dream_env: the DreamEnv (num_envs parallel dreams, horizon H).
# Returns:
#   rollout: dictionary of tensors with H steps and N dreams: "features" (H, N, 288),
#   "gaussian_actions" (H, N, 3), "log_probs", "rewards", "values" (H, N), and "last_value" (N,).
def collect_rollout(agent, dream_env):
    # Lists with one entry per step.
    features_list = []
    action_list = []
    log_prob_list = []
    reward_list = []
    value_list = []
    # Start new dreams from real start states. z is (N, 32), h is (N, 256).
    z, h = dream_env.reset()
    # CleanRL: for step in range(num_steps) — here num_steps is the dream horizon H.
    for step_index in range(dream_env.horizon):
        # The features [z, h] the policy sees, shape (N, 288). They are data, not part of the gradient.
        features = torch.cat([z, h], dim=1).detach()
        # CleanRL: choose actions without tracking gradients (the update re-computes them later).
        with torch.no_grad():
            gaussian_action, log_prob, entropy, value = agent.get_action_and_value(features)
            # The environment action (steer, gas, brake), shape (N, 3).
            env_action = agent.to_env_action(gaussian_action)
        # CleanRL: step the environment — here one step of the dream.
        z, h, reward, done = dream_env.step(env_action)
        # Keep everything of this step.
        features_list.append(features)
        action_list.append(gaussian_action)
        log_prob_list.append(log_prob)
        reward_list.append(reward)
        value_list.append(value)
    # CleanRL: bootstrap value — the value of the state after the last step. Shape (N,).
    with torch.no_grad():
        last_value = agent.get_value(torch.cat([z, h], dim=1))
    # Stack the steps along a new first axis.
    rollout = {"features": torch.stack(features_list), "gaussian_actions": torch.stack(action_list),
               "log_probs": torch.stack(log_prob_list), "rewards": torch.stack(reward_list),
               "values": torch.stack(value_list), "last_value": last_value}
    # Give the rollout back.
    return rollout


# What it does:
#   Computes the advantages with GAE and the returns the value function should predict.
#   The dreams never "terminate"; they are only cut off after H steps, so the value of the last state is
#   always used to continue the sum (bootstrap).
# Inputs:
#   rollout: dictionary from collect_rollout.   gamma: float, discount.   gae_lambda: float.
# Returns:
#   advantages: (H, N).   returns: (H, N).
def compute_advantages(rollout, gamma, gae_lambda):
    # The rewards and values of the rollout, shape (H, N).
    rewards = rollout["rewards"]
    values = rollout["values"]
    # The number of steps H.
    num_steps = rewards.shape[0]
    # CleanRL: advantages start at zero; lastgaelam carries the running sum backwards in time.
    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros_like(rollout["last_value"])
    # CleanRL: for t in reversed(range(num_steps)) — go backwards through the steps.
    for step_index in reversed(range(num_steps)):
        # The value of the next state: the bootstrap value at the last step, else the next step's value.
        if step_index == num_steps - 1:
            next_value = rollout["last_value"]
        else:
            next_value = values[step_index + 1]
        # CleanRL: delta = reward + gamma * next value - value.
        delta = rewards[step_index] + gamma * next_value - values[step_index]
        # CleanRL: advantage = delta + gamma * lambda * next advantage.
        last_advantage = delta + gamma * gae_lambda * last_advantage
        advantages[step_index] = last_advantage
    # CleanRL: returns = advantages + values.
    returns = advantages + values
    # Give both back.
    return advantages, returns


# What it does:
#   The PPO loss of one minibatch.
# Inputs:
#   agent: the ActorCritic.   batch: dictionary of flat tensors for this minibatch ("features",
#   "gaussian_actions", "log_probs", "advantages", "returns", "values").   ppo_config: the "ppo" config section.
# Returns:
#   loss: tensor with one number.   stats: dictionary of floats for the log.
def ppo_minibatch_loss(agent, batch, ppo_config):
    # CleanRL: re-compute log-probability, entropy and value of the OLD actions with the CURRENT policy.
    gaussian_action, new_log_prob, entropy, new_value = agent.get_action_and_value(batch["features"],
                                                                                   batch["gaussian_actions"])
    # CleanRL: ratio = exp(new log-prob - old log-prob).
    log_ratio = new_log_prob - batch["log_probs"]
    ratio = torch.exp(log_ratio)
    # CleanRL: normalize the advantages of the minibatch.
    advantages = batch["advantages"]
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    # CleanRL: the clipped policy loss.
    clip = ppo_config["clip_coefficient"]
    policy_loss_unclipped = -advantages * ratio
    policy_loss_clipped = -advantages * torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    policy_loss = torch.max(policy_loss_unclipped, policy_loss_clipped).mean()
    # CleanRL: the clipped value loss.
    value_loss_unclipped = (new_value - batch["returns"]) ** 2
    value_clipped = batch["values"] + torch.clamp(new_value - batch["values"], -clip, clip)
    value_loss_clipped = (value_clipped - batch["returns"]) ** 2
    value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()
    # CleanRL: the entropy bonus.
    entropy_loss = entropy.mean()
    # CleanRL: loss = policy loss - entropy coefficient * entropy + value coefficient * value loss.
    loss = policy_loss - ppo_config["entropy_coefficient"] * entropy_loss + ppo_config["value_coefficient"] * value_loss
    # CleanRL: approximate KL divergence between the old and the new policy (for the log only).
    approximate_kl = ((ratio - 1.0) - log_ratio).mean().item()
    # Collect the numbers for the log.
    stats = {"policy_loss": policy_loss.item(), "value_loss": value_loss.item(), "entropy": entropy_loss.item(),
             "approximate_kl": approximate_kl}
    # Give the loss and the numbers back.
    return loss, stats


# What it does:
#   One PPO update: several epochs of minibatch gradient steps on one rollout.
# Inputs:
#   agent, optimizer: the ActorCritic and its Adam optimizer.   rollout: dictionary from collect_rollout.
#   advantages, returns: (H, N) from compute_advantages.   ppo_config: the "ppo" config section.
# Returns:
#   stats: dictionary of floats from the last minibatch.
def ppo_update(agent, optimizer, rollout, advantages, returns, ppo_config):
    # CleanRL: flatten the batch — steps and dreams become rows.
    flat = {"features": rollout["features"].reshape(-1, rollout["features"].shape[2]),
            "gaussian_actions": rollout["gaussian_actions"].reshape(-1, rollout["gaussian_actions"].shape[2]),
            "log_probs": rollout["log_probs"].reshape(-1), "values": rollout["values"].reshape(-1),
            "advantages": advantages.reshape(-1), "returns": returns.reshape(-1)}
    # The number of rows and the size of one minibatch.
    batch_size = flat["log_probs"].shape[0]
    minibatch_size = batch_size // ppo_config["num_minibatches"]
    # The numbers of the last minibatch, for the log.
    stats = {}
    # CleanRL: for epoch in range(update_epochs).
    for epoch_index in range(ppo_config["update_epochs"]):
        # CleanRL: shuffle the rows.
        order = torch.randperm(batch_size, device=flat["log_probs"].device)
        # CleanRL: for start in range(0, batch_size, minibatch_size).
        for start in range(0, batch_size - minibatch_size + 1, minibatch_size):
            # The rows of this minibatch.
            rows = order[start: start + minibatch_size]
            # Take those rows from every tensor.
            minibatch = {}
            for key in flat:
                minibatch[key] = flat[key][rows]
            # Compute the PPO loss.
            loss, stats = ppo_minibatch_loss(agent, minibatch, ppo_config)
            # CleanRL: one gradient step with the gradient norm limited to max_grad_norm.
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), ppo_config["max_grad_norm"])
            optimizer.step()
    # Give the last numbers back.
    return stats


# What it does:
#   Trains the policy with PPO inside the dream for a budget of imagined steps.
# Inputs:
#   agent: the ActorCritic (on the device).   dream_env: the DreamEnv.   ppo_config: the "ppo" config section.
#   total_steps: integer, the budget of imagined steps.   log_message: the printing helper.
#   log_file: an open CSV file, or None.
# Returns: nothing (the agent is trained in place).
def train_ppo(agent, dream_env, ppo_config, total_steps, log_message, log_file):
    # CleanRL: Adam with eps = 1e-5.
    optimizer = torch.optim.Adam(agent.parameters(), lr=ppo_config["learning_rate"], eps=1e-5)
    # One iteration imagines num_envs * horizon steps.
    steps_per_iteration = dream_env.num_envs * dream_env.horizon
    # CleanRL: num_iterations = total_timesteps // batch_size (at least one).
    num_iterations = max(1, total_steps // steps_per_iteration)
    # Print about 20 progress lines over the whole training.
    log_every = max(1, num_iterations // 20)
    # CleanRL: for iteration in range(1, num_iterations + 1).
    for iteration in range(1, num_iterations + 1):
        # Imagine one rollout with the current policy.
        rollout = collect_rollout(agent, dream_env)
        # Compute advantages and returns.
        advantages, returns = compute_advantages(rollout, ppo_config["gamma"], ppo_config["gae_lambda"])
        # Update the policy and the value function.
        stats = ppo_update(agent, optimizer, rollout, advantages, returns, ppo_config)
        # The mean predicted reward per imagined step, and the mean absolute steering/gas/brake are useful to watch.
        mean_reward = rollout["rewards"].mean().item()
        # Write one line per iteration to the CSV log.
        if log_file is not None:
            log_file.write(str(iteration * steps_per_iteration) + "," + str(mean_reward) + "," + str(stats["policy_loss"])
                           + "," + str(stats["value_loss"]) + "," + str(stats["entropy"]) + ","
                           + str(stats["approximate_kl"]) + "\n")
            log_file.flush()
        # Print a progress line now and then (and for the last iteration).
        if iteration % log_every == 0 or iteration == num_iterations:
            log_message("ppo iteration " + str(iteration) + "/" + str(num_iterations) + " imagined steps "
                        + str(iteration * steps_per_iteration) + " mean dream reward/step " + str(round(mean_reward, 4))
                        + " value loss " + str(round(stats["value_loss"], 4)) + " entropy "
                        + str(round(stats["entropy"], 3)) + " kl " + str(round(stats["approximate_kl"], 5)))


# What it does:
#   Saves the policy with the sizes needed to rebuild it.
# Inputs:
#   agent: the ActorCritic.   path: string, the checkpoint file.
# Returns: nothing.
def save_policy(agent, path):
    # Collect the weights and the sizes in one dictionary.
    checkpoint = {"state_dict": agent.state_dict(), "feature_size": agent.feature_size,
                  "action_size": agent.action_size, "hidden_size": agent.hidden_size,
                  "action_mapping": agent.action_mapping}
    # Write to a temporary file first, then rename it, so a crash never leaves a half-written file.
    torch.save(checkpoint, path + ".tmp")
    os.replace(path + ".tmp", path)


# What it does:
#   Loads a policy saved by save_policy.
# Inputs:
#   path: string, the checkpoint file.   device: the torch.device to load onto.
# Returns:
#   agent: the ActorCritic with the saved weights, on the device.
def load_policy(path, device):
    # Read the checkpoint onto the device.
    checkpoint = torch.load(path, map_location=device)
    # Rebuild the networks with the saved sizes.
    # Checkpoints without the entry are CarRacing policies.
    action_mapping = "carracing"
    if "action_mapping" in checkpoint:
        action_mapping = checkpoint["action_mapping"]
    agent = ActorCritic(checkpoint["feature_size"], checkpoint["action_size"], checkpoint["hidden_size"], action_mapping)
    # Copy the saved weights into them.
    agent.load_state_dict(checkpoint["state_dict"])
    # Move the policy to the device and give it back.
    agent = agent.to(device)
    return agent
