# What this file is for:
#   Stage 4 of .claude/EXPERIMENT_PLAN.md: the theory programmer. A small network reads a short window of real
#   transitions (latent mean, action, change of the latent mean) and proposes, in one pass, the theory that explains
#   them: which rule each action dimension follows (its link, or no rule) and the settings of the rules and of the
#   background. This is NEO's theory programmer (Learning to Theorize the World from Observation, Section 3.2), with the
#   real actions kept as inputs.
#
#   It is trained only on the TRAINING episodes, turned into practice puzzles (memory/practice.py: crossed, dead,
#   weak and reversed commands; World Models practises on the same puzzles), with two kinds of label:
#     - links: the rule each command follows (crossed wires: command i really drove motor j, so it follows rule j;
#       dead or reversed commands: "no rule", since no rule of the normal world explains them);
#     - settings: the per-episode settings the World Theory Model learned for that episode (theta_per_episode), used
#       only where no command was weakened or reversed.
#   No altered test world is ever used.
#
#   The repair uses its proposal as one more starting model; the held-out check decides whether it is kept.
# Which official file it ports:
#   None.
# Which scripts use it:
#   scripts/04_train_memory.py --train-programmer (training), algorithms/world_theory_model/memory/repair.py (use).

# copy makes full copies of models.
import copy
# numpy handles arrays of numbers and the random choices of the training examples.
import numpy as np
# torch is PyTorch: tensors, networks and optimizers.
import torch
# torch.nn holds the network layers.
import torch.nn as nn
# The practice puzzles (the same ones World Models practises on).
from algorithms.world_theory_model.memory.practice import make_puzzle


# What it is:
#   The theory programmer network.
class TheoryProgrammer(nn.Module):

    # What it does:
    #   Builds the network.
    # Inputs:
    #   z_size: whole number (32).   action_size: whole number m.   num_slots: rule slots of the World Theory Model.
    #   theta_size: numbers per setting.   hidden_size: units of the hidden layers.
    # Returns: nothing.
    def __init__(self, z_size, action_size, num_slots, theta_size, hidden_size):
        super().__init__()
        self.z_size = z_size
        self.action_size = action_size
        self.num_slots = num_slots
        self.theta_size = theta_size
        self.hidden_size = hidden_size
        # Each transition: latent mean (z_size), action (m), normalized change of the latent mean (z_size).
        input_size = 2 * z_size + action_size
        self.transition_network = nn.Sequential(nn.Linear(input_size, hidden_size), nn.SiLU(),
                                                nn.Linear(hidden_size, hidden_size), nn.SiLU())
        # From the summary of the window: for every action dimension, a score for each original rule and for "no rule".
        self.link_head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.SiLU(),
                                       nn.Linear(hidden_size, action_size * (action_size + 1)))
        # From the summary of the window: the settings of the m original rules and of the background.
        self.theta_head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.SiLU(),
                                        nn.Linear(hidden_size, (action_size + 1) * theta_size))

    # What it does:
    #   Reads windows of transitions and gives the link scores and the settings.
    # Inputs:
    #   features: tensor (batch, length, 2 * z_size + m).   mask: tensor (batch, length), 1 for real transitions.
    # Returns:
    #   link_scores: tensor (batch, m, m + 1); the last column is "no rule".
    #   theta: tensor (batch, m + 1, theta_size); the last row is the background.
    def forward(self, features, mask):
        encoded = self.transition_network(features)
        # The mean over the real transitions of each window.
        weights = mask.unsqueeze(-1)
        summary = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        link_scores = self.link_head(summary).reshape(-1, self.action_size, self.action_size + 1)
        theta = self.theta_head(summary).reshape(-1, self.action_size + 1, self.theta_size)
        return link_scores, theta


# What it does:
#   Turns a stretch of transitions into the programmer's input features.
# Inputs:
#   mu: tensor (length + 1, z_size), latent means.   action: tensor (length, m).   change_scale: tensor (z_size,).
# Returns:
#   A tensor (length, 2 * z_size + m).
def transition_features(mu, action, change_scale):
    change = (mu[1:] - mu[:-1]) / change_scale
    return torch.cat([mu[:-1], action, change], dim=-1)


# What it does:
#   Makes one training batch from the training episodes: random windows, each turned into a practice puzzle
#   (algorithms/world_theory_model/memory/practice.py, the same puzzles World Models practises on).
# Inputs:
#   series: dictionary of numpy arrays ("mu" (episodes, L, z), "action" (episodes, L, m)).   episodes: numpy array of
#   training episode numbers.   theta_per_episode: tensor (episodes, num_slots + 1, theta_size).
#   model: the World Theory Model (for its sizes and change_scale).   config: the "programmer" config section.
#   practice_config: the "practice" section of the experiment config.   rng: numpy Generator.   device: torch.device.
# Returns:
#   features (batch, window_max, ...), mask (batch, window_max), link_labels (batch, m), theta_labels (batch, m + 1, theta),
#   theta_weight (batch,): 1 where the normal settings still hold (no weakened or reversed command), else 0.
def make_batch(series, episodes, theta_per_episode, model, config, practice_config, rng, device):
    m = model.action_size
    window_max = config["window_max"]
    features = torch.zeros(config["batch_size"], window_max, 2 * model.z_size + m, device=device)
    mask = torch.zeros(config["batch_size"], window_max, device=device)
    link_labels = torch.zeros(config["batch_size"], m, dtype=torch.long, device=device)
    theta_labels = torch.zeros(config["batch_size"], m + 1, model.theta_size, device=device)
    theta_weight = torch.zeros(config["batch_size"], device=device)
    episode_length = series["mu"].shape[1]
    for row in range(config["batch_size"]):
        episode = int(rng.choice(episodes))
        length = int(rng.integers(config["window_min"], window_max + 1))
        start = int(rng.integers(0, episode_length - length - 1))
        mu = torch.from_numpy(series["mu"][episode, start: start + length + 1]).to(device)
        action = torch.from_numpy(series["action"][episode, start: start + length]).to(device)
        # The puzzle: changed commands and the rule each one follows (m = no rule).
        action, links, kept_strength = make_puzzle(action, rng, practice_config)
        features[row, :length] = transition_features(mu, action, model.change_scale)
        mask[row, :length] = 1.0
        link_labels[row] = torch.tensor(links, device=device)
        # The settings of the m rules and of the background, as the World Theory Model learned them for this episode.
        # They are only right if no command was weakened or reversed.
        theta_labels[row, :m] = theta_per_episode[episode, :m]
        theta_labels[row, m] = theta_per_episode[episode, model.num_slots]
        if kept_strength:
            theta_weight[row] = 1.0
    return features, mask, link_labels, theta_labels, theta_weight


# What it does:
#   Trains the theory programmer on the training episodes.
# Inputs:
#   model: the trained World Theory Model.   series: the training series.   train_episodes: numpy array.
#   config: the "programmer" config section.   practice_config: the "practice" section of the experiment config.
#   device: torch.device.   log_message: printing helper.
# Returns:
#   The trained TheoryProgrammer.
def train_programmer(model, series, train_episodes, config, practice_config, device, log_message):
    programmer = TheoryProgrammer(model.z_size, model.action_size, model.num_slots, model.theta_size,
                                  config["hidden_size"]).to(device)
    optimizer = torch.optim.Adam(programmer.parameters(), lr=config["learning_rate"])
    theta_per_episode = model.theta_per_episode.detach().to(device)
    rng = np.random.default_rng(config["seed"])
    for step in range(1, config["num_steps"] + 1):
        features, mask, link_labels, theta_labels, theta_weight = make_batch(series, train_episodes, theta_per_episode,
                                                                             model, config, practice_config, rng, device)
        link_scores, theta = programmer(features, mask)
        link_loss = nn.functional.cross_entropy(link_scores.reshape(-1, model.action_size + 1), link_labels.reshape(-1))
        # The settings loss only on windows whose normal settings still hold.
        squared = ((theta - theta_labels) ** 2).mean(dim=(1, 2))
        theta_loss = (squared * theta_weight).sum() / theta_weight.sum().clamp(min=1.0)
        loss = link_loss + config["theta_weight"] * theta_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % config["log_every"] == 0:
            correct = (link_scores.argmax(dim=-1) == link_labels).float().mean().item()
            log_message("programmer step " + str(step) + ": link loss " + str(round(link_loss.item(), 4))
                        + ", link accuracy " + str(round(correct, 3)) + ", setting loss " + str(round(theta_loss.item(), 5)))
    return programmer


# What it does:
#   Saves and loads a theory programmer.
# Inputs:
#   programmer: a TheoryProgrammer.   path: file path.   device: torch.device.
# Returns:
#   load_programmer gives the TheoryProgrammer back.
def save_programmer(programmer, path):
    torch.save({"state_dict": programmer.state_dict(), "z_size": programmer.z_size, "action_size": programmer.action_size,
                "num_slots": programmer.num_slots, "theta_size": programmer.theta_size,
                "hidden_size": programmer.hidden_size}, path)


def load_programmer(path, device):
    checkpoint = torch.load(path, map_location=device)
    programmer = TheoryProgrammer(checkpoint["z_size"], checkpoint["action_size"], checkpoint["num_slots"],
                                  checkpoint["theta_size"], checkpoint["hidden_size"])
    programmer.load_state_dict(checkpoint["state_dict"])
    programmer = programmer.to(device)
    programmer.eval()
    return programmer


# What it does:
#   Applies the programmer's proposal to a copy of the model: its links and the settings of the original rules and
#   of the background.
# Inputs:
#   model: the World Theory Model (pre-change).   data: the repair data ("batch" with "mu" (rows, n + 1, z) and
#   "action" (rows, n + 1, m), and "count").   programmer: a TheoryProgrammer.
# Returns:
#   proposed: the model with the proposed theory.   edits: a one-entry log describing it.
def propose_theory(model, data, programmer):
    link_scores, theta = read_window(model, data, programmer)
    choices = link_scores[0].argmax(dim=-1).tolist()
    return build_proposal(model, choices, theta)


# What it does:
#   Runs the programmer once on the repair data.
# Inputs:
#   model: the World Theory Model.   data: the repair data.   programmer: a TheoryProgrammer.
# Returns:
#   link_scores: tensor (1, m, m + 1).   theta: tensor (1, m + 1, theta_size).
def read_window(model, data, programmer):
    device = model.change_scale.device
    count = data["count"]
    rows = data["batch"]["mu"].shape[0]
    pieces = []
    for row in range(rows):
        pieces.append(transition_features(data["batch"]["mu"][row, : count + 1], data["batch"]["action"][row, :count],
                                          model.change_scale))
    features = torch.cat(pieces, dim=0).unsqueeze(0).to(device)
    mask = torch.ones(1, features.shape[1], device=device)
    with torch.no_grad():
        link_scores, theta = programmer.to(device)(features, mask)
    return link_scores, theta


# What it does:
#   Sample and choose (NEO-S, Learning to Theorize the World from Observation): draws many theories from the
#   programmer's link scores (each action dimension's rule drawn from its softmax), keeps the different ones, and gives
#   back the few that explain the given data best. The most likely theory (the argmax) is always one of the candidates.
# Inputs:
#   model: the World Theory Model (pre-change).   data: the data the theories are scored on (the fitting part only, so
#   the held-out part stays unseen).   programmer: a TheoryProgrammer.   num_samples: how many theories to draw.
#   num_keep: how many to give back.   rng: numpy Generator.
# Returns:
#   A list of [proposed model, edit log] pairs, best first (at most num_keep of them).
def propose_theories(model, data, programmer, num_samples, num_keep, rng):
    from algorithms.world_theory_model.memory.repair import measure_error
    link_scores, theta = read_window(model, data, programmer)
    probabilities = torch.softmax(link_scores[0], dim=-1).cpu().numpy().astype(np.float64)
    m = model.action_size
    # The argmax first, then the sampled ones; a theory already in the list is not added again.
    all_choices = [link_scores[0].argmax(dim=-1).tolist()]
    for sample in range(num_samples - 1):
        choices = []
        for dimension in range(m):
            row = probabilities[dimension] / probabilities[dimension].sum()
            choices.append(int(rng.choice(m + 1, p=row)))
        if choices not in all_choices:
            all_choices.append(choices)
    # Score every candidate on the given data.
    scored = []
    for choices in all_choices:
        proposed, edits = build_proposal(model, choices, theta)
        scored.append([measure_error(proposed, data), proposed, edits])
    # Sort by error (a simple selection sort keeps the code plain).
    kept = []
    while len(scored) > 0 and len(kept) < num_keep:
        best_index = 0
        for index in range(len(scored)):
            if scored[index][0] < scored[best_index][0]:
                best_index = index
        kept.append([scored[best_index][1], scored[best_index][2]])
        scored.pop(best_index)
    return kept


# What it does:
#   Builds the proposed model from chosen links and the programmer's settings.
# Inputs:
#   model: the World Theory Model.   choices: list of m whole numbers (m means "no rule").   theta: (1, m + 1, theta_size).
# Returns:
#   proposed: the model with the proposed theory.   edits: a one-entry log describing it.
def build_proposal(model, choices, theta):
    proposed = copy.deepcopy(model)
    m = model.action_size
    links = []
    for dimension in range(m):
        # Column m of the scores means "no rule".
        if choices[dimension] == m:
            links.append(-1)
        else:
            links.append(int(choices[dimension]))
    proposed.link = torch.tensor(links, dtype=proposed.link.dtype, device=proposed.link.device)
    new_theta = proposed.theta.clone()
    new_theta[:m] = theta[0, :m]
    new_theta[proposed.num_slots] = theta[0, m]
    proposed.theta = new_theta
    return proposed, [{"type": "programmer", "action_dimension": -1, "rule": "links" + str(links).replace(",", "/").replace(" ", "")}]
