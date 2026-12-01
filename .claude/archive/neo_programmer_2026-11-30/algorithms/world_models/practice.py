# What this file is for:
#   Practice puzzles: made-up broken worlds built from the NORMAL training data, by changing the recorded motor
#   commands so that they no longer match the motion they caused. Both agents practise on exactly these puzzles
#   (World Models trains its network on them; the World Theory Model trains its theory programmer on them), before
#   either sees a real broken world. Four kinds, each on some motors:
#     - crossed wires: two command columns swapped (command i really drove motor j);
#     - dead motor: a command replaced by new random commands (it drove nothing that is seen);
#     - weak motor: a command divided by k in [weak_min, weak_max] (the motor delivered only k times the command);
#     - reversed motor: a command's sign flipped (the motor pushed the other way).
#   The settings are in the "practice" section of configs/<environment>/experiment.yaml, the same for both agents.
#   algorithms/world_theory_model/memory/practice.py is an exact copy (the two algorithm folders share no code).
# Which official file it ports:
#   None.
# Which scripts use it:
#   scripts/04_train_memory.py --practice (World Models) and algorithms/*/memory/programmer.py (World Theory Model).

# numpy makes the random choices; torch holds the commands.
import numpy as np
import torch


# What it does:
#   Turns the recorded commands of one stretch into a practice puzzle.
# Inputs:
#   action: tensor (length, m), the recorded commands.   rng: numpy Generator.   config: the "practice" section.
# Returns:
#   new_action: tensor (length, m), the puzzle's commands.
#   links: list of m whole numbers: the rule each command follows (its motor's number), or m for "no rule" (a dead
#   command, or a reversed one: no rule of the normal world explains it).
#   kept_strength: True if no command was weakened or reversed (so the normal settings still hold).
def make_puzzle(action, rng, config):
    m = action.shape[1]
    length = action.shape[0]
    new_action = action.clone()
    links = list(range(m))
    kept_strength = True
    # Crossed wires: one or more disjoint pairs of command columns swapped.
    if rng.random() < config["cross_probability"]:
        order = list(rng.permutation(m))
        num_pairs = int(rng.integers(1, m // 2 + 1))
        permutation = list(range(m))
        for pair in range(num_pairs):
            first = order[2 * pair]
            second = order[2 * pair + 1]
            permutation[first] = second
            permutation[second] = first
        new_action = new_action[:, permutation]
        links = list(permutation)
    # The other kinds each pick some commands (1 to m of them).
    for kind in ["dead", "weak", "flip"]:
        if rng.random() >= config[kind + "_probability"]:
            continue
        count = int(rng.integers(1, m + 1))
        chosen = rng.choice(m, size=count, replace=False)
        for column in chosen:
            column = int(column)
            if kind == "dead":
                random_commands = rng.uniform(-1.0, 1.0, size=length).astype(np.float32)
                new_action[:, column] = torch.from_numpy(random_commands).to(action.device)
                links[column] = m
            elif kind == "weak":
                strength = float(rng.uniform(config["weak_min"], config["weak_max"]))
                new_action[:, column] = new_action[:, column] / strength
                kept_strength = False
            else:
                new_action[:, column] = -new_action[:, column]
                links[column] = m
                kept_strength = False
    return new_action, links, kept_strength
