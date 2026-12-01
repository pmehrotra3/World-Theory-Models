# What this file is for:
#   Unit tests of the theory programmer (stage 4): it trains for a few steps on made-up training episodes, its
#   proposal is a valid theory, the repair runs with it as one more start, sampled proposals, links given as weights,
#   and the joint training with state grounding (both algorithms).
# Which official file it ports:
#   None (it checks algorithms/world_theory_model/memory/programmer.py).
# Which scripts use it:
#   Run it directly: python tests/test_wtm_programmer.py   (it also works with pytest).

# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "tests").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works from any folder.
sys.path.insert(0, PROJECT_ROOT)

# numpy makes the made-up episodes; torch is PyTorch.
import numpy as np
import torch

# The config reader, the programmer, the repair and the test helpers.
from algorithms.world_theory_model.data import load_config
from algorithms.world_theory_model.memory.programmer import train_programmer, propose_theory
from algorithms.world_theory_model.memory.repair import repair_with_previous
from tests.test_wtm_repair import build_strong_model, make_data_from_model


# What it does:
#   Prints nothing (the programmer's progress lines are not needed here).
# Inputs:
#   message: string.
# Returns: nothing.
def quiet(message):
    return None


# What it does:
#   Checks training, the proposal and the repair with the programmer.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_programmer_trains_and_proposes():
    model = build_strong_model()
    num_episodes = model.theta_per_episode.shape[0]
    # Made-up training episodes: random latent means and actions, 40 frames each.
    random_generator = np.random.default_rng(0)
    series = {"mu": random_generator.normal(size=(num_episodes, 40, 32)).astype(np.float32),
              "action": random_generator.uniform(-1.0, 1.0, size=(num_episodes, 40, 3)).astype(np.float32)}
    config = {"hidden_size": 16, "window_min": 2, "window_max": 10, "batch_size": 8, "num_steps": 3,
              "learning_rate": 0.001, "theta_weight": 1.0, "log_every": 1, "seed": 0}
    practice_config = load_config(os.path.join(PROJECT_ROOT, "configs", "cheetah_run", "experiment.yaml"))["practice"]
    programmer = train_programmer(model, series, np.arange(num_episodes), config, practice_config, torch.device("cpu"),
                                  quiet)
    # The proposal: every link is a rule of the model or -1 (no rule), and the settings table keeps its shape.
    data = make_data_from_model(model, torch.tensor([0, 2, 1]), 20)
    proposed, edits = propose_theory(model, data, programmer)
    for link in proposed.link.tolist():
        assert link == -1 or 0 <= link < model.action_size
    assert proposed.theta.shape == model.theta.shape
    assert edits[0]["type"] == "programmer"
    # The repair runs with the programmer as one more start and gives a model back.
    repair_config = load_config(os.path.join(PROJECT_ROOT, "configs", "carracing", "world_theory_model.yaml"))["repair"]
    repaired, repair_edits = repair_with_previous(model, data, repair_config, None, programmer)
    assert repaired.link.shape == model.link.shape
    # NEO's use: below programmer_trust_below transitions the programmer's theory is the answer, as it is.
    trusting = dict(repair_config)
    trusting["programmer_trust_below"] = 30
    trusted, trusted_edits = repair_with_previous(model, data, trusting, None, programmer)
    assert trusted_edits[0]["type"] == "programmer" and len(trusted_edits) == 1
    assert torch.equal(trusted.link, proposed.link)


# What it does:
#   Checks the practice puzzles: crossed wires give exactly the swap as links, reversed commands are "no rule",
#   and the World Models copy of the puzzle code makes the same puzzles.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_practice_puzzles():
    from algorithms.world_theory_model.memory.practice import make_puzzle
    from algorithms.world_models.memory.practice import make_puzzle as make_puzzle_world_models
    action = torch.rand(30, 6) * 2.0 - 1.0
    only_cross = {"cross_probability": 1.0, "dead_probability": 0.0, "weak_probability": 0.0, "flip_probability": 0.0,
                  "weak_min": 0.2, "weak_max": 0.5}
    new_action, links, kept_strength = make_puzzle(action, np.random.default_rng(3), only_cross)
    assert kept_strength
    for column in range(6):
        # Column i of the puzzle is the recorded command of motor links[i].
        assert torch.equal(new_action[:, column], action[:, links[column]])
    only_flip = dict(only_cross)
    only_flip["cross_probability"] = 0.0
    only_flip["flip_probability"] = 1.0
    new_action, links, kept_strength = make_puzzle(action, np.random.default_rng(4), only_flip)
    assert not kept_strength
    for column in range(6):
        if links[column] == 6:
            assert torch.equal(new_action[:, column], -action[:, column])
        else:
            assert torch.equal(new_action[:, column], action[:, column])
    both = {"cross_probability": 0.4, "dead_probability": 0.3, "weak_probability": 0.3, "flip_probability": 0.3,
            "weak_min": 0.2, "weak_max": 0.5}
    first = make_puzzle(action, np.random.default_rng(5), both)
    second = make_puzzle_world_models(action, np.random.default_rng(5), both)
    assert torch.equal(first[0], second[0]) and first[1] == second[1]


# What it does:
#   Checks sample and choose (NEO-S): at most num_keep proposals, each a valid theory, the first the best on the data.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_sampled_proposals():
    from algorithms.world_theory_model.memory.programmer import TheoryProgrammer, propose_theories
    from algorithms.world_theory_model.memory.repair import measure_error
    model = build_strong_model()
    programmer = TheoryProgrammer(model.z_size, model.action_size, model.num_slots, model.theta_size, 16)
    data = make_data_from_model(model, torch.tensor([0, 2, 1]), 20)
    proposals = propose_theories(model, data, programmer, 32, 3, np.random.default_rng(0))
    assert 1 <= len(proposals) <= 3
    errors = []
    for proposed, edits in proposals:
        assert edits[0]["type"] == "programmer"
        for link in proposed.link.tolist():
            assert link == -1 or 0 <= link < model.action_size
        errors.append(measure_error(proposed, data))
    for index in range(1, len(errors)):
        assert errors[index - 1] <= errors[index]


# What it does:
#   Checks that links given as one-hot weights per row predict exactly what the whole-number links predict.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_weight_links_match_number_links():
    model = build_strong_model()
    link = torch.tensor([2, -1, 0])
    z = torch.randn(4, 6, 32)
    action = torch.rand(4, 6, 3)
    weights = torch.zeros(4, 3, model.num_slots)
    weights[:, 0, 2] = 1.0
    weights[:, 2, 0] = 1.0
    with torch.no_grad():
        by_number, unused_h, unused_s = model.run_sequence(z, action, model.initial_state(4), link=link)
        by_weight, unused_h, unused_s = model.run_sequence(z, action, model.initial_state(4), link=weights)
    assert torch.allclose(by_number, by_weight, atol=1e-5)


# What it does:
#   Checks that a few joint training steps (with grounding) run, give finite losses and change the model and the
#   programmer, and that World Models' sequence loss with grounding runs.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_joint_training_and_grounding():
    from algorithms.world_theory_model.memory.programmer import TheoryProgrammer
    from algorithms.world_theory_model.memory.joint import train_jointly
    from algorithms.world_theory_model.data import make_sequence_batch
    from algorithms.world_theory_model.vision.vae import ConvVAE
    model = build_strong_model()
    num_episodes = model.theta_per_episode.shape[0]
    random_generator = np.random.default_rng(1)
    series = {"mu": random_generator.normal(size=(num_episodes, 40, 32)).astype(np.float32),
              "logvar": np.full((num_episodes, 40, 32), -4.0, dtype=np.float32),
              "action": random_generator.uniform(-1.0, 1.0, size=(num_episodes, 40, 3)).astype(np.float32),
              "reward": np.zeros((num_episodes, 40), dtype=np.float32),
              "terminated": np.zeros((num_episodes, 40), dtype=bool)}
    practice_series = {"mu": series["mu"][:2].copy(), "action": series["action"][:2].copy()}
    programmer = TheoryProgrammer(model.z_size, model.action_size, model.num_slots, model.theta_size, 16)
    model.grounding = {"vae": ConvVAE(z_size=32), "scale": model.change_scale, "frames": 8, "weight": 0.1}
    model_config = {"batch_size": 2, "learning_rate": 0.001, "grad_clip": 1.0}
    config = {"num_steps": 2, "window_batch_size": 4, "window_min": 2, "window_max": 10, "warm_up": 5,
              "gumbel_tau": 1.0, "theory_weight": 1.0, "link_weight": 1.0, "programmer_learning_rate": 0.001,
              "log_every": 1}
    practice_config = load_config(os.path.join(PROJECT_ROOT, "configs", "cheetah_run", "experiment.yaml"))["practice"]
    before_model = model.mixing_network[6].weight.clone()
    before_programmer = programmer.link_head[2].weight.clone()
    train_jointly(model, programmer, series, np.arange(num_episodes), practice_series, model_config, config,
                  practice_config, make_sequence_batch, np.random.default_rng(2), torch.device("cpu"), quiet)
    assert not torch.equal(before_model, model.mixing_network[6].weight)
    assert not torch.equal(before_programmer, programmer.link_head[2].weight)
    # World Models with the same grounding loss.
    from algorithms.world_models.memory.mdn_rnn import MDNRNN
    from algorithms.world_models.data import load_config as load_wm_config
    wm_config = load_wm_config(os.path.join(PROJECT_ROOT, "configs", "carracing", "world_models.yaml"))["mdn_rnn"]
    world_models = MDNRNN(wm_config)
    world_models.grounding = {"vae": ConvVAE(z_size=32), "scale": model.change_scale, "frames": 8, "weight": 0.1}
    batch = make_sequence_batch(series, np.arange(2), torch.device("cpu"))
    losses = world_models.sequence_loss(batch)
    assert torch.isfinite(losses["grounding_loss"]) and torch.isfinite(losses["loss"])


# Run the tests when this file is run directly.
if __name__ == "__main__":
    test_practice_puzzles()
    test_programmer_trains_and_proposes()
    test_sampled_proposals()
    test_weight_links_match_number_links()
    test_joint_training_and_grounding()
    print("PASS")
