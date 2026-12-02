# What this file is for:
#   The official World Models random policy: a random linear controller on top of a VAE and an MDN-RNN with tiny random
#   weights (the "random stdev" trick of the official code). The data was collected with it (scripts/01_collect.py),
#   and, for CarRacing, the fair test's matched episodes and the exploration after the change use it as well, so that
#   every stage of the experiment sees the same distribution of driving: with uniformly random pedals the car only
#   crawls, with this policy it drives.
# Which official file it ports:
#   WorldModelsExperiments/carracing/extract.py (the random policy of the data collection).
# Which scripts use it:
#   scripts/01_collect.py, scripts/07_adapt.py (exploration_policy: official), scripts/08_fair_test.py and
#   scripts/10_base_check.py (--matched-policy official).

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch

# The three parts of the policy.
from algorithms.world_models.vision.vae import ConvVAE, frames_to_tensor
from algorithms.world_models.memory.mdn_rnn import MDNRNN
from algorithms.world_models.controller.linear import LinearController


# What it does:
#   Builds one random policy: a random linear controller, and a VAE and an MDN-RNN with weights 10,000 times smaller
#   (official extract.py: the random stdev is drawn once per episode).
# Inputs:
#   wm_config: the World Models config (its "collect", "vae", "mdn_rnn" and "controller" sections).
#   random_generator: a numpy Generator (its state decides every weight).
# Returns:
#   vae: ConvVAE.   rnn: MDNRNN.   controller: LinearController.
def build_random_policy(wm_config, random_generator):
    stdev = random_generator.random() * wm_config["collect"]["random_stdev_max"]
    vae = ConvVAE(z_size=wm_config["vae"]["z_size"])
    rnn = MDNRNN(wm_config["mdn_rnn"])
    controller = LinearController(wm_config["controller"]["input_size"], wm_config["controller"]["action_size"],
                                  wm_config["controller"]["action_mapping"])
    controller.set_random_parameters(random_generator, stdev)
    stdev_after_division = stdev / 10000.0
    vae.set_random_parameters(random_generator, stdev_after_division)
    rnn.set_random_parameters(random_generator, stdev_after_division)
    return vae, rnn, controller


# What it does:
#   One action of the random policy from the current frame, and the policy's next memory.
# Inputs:
#   observation: uint8 array (64, 64, 3).   vae, rnn, controller: from build_random_policy.   state: the rnn's memory.
# Returns:
#   action: float32 array (action_size,).   next_state: the rnn's memory after this step.
def choose_action(observation, vae, rnn, controller, state):
    with torch.no_grad():
        images = frames_to_tensor(observation[np.newaxis])
        mu, logvar = vae.encode(images)
        z = vae.sample_z(mu, logvar)
        features = torch.cat([z, state[0]], dim=1)
        action_tensor = controller(features)
        action_tensor = torch.nan_to_num(action_tensor, nan=0.0, posinf=0.0, neginf=0.0)
        next_state = rnn.observe(z, action_tensor, state)
    action = action_tensor[0].numpy().astype(np.float32)
    return action, next_state


# What it does:
#   The random policy as an object that keeps its own memory: built for one seed, it gives one action per frame.
#   scripts/07_adapt.py uses it as the exploration policy after the change (one per episode).
class RandomPolicyExplorer:
    # Inputs: wm_config: the World Models config.   seed: integer (one policy per seed).
    def __init__(self, wm_config, seed):
        self.wm_config = wm_config
        self.reseed(seed)

    # What it does:
    #   Builds a new random policy from the seed and starts its memory from zero (a new episode).
    # Inputs: seed: integer.   Returns: nothing.
    def reseed(self, seed):
        random_generator = np.random.default_rng(seed)
        self.vae, self.rnn, self.controller = build_random_policy(self.wm_config, random_generator)
        self.state = self.rnn.initial_state(1)

    # What it does:
    #   The policy's action for the current frame; its memory moves on.
    # Inputs: observation: uint8 array (64, 64, 3).   Returns: float32 array (action_size,).
    def action(self, observation):
        chosen, self.state = choose_action(observation, self.vae, self.rnn, self.controller, self.state)
        return chosen
