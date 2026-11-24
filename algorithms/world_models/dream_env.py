# What this file is for:
#   (1) MemoryModel: the base class (interface) that the MDN-RNN follows. The World Theory Model follows
#       the same interface in its own copy, so the dream environment, PPO, the adapt loop and the metrics
#       work the same way for both algorithms.
#   (2) collect_start_states: real start states (latent + memory) for the dream.
#   (3) DreamEnv: the batched dream environment that runs the memory model + reward head.
# Which official file it ports:
#   The dream part is a batched port of WorldModelsExperiments/carracing/dream_env.py.
# Which scripts use it:
#   algorithms/world_models/memory/mdn_rnn.py (base class), algorithms/world_models/ppo.py,
#   scripts/05_train_controller.py and scripts/07_adapt.py when run with --algo wm.
# NOTE: algorithms/world_theory_model/dream_env.py is a separate copy of this file. Each algorithm folder is
#   self-contained on purpose (user decision), so a change here must be repeated there by hand.

# torch is PyTorch: tensors and automatic gradients.
import torch
# torch.nn holds nn.Module, the base class of every PyTorch model.
import torch.nn as nn


# What it is:
#   The interface of a memory model M. A memory model keeps a memory state (h, c) and predicts the
#   next latent vector (and the reward) from the current latent vector and the action.
class MemoryModel(nn.Module):

    # What it does:
    #   Gives the memory state at the start of an episode.
    # Inputs:
    #   batch_size: integer, the number of parallel episodes.
    # Returns:
    #   state: a pair (h, c), each a tensor of shape (batch, rnn_size).
    def initial_state(self, batch_size):
        # Each memory model must write its own version of this function.
        raise NotImplementedError("initial_state must be written by the memory model")

    # What it does:
    #   One step of the dream: predicts the next latent vector and the reward, and updates the memory.
    # Inputs:
    #   z: tensor of shape (batch, 32), the current latent vector.
    #   action: tensor of shape (batch, 3), the environment action (steer, gas, brake).
    #   state: pair (h, c), each of shape (batch, rnn_size), the memory before this step.
    # Returns:
    #   next_z: tensor of shape (batch, 32), the predicted next latent vector.
    #   reward: tensor of shape (batch,), the predicted reward.
    #   next_state: pair (h, c), the memory after this step.
    def step(self, z, action, state):
        # Each memory model must write its own version of this function.
        raise NotImplementedError("step must be written by the memory model")

    # What it does:
    #   Computes the training loss on a batch of whole episodes.
    # Inputs:
    #   batch: dictionary of tensors, with L frames per episode (L = 1000):
    #     "z": (batch, L, 32) sampled latents,   "mu": (batch, L, 32) latent means,
    #     "action": (batch, L, 3) actions,       "reward": (batch, L) reward received after each action,
    #     "reward_mask": (batch, L) 1 where the reward is usable,   "episode_index": (batch,) episode numbers.
    # Returns:
    #   losses: dictionary with at least "loss", "state_loss" and "reward_loss" (the number to minimize), each a tensor with one number.
    def sequence_loss(self, batch):
        # Each memory model must write its own version of this function.
        raise NotImplementedError("sequence_loss must be written by the memory model")

    # What it does:
    #   Gives the memory h that the controller sees at every frame of a batch of episodes (for probes).
    # Inputs:
    #   batch: dictionary of tensors as in sequence_loss.
    # Returns:
    #   hidden: tensor of shape (batch, L-1, rnn_size); hidden[:, t] is the memory after reading frames 0..t.
    def sequence_hidden(self, batch):
        # Each memory model must write its own version of this function.
        raise NotImplementedError("sequence_hidden must be written by the memory model")

    # What it does:
    #   Gives the memory state after reading a whole sequence of real frames (used to build dream starts).
    # Inputs:
    #   z: (batch, T, 32) real latents.   action: (batch, T, 3) real actions.
    #   state: None (memory starts at zero) or a pair (h, c), the memory before the first frame.
    # Returns:
    #   state: pair (h, c), each (batch, rnn_size), the memory after the last frame.
    def sequence_final_state(self, z, action, state=None):
        # Each memory model must write its own version of this function.
        raise NotImplementedError("sequence_final_state must be written by the memory model")


# What it does:
#   Builds a pool of real start states for the dream: a latent z and the memory (h, c) that the model has
#   at that moment of a real episode. Official dream_env.py lines 61-68 start from stored initial latents
#   with an empty memory; we start anywhere inside real episodes, with the matching memory.
# Inputs:
#   model: the memory model.   series: dictionary from load_series.
#   episode_indices: numpy array, the episodes that may be used.
#   num_cuts: integer, how many different cut times to use.   episodes_per_cut: integer.
#   make_sequence_batch: the batch function.   device: torch.device.   random_generator: numpy Generator.
# Returns:
#   starts: dictionary of tensors on the device: "z" (N, 32), "h" (N, 256), "c" (N, 256).
#   N is at most num_cuts * episodes_per_cut (states where the car already left the playfield are dropped).
def collect_start_states(model, series, episode_indices, num_cuts, episodes_per_cut, make_sequence_batch,
                         device, random_generator):
    # Lists for the start latents and memories of each cut.
    z_list = []
    h_list = []
    c_list = []
    # The number of frames per episode (1000).
    num_frames = series["mu"].shape[1]
    # Go through the cuts.
    for cut_index in range(num_cuts):
        # Pick the episodes of this cut at random (with repeats allowed).
        chosen_episodes = random_generator.choice(episode_indices, size=episodes_per_cut, replace=True)
        # Pick the cut time: the dream starts at this frame. Not too early, so the memory has seen some frames.
        cut_time = int(random_generator.integers(10, num_frames - 1))
        # Build the batch of whole episodes (z is sampled, as the controller sees it).
        batch = make_sequence_batch(series, chosen_episodes, device)
        # No training here, so no gradients are needed.
        with torch.no_grad():
            # The memory after reading frames 0..cut_time-1 with their real actions.
            state = model.sequence_final_state(batch["z"][:, :cut_time], batch["action"][:, :cut_time])
        # A real episode ends when the car leaves the playfield, so states after that are not valid starts.
        # on_field is True for the episodes whose car is still on the field at the cut time.
        on_field = torch.from_numpy(~series["terminated"][chosen_episodes, cut_time]).to(device)
        # The latent of the frame at the cut time, for the valid episodes. Shape (valid, 32).
        z_list.append(batch["z"][:, cut_time][on_field])
        # The matching memory, each of shape (valid, 256).
        h_list.append(state[0][on_field])
        c_list.append(state[1][on_field])
    # Glue the cuts together into one pool.
    starts = {"z": torch.cat(z_list, dim=0), "h": torch.cat(h_list, dim=0), "c": torch.cat(c_list, dim=0)}
    # Give the pool back.
    return starts


# What it is:
#   The batched dream environment: many imagined episodes run in parallel inside the memory model.
#   The "observation" the policy sees is the pair (z, h), exactly what it sees when driving for real.
#   It is a plain class (not a gymnasium Env) because it steps a whole batch of tensors at once.
class DreamEnv:

    # What it does:
    #   Stores the memory model and the pool of real start states.
    # Inputs:
    #   model: the memory model (initial_state, step).   starts: dictionary from collect_start_states.
    #   num_envs: integer, how many dreams run in parallel.   horizon: integer H, the length of a dream.
    # Returns:
    #   Nothing (it builds the object).
    def __init__(self, model, starts, num_envs, horizon):
        # Remember the model, the start pool and the two sizes.
        self.model = model
        self.starts = starts
        self.num_envs = num_envs
        self.horizon = horizon
        # The current latent (num_envs, 32) and memory (h, c); filled in by reset.
        self.z = None
        self.state = None
        # How many steps the current dreams have run.
        self.step_count = 0

    # What it does:
    #   Starts num_envs new dreams from real start states drawn at random from the pool.
    # Inputs: none.
    # Returns:
    #   z: (num_envs, 32), the start latents.   h: (num_envs, 256), the start memories.
    def reset(self):
        # Official: dream_env.py line 62 — pick a random stored start for each dream.
        pool_size = self.starts["z"].shape[0]
        chosen = torch.randint(0, pool_size, (self.num_envs,), device=self.starts["z"].device)
        # The start latent and the start memory of each dream.
        self.z = self.starts["z"][chosen]
        self.state = (self.starts["h"][chosen], self.starts["c"][chosen])
        # Official: dream_env.py line 67 — the frame counter starts at zero.
        self.step_count = 0
        # Give the first observation back.
        return self.z, self.state[0]

    # What it does:
    #   Advances every dream by one step inside the memory model.
    # Inputs:
    #   action: (num_envs, 3), environment actions (steer, gas, brake).
    # Returns:
    #   z: (num_envs, 32) next latents.   h: (num_envs, 256) next memories.
    #   reward: (num_envs,) predicted rewards.   done: bool, True when the dreams reached the horizon H.
    def step(self, action):
        # The dream only produces data for PPO; the memory model is not trained here.
        with torch.no_grad():
            # Official: dream_env.py lines 110-118 — the model predicts the next latent (and here the reward).
            next_z, reward, next_state = self.model.step(self.z, action, self.state)
        # Official: dream_env.py line 117 — the predicted latent becomes the current one.
        self.z = next_z
        self.state = next_state
        # Official: dream_env.py lines 111, 115 — count the step; the dream ends after a fixed number of steps.
        self.step_count = self.step_count + 1
        done = self.step_count >= self.horizon
        # Give the results of this step back.
        return self.z, self.state[0], reward, done
