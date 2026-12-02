# What this file is for:
#   The RIM-style baseline: a compact re-implementation of Recurrent Independent Mechanisms (Goyal et al., 2021)
#   over the VAE latents, the same model family as in the NEO-T paper's baselines. M small recurrent modules, each
#   with its own GRU memory; at every step each module attends over the input tokens (the latent seen, one token per
#   action channel, and a null token); the k modules that attend least to the null token are active, update their
#   memory, and exchange information by attention; the next latent mean is the sum of the active modules' read-outs.
#   It is modular like the World Theory Model but has no editable theory: it tests whether modularity alone gives fast
#   repair.
# Which official file it ports:
#   None; it follows the RIM paper and the compact version in the author's NEO-T code (experiments/e13_robot/
#   baselines.py, class RIM), with recurrent modules.
# Which scripts use it:
#   Built by algorithms/rim_style/memory/common.py build_baseline ("rim_style").

# torch is PyTorch: tensors and neural networks.
import torch
import torch.nn as nn

# The shared base class.
from algorithms.rim_style.memory.common import LatentModel


# What it does:
#   The RIM-style model (see the file header). h holds the M module memories flattened (M x module_size).
class RIMStyle(LatentModel):
    # Inputs: config: dictionary (z_size, action_size, num_modules, active_modules, module_size, token_size,
    #   num_heads).   change_scale: numpy array (32,).
    def __init__(self, config, change_scale):
        super().__init__(config, change_scale)
        self.num_modules = config["num_modules"]
        self.active = config["active_modules"]
        self.module_size = config["module_size"]
        token = config["token_size"]
        # h is the M memories side by side.
        self.h_size = self.num_modules * self.module_size
        # Input tokens: the latent, and each action channel with its one-hot id.
        self.latent_token = nn.Linear(self.z_size, token)
        self.action_token = nn.Linear(1 + self.action_size, token)
        self.null_token = nn.Parameter(torch.zeros(token))
        # Input attention: queries from the module memories, keys and values from the tokens.
        self.query = nn.Linear(self.module_size, token)
        self.value = nn.Linear(token, self.module_size)
        # One GRU cell per module.
        self.cells = nn.ModuleList()
        self.readouts = nn.ModuleList()
        for index in range(self.num_modules):
            self.cells.append(nn.GRUCell(self.module_size, self.module_size))
            self.readouts.append(nn.Linear(self.module_size, self.z_size))
        # Communication between modules.
        self.communication = nn.MultiheadAttention(self.module_size, config.get("num_heads", 4), batch_first=True)
        self.c_size = 1
        self.finish_build(self.h_size)

    # What it does:
    #   Builds the input tokens of one step.
    # Inputs: z: (batch, 32).   action: (batch, m).   Returns: tokens (batch, 1 + m + 1, token_size).
    def tokens(self, z, action):
        batch = z.shape[0]
        ids = torch.eye(self.action_size, device=z.device).unsqueeze(0).expand(batch, -1, -1)
        action_inputs = torch.cat([action.unsqueeze(-1), ids], dim=-1)
        pieces = [self.latent_token(z).unsqueeze(1), self.action_token(action_inputs),
                  self.null_token.expand(batch, 1, -1)]
        return torch.cat(pieces, dim=1)

    # What it does:
    #   One step of all modules: input attention, choice of the active modules, their memory update, communication.
    # Inputs: z: (batch, 32).   action: (batch, m).   memories: (batch, M, module_size).
    # Returns: new memories (batch, M, module_size).   mask: (batch, M) with 1 for the active modules.
    def one_step(self, z, action, memories):
        tokens = self.tokens(z, action)
        # Attention of every module over the tokens. scores has shape (batch, M, tokens).
        scores = torch.einsum("bmd,btd->bmt", self.query(memories), tokens) / tokens.shape[-1] ** 0.5
        weights = scores.softmax(dim=-1)
        read = torch.einsum("bmt,btd->bmd", weights, tokens)
        # The modules that attend least to the null token (the last one) are the active ones.
        activity = 1.0 - weights[:, :, -1]
        top = activity.topk(self.active, dim=-1).indices
        mask = torch.zeros_like(activity).scatter(1, top, 1.0)
        # Each module's GRU reads what it attended to; only active modules change their memory.
        inputs = self.value(read)
        updated = []
        for index in range(self.num_modules):
            updated.append(self.cells[index](inputs[:, index], memories[:, index]))
        updated = torch.stack(updated, dim=1)
        # Communication: the modules attend to each other; the result is added to the active ones.
        exchanged, unused_weights = self.communication(updated, updated, updated)
        # The exchange is added and the result squashed back to [-1, 1]: a GRU memory that keeps an unbounded sum drifts
        # over long episodes (the training loss went non-finite within a few hundred steps on three tasks without this).
        updated = torch.tanh(updated + exchanged * mask.unsqueeze(-1))
        memories = mask.unsqueeze(-1) * updated + (1.0 - mask.unsqueeze(-1)) * memories
        return memories, mask

    # What it does:
    #   Runs the modules over a sequence (see LatentModel.run_core). The features are the memories with the
    #   inactive modules zeroed, so predict_mean sums the active read-outs.
    def run_core(self, z, action, state, next_z=None):
        memories = state[0].view(-1, self.num_modules, self.module_size)
        features = []
        for t in range(z.shape[1]):
            memories, mask = self.one_step(z[:, t], action[:, t], memories)
            features.append((memories * mask.unsqueeze(-1)).reshape(memories.shape[0], -1))
        final_state = (memories.reshape(memories.shape[0], -1), state[1])
        return torch.stack(features, dim=1), final_state, 0.0

    # What it does:
    #   The normalized change of the latent: the sum of the active modules' read-outs (see LatentModel.predict_change).
    def predict_change(self, features):
        shape = features.shape[:-1]
        memories = features.view(*shape, self.num_modules, self.module_size)
        total = 0.0
        for index in range(self.num_modules):
            total = total + self.readouts[index](memories[..., index, :])
        return total
