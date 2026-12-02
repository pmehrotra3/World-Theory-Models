# What this file is for:
#   The TD-MPC2-style baseline: a compact re-implementation of TD-MPC2's latent dynamics over the VAE latents, the
#   same model family as in the NEO-T paper's baselines, with a GRU memory so that it sees the past like the other
#   memories. An encoder maps the latent seen to a SimNorm state (groups of 8 numbers that each sum to one); a GRU
#   reads [state, action]; the dynamics head predicts the next SimNorm state from the memory; a read-out predicts the
#   next latent mean from (memory, next state). Training adds TD-MPC2's consistency term: the predicted next state
#   must match the (stop-gradient) encoding of the real next latent.
# Which official file it ports:
#   None; it follows TD-MPC2 (Hansen et al., 2024) Sec. 3 and the compact version in the author's NEO-T code
#   (experiments/e13_robot/baselines.py, class TDMPC2), made recurrent over sequences.
# Which scripts use it:
#   Built by algorithms/tdmpc2_style/memory/common.py build_baseline ("tdmpc2_style").

# torch is PyTorch: tensors and neural networks.
import torch
import torch.nn as nn
import torch.nn.functional as F

# The shared base class and the small MLP builder.
from algorithms.tdmpc2_style.memory.common import LatentModel, make_mlp


# What it does:
#   Simplicial normalisation: softmax over groups of "group" numbers.
# Inputs: x: (..., n) with n a multiple of group.   group: integer.   Returns: tensor of the same shape.
def simnorm(x, group):
    shape = x.shape
    x = F.softmax(x.view(*shape[:-1], -1, group), dim=-1)
    return x.view(*shape)


# What it does:
#   The TD-MPC2-style latent dynamics with a GRU memory (see the file header).
class TDMPC2Style(LatentModel):
    # Inputs: config: dictionary (z_size, action_size, rnn_size, hidden_size, latent_size, simnorm_group,
    #   consistency_weight).   change_scale: numpy array (32,).
    def __init__(self, config, change_scale):
        super().__init__(config, change_scale)
        self.latent_size = config["latent_size"]
        self.group = config.get("simnorm_group", 8)
        hidden = config["hidden_size"]
        self.encoder = make_mlp(self.z_size, self.latent_size, hidden)
        # The GRU over [state, action]; its inputs do not depend on its outputs, so the fast nn.GRU is used.
        self.gru = nn.GRU(self.latent_size + self.action_size, self.h_size, batch_first=True)
        self.dynamics = make_mlp(self.h_size, self.latent_size, hidden)
        self.readout = make_mlp(self.h_size + self.latent_size, self.z_size, hidden)
        self.c_size = 1
        self.finish_build(self.h_size + self.latent_size)

    # What it does:
    #   Encodes latents to SimNorm states.
    # Inputs: z: (..., 32).   Returns: (..., latent_size).
    def encode(self, z):
        return simnorm(self.encoder(z), self.group)

    # What it does:
    #   Runs the model over a sequence (see LatentModel.run_core).
    def run_core(self, z, action, state, next_z=None):
        encoded = self.encode(z)
        outputs, h_final = self.gru(torch.cat([encoded, action], dim=-1), state[0].unsqueeze(0))
        next_latent = simnorm(self.dynamics(outputs), self.group)
        features = torch.cat([outputs, next_latent], dim=-1)
        aux = 0.0
        if next_z is not None:
            with torch.no_grad():
                target = self.encode(next_z)
            aux = F.mse_loss(next_latent, target)
        final_state = (h_final.squeeze(0), state[1])
        return features, final_state, aux

    # What it does:
    #   The normalized change of the latent from (memory, next state) (see LatentModel.predict_change).
    def predict_change(self, features):
        return self.readout(features)
