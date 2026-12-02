# What this file is for:
#   The official TD-MPC2 world model as a baseline: the encoder and the latent dynamics of nicklashansen/tdmpc2
#   (its own layers, sizes, SimNorm latent, weight initialisation and multi-step consistency loss), run over the VAE
#   latents as a state observation. TD-MPC2 has no decoder, so a read-out that predicts the change of the VAE latent
#   from the predicted next latent state is added, as in the NEO-T paper. The official model keeps no memory across steps
#   (its latent state is a function of the current observation), so h is a constant placeholder here.
#   Training: the shared next-latent error plus the official consistency loss over a horizon of 3 steps with the
#   official weights (rho 0.5 per step, coefficient 20).
# Which official file it ports:
#   tdmpc2/common/world_model.py (encode, next) and tdmpc2/tdmpc2.py (the consistency loss of update()), through the
#   vendored layers in algorithms/tdmpc2_official/third_party/tdmpc2_layers.py.
# Which scripts use it:
#   Built by algorithms/tdmpc2_official/memory/common.py build_baseline ("tdmpc2_official").

# torch is PyTorch: tensors and neural networks.
import torch
import torch.nn.functional as F

# The shared base class and the official layers.
from algorithms.tdmpc2_official.memory.common import LatentModel
from algorithms.tdmpc2_official.third_party import tdmpc2_layers as layers


# What it does:
#   The official TD-MPC2 encoder and dynamics with an added read-out (see the file header).
class TDMPC2Official(LatentModel):
    # Inputs: config: dictionary (z_size, action_size, latent_dim 512, mlp_dim 512, enc_dim 256, num_enc_layers 2,
    #   simnorm_dim 8, consistency_coef 20, rho 0.5, horizon 3).   change_scale: numpy array (32,).
    def __init__(self, config, change_scale):
        super().__init__(config, change_scale)
        self.latent_dim = config["latent_dim"]
        self.rho = config.get("rho", 0.5)
        self.horizon = config.get("horizon", 3)
        self.consistency_coef = config.get("consistency_coef", 20.0)
        simnorm = layers.SimNorm(config.get("simnorm_dim", 8))
        # Official state encoder: enc_dim hidden layers (num_enc_layers - 1 of them) and a SimNorm latent.
        hidden_layers = max(config.get("num_enc_layers", 2) - 1, 1) * [config.get("enc_dim", 256)]
        self.encoder = layers.mlp(self.z_size, hidden_layers, self.latent_dim, act=layers.SimNorm(config.get("simnorm_dim", 8)))
        # Official dynamics: two mlp_dim layers and a SimNorm output.
        self.dynamics = layers.mlp(self.latent_dim + self.action_size, 2 * [config.get("mlp_dim", 512)], self.latent_dim,
                                   act=simnorm)
        # Ours: the read-out to the next VAE latent mean (TD-MPC2 has no decoder).
        self.readout = layers.mlp(self.latent_dim, [config.get("mlp_dim", 512)], self.z_size)
        self.apply(layers.weight_init)
        # No memory: h is a constant placeholder of the usual size.
        self.c_size = 1
        self.finish_build(self.latent_dim)

    # What it does:
    #   Runs encoder and dynamics over a sequence (see LatentModel.run_core). The consistency loss rolls the
    #   dynamics forward for up to "horizon" steps and compares with the stop-gradient encodings of the real latents.
    def run_core(self, z, action, state, next_z=None):
        encoded = self.encoder(z)
        next_latent = self.dynamics(torch.cat([encoded, action], dim=-1))
        aux = 0.0
        if next_z is not None:
            with torch.no_grad():
                targets = self.encoder(next_z)
            # Step 1: every transition. Steps 2..H: keep rolling the predicted latent with the later actions.
            total = F.mse_loss(next_latent, targets)
            rolled = next_latent
            for k in range(1, self.horizon):
                if rolled.shape[1] <= 1:
                    break
                rolled = self.dynamics(torch.cat([rolled[:, :-1], action[:, k:]], dim=-1))
                total = total + (self.rho ** k) * F.mse_loss(rolled, targets[:, k:])
            aux = self.consistency_coef * total / self.horizon
        return next_latent, state, aux

    # What it does:
    #   The normalized change of the latent from the predicted next latent state (see LatentModel.predict_change).
    def predict_change(self, features):
        return self.readout(features)
