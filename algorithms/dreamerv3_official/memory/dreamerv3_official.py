# What this file is for:
#   The official DreamerV3 world model as a baseline: the RSSM of the NM512 PyTorch port of DreamerV3 (its GRU cell
#   with layer norm, categorical stochastic state with 1% uniform mix, learned initial state, KL balancing and free
#   bits, straight-through samples), run over the VAE latents as a vector observation. Around it, the port's vector
#   encoder and decoder style (symlog inputs, Linear + LayerNorm + SiLU layers) map the 32 latents in and out.
#   The memory state is the RSSM's prior for the current step: h = its deterministic part, c = its stochastic part
#   (flattened); reading a latent gives the posterior, the action moves the RSSM on and gives the next prior, whose
#   features predict the change of the latent (see common.py). In open-loop prediction the most likely states are used.
# Which official file it ports:
#   networks.py (class RSSM) and tools.py of NM512/dreamerv3-torch, vendored unchanged in
#   algorithms/dreamerv3_official/third_party/; the decoder predicts the normalized change of the latent with the shared
#   squared-error loss of the project instead of the port's symlog MSE, so that every memory is trained on the same
#   target.
# Which scripts use it:
#   Built by algorithms/dreamerv3_official/memory/common.py build_baseline ("dreamerv3_official").

# torch is PyTorch: tensors and neural networks.
import torch
import torch.nn as nn

# The shared base class and the official RSSM.
from algorithms.dreamerv3_official.memory.common import LatentModel
from algorithms.dreamerv3_official.third_party.dreamerv3_networks import RSSM
from algorithms.dreamerv3_official.third_party import dreamerv3_tools as tools


# What it does:
#   A block of the port's vector encoder/decoder: Linear (no bias), LayerNorm, SiLU, repeated.
# Inputs: input_size, hidden_size: integers.   num_layers: integer.   Returns: nn.Sequential.
def norm_mlp(input_size, hidden_size, num_layers):
    layers = []
    size = input_size
    for index in range(num_layers):
        layers.append(nn.Linear(size, hidden_size, bias=False))
        layers.append(nn.LayerNorm(hidden_size, eps=1e-3))
        layers.append(nn.SiLU())
        size = hidden_size
    return nn.Sequential(*layers)


# What it does:
#   The official DreamerV3 RSSM over latents (see the file header).
class DreamerV3Official(LatentModel):
    # Inputs: config: dictionary (z_size, action_size, deter, hidden, stoch, discrete, unimix, kl_free, dyn_scale,
    #   rep_scale).   change_scale: numpy array (32,).
    def __init__(self, config, change_scale):
        super().__init__(config, change_scale)
        self.deter = config["deter"]
        self.stoch = config["stoch"]
        self.discrete = config["discrete"]
        self.kl_free = config.get("kl_free", 1.0)
        self.dyn_scale = config.get("dyn_scale", 0.5)
        self.rep_scale = config.get("rep_scale", 0.1)
        hidden = config["hidden"]
        # The port's vector encoder: symlog of the inputs, then two norm layers; the embedding has "hidden" numbers.
        self.encoder = norm_mlp(self.z_size, hidden, 2)
        # The official RSSM (built on the CPU; its device field is refreshed before every use).
        self.rssm = RSSM(stoch=self.stoch, deter=self.deter, hidden=hidden, rec_depth=1, discrete=self.discrete,
                         act="SiLU", norm=True, mean_act="none", std_act="sigmoid2", min_std=0.1,
                         unimix_ratio=config.get("unimix", 0.01), initial="learned", num_actions=self.action_size,
                         embed=hidden, device="cpu")
        # The port's vector decoder style: two norm layers and a linear output; the mean is symexp of the output.
        feature_size = self.stoch * self.discrete + self.deter
        self.decoder = nn.Sequential(norm_mlp(feature_size, hidden, 2), nn.Linear(hidden, self.z_size))
        self.h_size = self.deter
        self.c_size = self.stoch * self.discrete
        self.finish_build(feature_size)

    # What it does:
    #   Keeps the RSSM's device field equal to the weights' device (the port creates new tensors on that field).
    # Inputs: none.   Returns: nothing.
    def refresh_device(self):
        self.rssm._device = self.device()

    # What it does:
    #   The learned initial state of the RSSM, as (h, c).
    # Inputs: batch_size: integer.   Returns: (h, c).
    def initial_state(self, batch_size):
        self.refresh_device()
        state = self.rssm.initial(batch_size)
        # Detached: the learned initial state is a function of a weight, and a start state that carries a gradient history
        # cannot be reused across the fine-tuning steps of the adaptation ("backward through the graph a second time").
        return (state["deter"].detach(), state["stoch"].reshape(batch_size, -1).detach())

    # What it does:
    #   The posterior statistics and state from a prior and the embedding of the latent seen (the second half of the
    #   port's obs_step; the first half, img_step, is already in the stored prior).
    # Inputs: prior: dictionary with "deter" and "stoch".   embed: (batch, hidden).
    # Returns: post: dictionary with "stoch", "deter", "logit".
    def posterior(self, prior, embed):
        x = self.rssm._obs_out_layers(torch.cat([prior["deter"], embed], dim=-1))
        stats = self.rssm._suff_stats_layer("obs", x)
        dist = self.rssm.get_dist(stats)
        if self.training:
            stoch = dist.sample()
        else:
            stoch = dist.mode()
        return {"stoch": stoch, "deter": prior["deter"], "logit": stats["logit"]}

    # What it does:
    #   Runs the RSSM over a sequence (see LatentModel.run_core).
    def run_core(self, z, action, state, next_z=None):
        self.refresh_device()
        batch = z.shape[0]
        prior = {"deter": state[0], "stoch": state[1].view(batch, self.stoch, self.discrete)}
        embeds = self.encoder(tools.symlog(z))
        next_embeds = None
        if next_z is not None:
            next_embeds = self.encoder(tools.symlog(next_z))
        features = []
        kl_terms = []
        for t in range(z.shape[1]):
            post = self.posterior(prior, embeds[:, t])
            prior = self.rssm.img_step(post, action[:, t], sample=self.training)
            features.append(self.rssm.get_feat(prior))
            if next_embeds is not None:
                next_post = self.posterior(prior, next_embeds[:, t])
                loss, value, dyn_loss, rep_loss = self.rssm.kl_loss(next_post, prior, self.kl_free, self.dyn_scale,
                                                                    self.rep_scale)
                kl_terms.append(loss.mean())
        aux = 0.0
        if len(kl_terms) > 0:
            aux = torch.stack(kl_terms).mean()
        final_state = (prior["deter"], prior["stoch"].reshape(batch, -1))
        return torch.stack(features, dim=1), final_state, aux

    # What it does:
    #   The normalized change of the latent from the prior's features (see LatentModel.predict_change).
    def predict_change(self, features):
        return self.decoder(features)
