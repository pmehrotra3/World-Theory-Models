# What this file is for:
#   The DreamerV3-style baseline: a compact re-implementation of DreamerV3's recurrent state-space model (RSSM) over
#   the VAE latents, the same model family as in the NEO-T paper's baselines. A deterministic memory h (GRU) and a
#   stochastic state s of C categorical variables with K classes each (straight-through samples, 1% uniform mix).
#   At every step: the posterior q(s_t | h_t, z_t) reads the latent seen; h_{t+1} = GRU([s_t, a_t], h_t); the prior
#   p(s_{t+1} | h_{t+1}) imagines the next stochastic state; the decoder predicts the next latent mean from
#   (h_{t+1}, s_{t+1}). Training adds DreamerV3's KL term with KL balancing (0.5 dynamics / 0.1 representation) and
#   free bits (1 nat). In open-loop prediction the prior's most likely state is used (deterministic).
# Which official file it ports:
#   None; it follows DreamerV3 (Hafner et al., 2023) Sec. 3 and the compact version in the author's NEO-T code
#   (experiments/e13_robot/baselines.py, class Dreamer), made recurrent over sequences.
# Which scripts use it:
#   Built by algorithms/dreamer_style/memory/common.py build_baseline ("dreamer_style").

# torch is PyTorch: tensors and neural networks.
import torch
import torch.nn as nn
import torch.nn.functional as F

# The shared base class and the small MLP builder.
from algorithms.dreamer_style.memory.common import LatentModel, make_mlp


# What it does:
#   The DreamerV3-style RSSM over latents (see the file header).
class DreamerStyle(LatentModel):
    # Inputs: config: dictionary (z_size, action_size, rnn_size, hidden_size, stoch_groups, stoch_classes,
    #   unimix, kl_free, dyn_scale, rep_scale, ...).   change_scale: numpy array (32,).
    def __init__(self, config, change_scale):
        super().__init__(config, change_scale)
        self.groups = config["stoch_groups"]
        self.classes = config["stoch_classes"]
        self.unimix = config.get("unimix", 0.01)
        self.kl_free = config.get("kl_free", 1.0)
        self.dyn_scale = config.get("dyn_scale", 0.5)
        self.rep_scale = config.get("rep_scale", 0.1)
        hidden = config["hidden_size"]
        stoch_size = self.groups * self.classes
        # The posterior reads (h, z); the prior reads h; the GRU reads [s, a]; the decoder reads (h, s).
        self.posterior = make_mlp(self.h_size + self.z_size, stoch_size, hidden)
        self.prior = make_mlp(self.h_size, stoch_size, hidden)
        self.gru = nn.GRUCell(stoch_size + self.action_size, self.h_size)
        self.decoder = make_mlp(self.h_size + stoch_size, self.z_size, hidden)
        # c carries nothing (the posterior is recomputed from h and the latent seen).
        self.c_size = 1
        self.finish_build(self.h_size + stoch_size)

    # What it does:
    #   Turns logits into class probabilities with DreamerV3's 1% uniform mix.
    # Inputs: logits: (batch, groups * classes).   Returns: probabilities (batch, groups, classes).
    def probabilities(self, logits):
        p = F.softmax(logits.view(-1, self.groups, self.classes), dim=-1)
        return (1.0 - self.unimix) * p + self.unimix / self.classes

    # What it does:
    #   A stochastic state from its probabilities: a straight-through sample in training, the most likely classes
    #   otherwise.
    # Inputs: p: (batch, groups, classes).   Returns: (batch, groups * classes), one-hot per group.
    def draw(self, p):
        if self.training:
            index = torch.multinomial(p.view(-1, self.classes), 1).view(-1, self.groups)
            hard = F.one_hot(index, self.classes).float()
            sample = hard + p - p.detach()
        else:
            sample = F.one_hot(p.argmax(dim=-1), self.classes).float()
        return sample.view(p.shape[0], -1)

    # What it does:
    #   The KL term between the posterior and the prior with KL balancing and free bits (DreamerV3 Eq. 5).
    # Inputs: q, p: probabilities (batch, groups, classes).   Returns: a scalar tensor.
    def kl_term(self, q, p):
        def kl(a, b):
            return (a * (a.log() - b.log())).sum(dim=-1).sum(dim=-1)
        dynamics = kl(q.detach(), p).clamp(min=self.kl_free).mean()
        representation = kl(q, p.detach()).clamp(min=self.kl_free).mean()
        return self.dyn_scale * dynamics + self.rep_scale * representation

    # What it does:
    #   Runs the RSSM over a sequence (see LatentModel.run_core).
    def run_core(self, z, action, state, next_z=None):
        h = state[0]
        features = []
        kl_terms = []
        for t in range(z.shape[1]):
            q = self.probabilities(self.posterior(torch.cat([h, z[:, t]], dim=-1)))
            s = self.draw(q)
            h = self.gru(torch.cat([s, action[:, t]], dim=-1), h)
            p = self.probabilities(self.prior(h))
            s_next = self.draw(p)
            features.append(torch.cat([h, s_next], dim=-1))
            if next_z is not None:
                q_next = self.probabilities(self.posterior(torch.cat([h, next_z[:, t]], dim=-1)))
                kl_terms.append(self.kl_term(q_next, p))
        aux = 0.0
        if len(kl_terms) > 0:
            aux = torch.stack(kl_terms).mean()
        final_state = (h, state[1])
        return torch.stack(features, dim=1), final_state, aux

    # What it does:
    #   The normalized change of the latent from (h, s) (see LatentModel.predict_change).
    def predict_change(self, features):
        return self.decoder(features)
