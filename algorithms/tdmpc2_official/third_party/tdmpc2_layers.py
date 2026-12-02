# What this file is for:
#   The building blocks of the official TD-MPC2 world model, copied from nicklashansen/tdmpc2 (MIT licence, see
#   LICENSE_tdmpc2): the simplicial normalisation SimNorm, the NormedLinear layer (linear + LayerNorm + Mish), the mlp
#   builder and the weight initialisation. Only the parts the world model needs are here (the original layers.py also
#   needs the tensordict package for its Q-function ensemble, which this project does not use).
# Which official file it ports:
#   tdmpc2/common/layers.py (SimNorm, NormedLinear, mlp) and tdmpc2/common/init.py (weight_init), unchanged in
#   behaviour; SimNorm takes the group size directly instead of a config object.
# Which scripts use it:
#   algorithms/tdmpc2_official/memory/tdmpc2_official.py.

# torch is PyTorch: tensors and neural networks.
import torch
import torch.nn as nn
import torch.nn.functional as F


# What it does:
#   Simplicial normalisation (TD-MPC2 Eq. 2): the vector is cut into groups of "dim" numbers and each group goes
#   through a softmax, so every group is a probability vector.
class SimNorm(nn.Module):
    # Inputs: dim: integer, the group size (TD-MPC2 uses 8).
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    # Inputs: x: tensor (..., n) with n a multiple of dim.   Returns: tensor of the same shape.
    def forward(self, x):
        shape = x.shape
        x = x.view(*shape[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shape)


# What it does:
#   A linear layer followed by LayerNorm and an activation (Mish unless another is given), with optional dropout.
class NormedLinear(nn.Linear):
    # Inputs: as nn.Linear, plus dropout (float) and act (a module or None = Mish).
    def __init__(self, *args, dropout=0.0, act=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ln = nn.LayerNorm(self.out_features)
        if act is None:
            act = nn.Mish(inplace=False)
        self.act = act
        self.dropout = None
        if dropout:
            self.dropout = nn.Dropout(dropout, inplace=False)

    # Inputs: x: tensor (..., in_features).   Returns: tensor (..., out_features).
    def forward(self, x):
        x = super().forward(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.act(self.ln(x))


# What it does:
#   Builds TD-MPC2's MLP: NormedLinear layers, and a last layer that is a plain Linear (or a NormedLinear with the
#   given activation, for example SimNorm, when act is given).
# Inputs:
#   in_dim: integer.   mlp_dims: integer or list of hidden sizes.   out_dim: integer.   act: module or None.
#   dropout: float, applied after the first layer only (as in the original).
# Returns:
#   an nn.Sequential.
def mlp(in_dim, mlp_dims, out_dim, act=None, dropout=0.0):
    if isinstance(mlp_dims, int):
        mlp_dims = [mlp_dims]
    dims = [in_dim] + list(mlp_dims) + [out_dim]
    layers = []
    for i in range(len(dims) - 2):
        layer_dropout = 0.0
        if i == 0:
            layer_dropout = dropout
        layers.append(NormedLinear(dims[i], dims[i + 1], dropout=layer_dropout))
    if act is not None:
        layers.append(NormedLinear(dims[-2], dims[-1], act=act))
    else:
        layers.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*layers)


# What it does:
#   TD-MPC2's weight initialisation: truncated normal (std 0.02) for linear weights, zero biases.
# Inputs: m: a module (called through module.apply).   Returns: nothing.
def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Embedding):
        nn.init.uniform_(m.weight, -0.02, 0.02)
