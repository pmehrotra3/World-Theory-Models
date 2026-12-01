# What this file is for:
#   State grounding (Learning to Theorize the World from Observation, Eq. 5): a predicted latent, decoded to an image
#   and encoded again, must stay the same latent. The loss is ||s - stopgrad(E(D(s)))||^2 on a random set of predicted
#   next latents, in units of the typical one-step change. The VAE is frozen; only the memory model learns from it.
#   Both agents use exactly this loss when they practise (World Models on its most likely Gaussian per latent number, the World
#   Theory Model on its predicted next latent mean). algorithms/world_models/memory/grounding.py is the original; this is an exact copy
#   (the two algorithm folders share no code).
# Which official file it ports:
#   None.
# Which scripts use it:
#   The memory models' sequence_loss, when scripts/04_train_memory.py --grounding switches it on.

# torch is PyTorch.
import torch


# What it does:
#   Computes the grounding loss of some predicted next latents.
# Inputs:
#   predicted: tensor (..., z_size), the predicted next latent means.   grounding: dictionary with "vae" (the frozen
#   ConvVAE), "scale" (tensor (z_size,), the typical one-step change) and "frames" (how many predictions to use).
# Returns:
#   A tensor with one number.
def grounding_loss(predicted, grounding):
    flat = predicted.reshape(-1, predicted.shape[-1])
    chosen = torch.randperm(flat.shape[0], device=flat.device)[: grounding["frames"]]
    picked = flat[chosen]
    # Decode and encode again without gradients (the target is held fixed, as in the paper).
    with torch.no_grad():
        images = grounding["vae"].decode(picked)
        target, unused_logvar = grounding["vae"].encode(images)
    return (((picked - target) / grounding["scale"]) ** 2).mean()
