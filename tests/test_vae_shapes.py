# What this file is for:
#   Unit test of the VAE shapes: the encoder goes 64 -> 31 -> 14 -> 6 -> 2 and the decoder goes
#   1 -> 5 -> 13 -> 30 -> 64, and the loss applies the KL floor of 16.
# Which official file it ports:
#   None (it checks our port of carracing/vae/vae.py).
# Which scripts use it:
#   Run it directly: python tests/test_vae_shapes.py   (it also works with pytest).

# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "tests").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works from any folder.
sys.path.insert(0, PROJECT_ROOT)

# torch is PyTorch: tensors and neural networks.
import torch

# The VAE and its loss.
from algorithms.world_models.vision.vae import ConvVAE, vae_loss


# What it does:
#   Checks the image size after every encoder layer: 64 -> 31 -> 14 -> 6 -> 2.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_encoder_shapes():
    # Build the VAE with 32 latent numbers.
    vae = ConvVAE(z_size=32)
    # A batch of 4 random images, shape (4, 3, 64, 64).
    images = torch.rand(4, 3, 64, 64)
    # After conv 1 the shape must be (4, 32, 31, 31).
    hidden = torch.relu(vae.enc_conv1(images))
    assert hidden.shape == (4, 32, 31, 31)
    # After conv 2 the shape must be (4, 64, 14, 14).
    hidden = torch.relu(vae.enc_conv2(hidden))
    assert hidden.shape == (4, 64, 14, 14)
    # After conv 3 the shape must be (4, 128, 6, 6).
    hidden = torch.relu(vae.enc_conv3(hidden))
    assert hidden.shape == (4, 128, 6, 6)
    # After conv 4 the shape must be (4, 256, 2, 2).
    hidden = torch.relu(vae.enc_conv4(hidden))
    assert hidden.shape == (4, 256, 2, 2)
    # The full encoder must give mu and logvar of shape (4, 32).
    mu, logvar = vae.encode(images)
    assert mu.shape == (4, 32)
    assert logvar.shape == (4, 32)
    # Report success.
    print("ok: encoder shapes 64 -> 31 -> 14 -> 6 -> 2")


# What it does:
#   Checks the image size after every decoder layer: 1 -> 5 -> 13 -> 30 -> 64.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_decoder_shapes():
    # Build the VAE with 32 latent numbers.
    vae = ConvVAE(z_size=32)
    # A batch of 4 random latent vectors, shape (4, 32).
    z = torch.randn(4, 32)
    # After the linear layer and reshape the shape must be (4, 1024, 1, 1).
    hidden = vae.dec_fc(z).reshape(-1, 1024, 1, 1)
    assert hidden.shape == (4, 1024, 1, 1)
    # After transposed conv 1 the shape must be (4, 128, 5, 5).
    hidden = torch.relu(vae.dec_deconv1(hidden))
    assert hidden.shape == (4, 128, 5, 5)
    # After transposed conv 2 the shape must be (4, 64, 13, 13).
    hidden = torch.relu(vae.dec_deconv2(hidden))
    assert hidden.shape == (4, 64, 13, 13)
    # After transposed conv 3 the shape must be (4, 32, 30, 30).
    hidden = torch.relu(vae.dec_deconv3(hidden))
    assert hidden.shape == (4, 32, 30, 30)
    # After transposed conv 4 the shape must be (4, 3, 64, 64).
    hidden = torch.sigmoid(vae.dec_deconv4(hidden))
    assert hidden.shape == (4, 3, 64, 64)
    # The full decoder must give images of shape (4, 3, 64, 64) with values in [0, 1].
    images = vae.decode(z)
    assert images.shape == (4, 3, 64, 64)
    assert images.min() >= 0.0 and images.max() <= 1.0
    # Report success.
    print("ok: decoder shapes 1 -> 5 -> 13 -> 30 -> 64")


# What it does:
#   Checks the loss: the KL part may not go below kl_tolerance * z_size = 16.
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_loss_kl_floor():
    # Build the VAE with 32 latent numbers.
    vae = ConvVAE(z_size=32)
    # A batch of 4 random images, shape (4, 3, 64, 64).
    images = torch.rand(4, 3, 64, 64)
    # Run the full VAE.
    reconstruction, mu, logvar = vae(images)
    # mu = 0 and logvar = 0 give a KL of exactly 0, so the floor of 16 must apply.
    zero_mu = torch.zeros(4, 32)
    zero_logvar = torch.zeros(4, 32)
    # Compute the loss with the official numbers.
    loss, reconstruction_loss, kl_loss = vae_loss(images, reconstruction, zero_mu, zero_logvar, 0.5, 32)
    # The KL part must be exactly the floor: 0.5 * 32 = 16.
    assert abs(kl_loss.item() - 16.0) < 1e-6
    # The total loss must be the sum of the two parts.
    assert abs(loss.item() - (reconstruction_loss.item() + kl_loss.item())) < 1e-3
    # Report success.
    print("ok: KL floor is 16, total loss", round(loss.item(), 2))


# Run every test when this file is run directly.
if __name__ == "__main__":
    test_encoder_shapes()
    test_decoder_shapes()
    test_loss_kl_floor()
    print("DONE: all VAE shape tests passed")
