# What this file is for:
#   V, the vision model of the World Theory Model: a convolutional VAE that turns a 64x64x3 frame into
#   32 latent numbers z, and turns z back into a frame. It is the SAME VAE as World Models.
# NOTE: this file is a separate, identical copy of algorithms/world_models/vision/vae.py. Each algorithm
#   folder is self-contained on purpose, so a change there must be repeated here by hand.
#   Both algorithms load the same trained weights (runs/<experiment>/shared/<seed>/vae.pt).
# Which official file it ports:
#   Port of WorldModelsExperiments/carracing/vae/vae.py (class ConvVAE).
# Which scripts use it:
#   scripts/05_train_controller.py, scripts/06_evaluate_controller.py and scripts/07_adapt.py when run with --algo world_theory_model.

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and automatic gradients.
import torch
# torch.nn holds the neural network layers.
import torch.nn as nn


# What it is:
#   The convolutional VAE. Images are channels-first in PyTorch: shape (batch, 3, 64, 64), values in [0, 1].
class ConvVAE(nn.Module):

    # What it does:
    #   Creates the layers of the encoder and the decoder.
    # Inputs:
    #   z_size: integer, the number of latent numbers per image (32 in the official code).
    # Returns:
    #   Nothing (it builds the object).
    def __init__(self, z_size=32):
        # Let nn.Module set itself up.
        super().__init__()
        # Official: vae/vae.py line 15 — remember the number of latent numbers.
        self.z_size = z_size
        # Official: vae/vae.py line 37 — conv 3->32 channels, kernel 4, stride 2, no padding: 64 -> 31.
        self.enc_conv1 = nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=0)
        # Official: vae/vae.py line 38 — conv 32->64 channels, kernel 4, stride 2: 31 -> 14.
        self.enc_conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0)
        # Official: vae/vae.py line 39 — conv 64->128 channels, kernel 4, stride 2: 14 -> 6.
        self.enc_conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=0)
        # Official: vae/vae.py line 40 — conv 128->256 channels, kernel 4, stride 2: 6 -> 2.
        self.enc_conv4 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=0)
        # Official: vae/vae.py line 44 — linear layer from the 2*2*256 = 1024 features to the mean mu.
        self.enc_fc_mu = nn.Linear(2 * 2 * 256, z_size)
        # Official: vae/vae.py line 45 — linear layer from the 1024 features to the log-variance.
        self.enc_fc_log_var = nn.Linear(2 * 2 * 256, z_size)
        # Official: vae/vae.py line 51 — linear layer from z to 4*256 = 1024 features.
        self.dec_fc = nn.Linear(z_size, 4 * 256)
        # Official: vae/vae.py line 53 — transposed conv 1024->128, kernel 5, stride 2: 1 -> 5.
        self.dec_deconv1 = nn.ConvTranspose2d(4 * 256, 128, kernel_size=5, stride=2, padding=0)
        # Official: vae/vae.py line 54 — transposed conv 128->64, kernel 5, stride 2: 5 -> 13.
        self.dec_deconv2 = nn.ConvTranspose2d(128, 64, kernel_size=5, stride=2, padding=0)
        # Official: vae/vae.py line 55 — transposed conv 64->32, kernel 6, stride 2: 13 -> 30.
        self.dec_deconv3 = nn.ConvTranspose2d(64, 32, kernel_size=6, stride=2, padding=0)
        # Official: vae/vae.py line 56 — transposed conv 32->3, kernel 6, stride 2: 30 -> 64.
        self.dec_deconv4 = nn.ConvTranspose2d(32, 3, kernel_size=6, stride=2, padding=0)
        # Start the weights the way TensorFlow's tf.layers does (see the function below).
        self.initialize_like_tensorflow()

    # What it does:
    #   Sets the starting weights like TensorFlow 1's tf.layers: Glorot-uniform weights and zero biases.
    #   (PyTorch's own default is different, so we set it by hand to stay close to the official code.)
    # Inputs: none.
    # Returns: nothing (it changes the weights in place).
    def initialize_like_tensorflow(self):
        # Go through every layer of the VAE.
        for layer in self.children():
            # tf.layers default kernel_initializer is glorot_uniform (called xavier_uniform in PyTorch).
            nn.init.xavier_uniform_(layer.weight)
            # tf.layers default bias_initializer is zeros.
            nn.init.zeros_(layer.bias)

    # What it does:
    #   Encodes images into the mean and log-variance of their latent distribution.
    # Inputs:
    #   images: float tensor of shape (batch, 3, 64, 64) with values in [0, 1].
    # Returns:
    #   mu: tensor of shape (batch, 32), one mean per latent number.
    #   logvar: tensor of shape (batch, 32), one log-variance per latent number.
    def encode(self, images):
        # Official: vae/vae.py line 37 — conv + ReLU. hidden has shape (batch, 32, 31, 31).
        hidden = torch.relu(self.enc_conv1(images))
        # Official: vae/vae.py line 38 — conv + ReLU. hidden has shape (batch, 64, 14, 14).
        hidden = torch.relu(self.enc_conv2(hidden))
        # Official: vae/vae.py line 39 — conv + ReLU. hidden has shape (batch, 128, 6, 6).
        hidden = torch.relu(self.enc_conv3(hidden))
        # Official: vae/vae.py line 40 — conv + ReLU. hidden has shape (batch, 256, 2, 2).
        hidden = torch.relu(self.enc_conv4(hidden))
        # TensorFlow stores images as (height, width, channels), PyTorch as (channels, height, width).
        # Move the channels last, so the flattened order matches the official weights: (batch, 2, 2, 256).
        hidden = hidden.permute(0, 2, 3, 1)
        # Official: vae/vae.py line 41 — flatten to shape (batch, 1024).
        hidden = hidden.reshape(-1, 2 * 2 * 256)
        # Official: vae/vae.py line 44 — mu has shape (batch, 32): one mean per latent number.
        mu = self.enc_fc_mu(hidden)
        # Official: vae/vae.py line 45 — logvar has shape (batch, 32): one log-variance per latent number.
        logvar = self.enc_fc_log_var(hidden)
        # Give the mean and the log-variance back.
        return mu, logvar

    # What it does:
    #   Samples a latent vector z from N(mu, sigma).
    # Inputs:
    #   mu: tensor of shape (batch, 32).   logvar: tensor of shape (batch, 32).
    # Returns:
    #   z: tensor of shape (batch, 32).
    def sample_z(self, mu, logvar):
        # Official: vae/vae.py line 46 — sigma = exp(logvar / 2). sigma has shape (batch, 32).
        sigma = torch.exp(logvar / 2.0)
        # Official: vae/vae.py line 47 — standard normal noise of shape (batch, 32).
        epsilon = torch.randn_like(sigma)
        # Official: vae/vae.py line 48 — z = mu + sigma * epsilon. z has shape (batch, 32).
        z = mu + sigma * epsilon
        # Give the sampled latent vector back.
        return z

    # What it does:
    #   Decodes latent vectors back into images.
    # Inputs:
    #   z: tensor of shape (batch, 32).
    # Returns:
    #   images: tensor of shape (batch, 3, 64, 64) with values in [0, 1].
    def decode(self, z):
        # Official: vae/vae.py line 51 — linear layer. hidden has shape (batch, 1024).
        hidden = self.dec_fc(z)
        # Official: vae/vae.py line 52 — reshape to a 1x1 image with 1024 channels: (batch, 1024, 1, 1).
        hidden = hidden.reshape(-1, 4 * 256, 1, 1)
        # Official: vae/vae.py line 53 — transposed conv + ReLU. hidden has shape (batch, 128, 5, 5).
        hidden = torch.relu(self.dec_deconv1(hidden))
        # Official: vae/vae.py line 54 — transposed conv + ReLU. hidden has shape (batch, 64, 13, 13).
        hidden = torch.relu(self.dec_deconv2(hidden))
        # Official: vae/vae.py line 55 — transposed conv + ReLU. hidden has shape (batch, 32, 30, 30).
        hidden = torch.relu(self.dec_deconv3(hidden))
        # Official: vae/vae.py line 56 — transposed conv + sigmoid. images has shape (batch, 3, 64, 64).
        images = torch.sigmoid(self.dec_deconv4(hidden))
        # Give the reconstructed images back.
        return images

    # What it does:
    #   The full VAE pass used in training: encode, sample z, decode.
    # Inputs:
    #   images: float tensor of shape (batch, 3, 64, 64) with values in [0, 1].
    # Returns:
    #   reconstruction: tensor of shape (batch, 3, 64, 64).
    #   mu: tensor of shape (batch, 32).   logvar: tensor of shape (batch, 32).
    def forward(self, images):
        # Encode the images; mu and logvar have shape (batch, 32).
        mu, logvar = self.encode(images)
        # Sample z of shape (batch, 32).
        z = self.sample_z(mu, logvar)
        # Decode z; reconstruction has shape (batch, 3, 64, 64).
        reconstruction = self.decode(z)
        # Give the reconstruction and the latent distribution back.
        return reconstruction, mu, logvar

    # What it does:
    #   Fills every weight with random Cauchy numbers, as the official random data-collection policy does.
    # Inputs:
    #   random_generator: a numpy random Generator.
    #   stdev: float, the scale that multiplies the Cauchy numbers.
    # Returns: nothing (it changes the weights in place).
    def set_random_parameters(self, random_generator, stdev):
        # We only overwrite values, so no gradients are needed.
        with torch.no_grad():
            # Go through every weight and bias tensor of the VAE.
            for parameter in self.parameters():
                # Official: vae/vae.py line 138 — standard_cauchy(shape) * stdev.
                random_values = random_generator.standard_cauchy(tuple(parameter.shape)) * stdev
                # Copy the random values into the parameter (same shape as the parameter).
                parameter.copy_(torch.from_numpy(random_values).float())


# What it does:
#   Computes the VAE loss of the official code: squared pixel error + KL with a floor.
# Inputs:
#   images: tensor of shape (batch, 3, 64, 64), the real frames in [0, 1].
#   reconstruction: tensor of shape (batch, 3, 64, 64), the VAE output.
#   mu: tensor of shape (batch, 32).   logvar: tensor of shape (batch, 32).
#   kl_tolerance: float (0.5 in the official code).   z_size: integer (32).
# Returns:
#   loss, reconstruction_loss, kl_loss: three tensors with one number each.
def vae_loss(images, reconstruction, mu, logvar, kl_tolerance, z_size):
    # Official: vae/vae.py line 66 — squared error of every pixel. Shape (batch, 3, 64, 64).
    squared_error = (images - reconstruction) ** 2
    # Official: vae/vae.py lines 65-68 — sum over the pixels of each image. Shape (batch,).
    reconstruction_loss_per_image = torch.sum(squared_error, dim=(1, 2, 3))
    # Official: vae/vae.py line 69 — average over the images in the batch. One number.
    reconstruction_loss = reconstruction_loss_per_image.mean()
    # Official: vae/vae.py lines 72-75 — KL divergence of each image, summed over its 32 latent numbers.
    # kl_per_image has shape (batch,): one number per image.
    kl_per_image = -0.5 * torch.sum(1 + logvar - mu ** 2 - torch.exp(logvar), dim=1)
    # Official: vae/vae.py line 76 — the KL may not go below kl_tolerance * z_size = 0.5 * 32 = 16.
    kl_floor = kl_tolerance * z_size
    # Apply the floor to each image separately. Shape (batch,).
    kl_per_image = torch.clamp(kl_per_image, min=kl_floor)
    # Official: vae/vae.py line 77 — average over the images in the batch. One number.
    kl_loss = kl_per_image.mean()
    # Official: vae/vae.py line 79 — the total loss is the sum of the two parts.
    loss = reconstruction_loss + kl_loss
    # Give the three numbers back.
    return loss, reconstruction_loss, kl_loss


# What it does:
#   Turns uint8 frames (height, width, channels) into the float tensor the VAE expects.
# Inputs:
#   frames: uint8 numpy array of shape (batch, 64, 64, 3) with values 0..255.
# Returns:
#   float tensor of shape (batch, 3, 64, 64) with values in [0, 1].
def frames_to_tensor(frames):
    # Turn the numpy array into a tensor of shape (batch, 64, 64, 3).
    # np.array makes a copy, because PyTorch needs an array it is allowed to write to.
    frames_tensor = torch.from_numpy(np.array(frames))
    # Official: vae_train.py line 89 — scale the pixels from 0..255 to floats in [0, 1].
    frames_float = frames_tensor.float() / 255.0
    # Move the channels first, as PyTorch convolutions expect: shape (batch, 3, 64, 64).
    images = frames_float.permute(0, 3, 1, 2)
    # Give the images back.
    return images


# What it does:
#   Loads a trained VAE from the checkpoint written by scripts/02_train_vae.py.
# Inputs:
#   path: string, the checkpoint file (vae.pt).   device: the torch.device to load onto.
# Returns:
#   vae: the ConvVAE with the trained weights, on the device.
def load_vae(path, device):
    # Read the checkpoint (weights and config) onto the device.
    checkpoint = torch.load(path, map_location=device)
    # Build a VAE with the same latent size as the saved one.
    vae = ConvVAE(z_size=checkpoint["vae_config"]["z_size"])
    # Copy the trained weights into it.
    vae.load_state_dict(checkpoint["state_dict"])
    # Move it to the device and give it back.
    vae = vae.to(device)
    return vae
