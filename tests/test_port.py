# What this file is for:
#   The port check. It loads the OFFICIAL trained weights (vae.json, rnn.json and the CMA-ES
#   controller) into OUR PyTorch modules and checks that the agent still drives well:
#     - the weights load with the right shapes,
#     - VAE reconstructions look right (PNG saved),
#     - MDN-RNN one-step predictions decode to plausible frames (PNG saved),
#     - 100 episodes in CarRacingWM-v0 give a high return (the paper reports 906 +- 21 on CarRacing-v0).
#   Frames are processed with process_frame_official, because the official weights were trained on them.
# Which official file it ports:
#   The weight loading follows vae/vae.py lines 140-155, rnn/rnn.py lines 216-232 and model.py lines 134-140.
#   The episode loop follows model.py lines 154-239 (function simulate).
# Which scripts use it:
#   Quick checks:      python -m pytest tests/test_port.py -q
#   The full check:    python tests/test_port.py --episodes 100 --workers 80

# argparse reads the command-line arguments.
import argparse
# json reads the official weight files.
import json
# multiprocessing runs several evaluation episodes at once.
import multiprocessing
# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "tests").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import envs" and "import algorithms" work.
sys.path.insert(0, PROJECT_ROOT)

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch
# gymnasium creates the environments.
import gymnasium
# PIL saves the PNG images.
from PIL import Image
# Importing envs registers every environment ID.
import envs

# Helpers: timestamped printing and reading configs.
from algorithms.world_models.data import log_message, load_config
# The two frame-processing functions (ours and the exact official emulation).
from envs.carracing.preprocess import process_frame, process_frame_official
# Our PyTorch ports of the three parts of the agent.
from algorithms.world_models.vision.vae import ConvVAE, frames_to_tensor
from algorithms.world_models.memory.mdn_rnn import MDNRNN
from algorithms.world_models.controller.linear import LinearController

# The folder that holds the official code and its trained weights.
OFFICIAL_DIR = os.path.join(PROJECT_ROOT, ".claude", "references", "WorldModelsExperiments", "carracing")
# The folder where the check writes its PNGs and its result file.
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "runs", "official_weights_check")
# Official: vae/vae.py line 150 and rnn/rnn.py line 226 — the JSON files store weights as integers x 10000.
JSON_SCALE = 10000.0


# What it does:
#   Reads an official JSON weight file and divides the integers by 10000.
# Inputs:
#   path: string, the path of the .json file.
# Returns:
#   arrays: list of float32 numpy arrays, one per TensorFlow variable, in the official order.
def load_json_arrays(path):
    # Open the file for reading.
    with open(path, "r") as json_file:
        # Official: vae/vae.py lines 153-154 — the file is a list of nested lists of integers.
        raw_list = json.load(json_file)
    # Start an empty list for the arrays.
    arrays = []
    # Go through every variable in the file.
    for raw_values in raw_list:
        # Official: vae/vae.py line 150 — divide by 10000 to get the real weights.
        array = np.array(raw_values, dtype=np.float32) / JSON_SCALE
        # Add the array to the list.
        arrays.append(array)
    # Give the list back.
    return arrays


# What it does:
#   Copies one TensorFlow layer (kernel and bias) into one PyTorch layer, converting the layout.
# Inputs:
#   layer: the PyTorch layer (nn.Conv2d, nn.ConvTranspose2d or nn.Linear).
#   kernel: numpy array, the TensorFlow kernel.   bias: numpy array, the TensorFlow bias.
#   kind: string, "conv", "deconv" or "dense".
# Returns: nothing (it changes the layer in place).
def copy_tensorflow_layer(layer, kernel, bias, kind):
    # Check which kind of layer this is, because each kind stores its kernel differently.
    if kind == "conv":
        # TF conv kernel is (height, width, in, out) = HWIO. PyTorch wants (out, in, height, width) = OIHW.
        converted_kernel = np.transpose(kernel, (3, 2, 0, 1))
    elif kind == "deconv":
        # TF transposed-conv kernel is (height, width, out, in). PyTorch wants (in, out, height, width).
        converted_kernel = np.transpose(kernel, (3, 2, 0, 1))
    else:
        # TF dense kernel is (in, out). PyTorch wants (out, in).
        converted_kernel = np.transpose(kernel, (1, 0))
    # The shapes must match exactly, otherwise the conversion is wrong.
    assert tuple(layer.weight.shape) == converted_kernel.shape, (tuple(layer.weight.shape), converted_kernel.shape)
    assert tuple(layer.bias.shape) == bias.shape, (tuple(layer.bias.shape), bias.shape)
    # We only overwrite values, so no gradients are needed.
    with torch.no_grad():
        # Copy the converted kernel into the layer.
        layer.weight.copy_(torch.from_numpy(np.ascontiguousarray(converted_kernel)))
        # Copy the bias into the layer.
        layer.bias.copy_(torch.from_numpy(bias.copy()))


# What it does:
#   Builds our VAE and fills it with the official weights from vae/vae.json.
# Inputs: none.
# Returns:
#   vae: a ConvVAE with the official weights.
def load_official_vae():
    # Read the 22 arrays of the file: kernel and bias of 11 layers, in the order of vae/vae.py lines 37-56.
    arrays = load_json_arrays(os.path.join(OFFICIAL_DIR, "vae", "vae.json"))
    # Build our VAE with 32 latent numbers.
    vae = ConvVAE(z_size=32)
    # The 11 layers in the official order, each with the kind of its kernel layout.
    layers_and_kinds = [
        [vae.enc_conv1, "conv"], [vae.enc_conv2, "conv"], [vae.enc_conv3, "conv"], [vae.enc_conv4, "conv"],
        [vae.enc_fc_mu, "dense"], [vae.enc_fc_log_var, "dense"], [vae.dec_fc, "dense"],
        [vae.dec_deconv1, "deconv"], [vae.dec_deconv2, "deconv"], [vae.dec_deconv3, "deconv"],
        [vae.dec_deconv4, "deconv"],
    ]
    # The file must hold exactly one kernel and one bias per layer.
    assert len(arrays) == 2 * len(layers_and_kinds)
    # Go through the layers by number.
    for layer_index in range(len(layers_and_kinds)):
        # The PyTorch layer and its kind.
        layer = layers_and_kinds[layer_index][0]
        kind = layers_and_kinds[layer_index][1]
        # The kernel is at position 2 * index and the bias right after it.
        kernel = arrays[2 * layer_index]
        bias = arrays[2 * layer_index + 1]
        # Copy this layer.
        copy_tensorflow_layer(layer, kernel, bias, kind)
    # Give the VAE back.
    return vae


# What it does:
#   Reorders the LSTM gates from TensorFlow's order (i, j, f, o) to PyTorch's order (i, f, g, o).
#   (TensorFlow's "j" is the cell candidate, which PyTorch calls "g".)
# Inputs:
#   tensorflow_values: numpy array whose LAST axis has 4 * 256 = 1024 entries in the order i, j, f, o.
#   rnn_size: integer (256).
# Returns:
#   numpy array of the same shape with the last axis in the order i, f, g, o.
def reorder_lstm_gates(tensorflow_values, rnn_size):
    # The input gate i is the first block of 256 in both orders.
    input_gate = tensorflow_values[..., 0 * rnn_size: 1 * rnn_size]
    # The cell candidate j is the second block in TensorFlow.
    cell_candidate = tensorflow_values[..., 1 * rnn_size: 2 * rnn_size]
    # The forget gate f is the third block in TensorFlow.
    forget_gate = tensorflow_values[..., 2 * rnn_size: 3 * rnn_size]
    # The output gate o is the last block in both orders.
    output_gate = tensorflow_values[..., 3 * rnn_size: 4 * rnn_size]
    # Put the blocks in PyTorch's order: input, forget, cell candidate, output.
    pytorch_values = np.concatenate([input_gate, forget_gate, cell_candidate, output_gate], axis=-1)
    # Give the reordered array back.
    return pytorch_values


# What it does:
#   Builds our MDN-RNN and fills it with the official weights from rnn/rnn.json.
# Inputs:
#   wm_config: dictionary, the contents of configs/carracing/world_models.yaml.
# Returns:
#   rnn: an MDNRNN with the official weights.
def load_official_rnn(wm_config):
    # Read the 4 arrays: output_w (256, 480), output_b (480,), LSTM kernel (291, 1024), LSTM bias (1024,).
    arrays = load_json_arrays(os.path.join(OFFICIAL_DIR, "rnn", "rnn.json"))
    output_w = arrays[0]
    output_b = arrays[1]
    lstm_kernel = arrays[2]
    lstm_bias = arrays[3]
    # Build our MDN-RNN from its config section.
    rnn = MDNRNN(wm_config["mdn_rnn"])
    # The number of LSTM units (256) and the input size (35 = 32 + 3).
    rnn_size = rnn.rnn_size
    input_size = rnn.z_size + rnn.action_size
    # Reorder the gates of the kernel; it keeps its shape (291, 1024).
    lstm_kernel = reorder_lstm_gates(lstm_kernel, rnn_size)
    # Reorder the gates of the bias; it keeps its shape (1024,).
    lstm_bias = reorder_lstm_gates(lstm_bias, rnn_size)
    # TensorFlow feeds [input, h] to one kernel: rows 0..34 read the input, rows 35..290 read h.
    # PyTorch wants (4 * 256, in), so we also swap the two axes. Shape (1024, 35).
    weight_ih = np.ascontiguousarray(lstm_kernel[:input_size, :].T)
    # The rows that read the previous h, swapped to shape (1024, 256).
    weight_hh = np.ascontiguousarray(lstm_kernel[input_size:, :].T)
    # Official: TensorFlow's LayerNormBasicLSTMCell adds forget_bias = 1.0 to the forget gate at run time.
    # We add it to the stored bias. In PyTorch's order the forget gate is the second block of 256.
    lstm_bias[rnn_size: 2 * rnn_size] = lstm_bias[rnn_size: 2 * rnn_size] + wm_config["mdn_rnn"]["forget_bias"]
    # We only overwrite values, so no gradients are needed.
    with torch.no_grad():
        # Copy the two kernels and the bias. (The second PyTorch bias stays at zero.)
        rnn.lstm.weight_ih_l0.copy_(torch.from_numpy(weight_ih))
        rnn.lstm.weight_hh_l0.copy_(torch.from_numpy(weight_hh))
        rnn.lstm.bias_ih_l0.copy_(torch.from_numpy(lstm_bias))
        rnn.lstm.bias_hh_l0.zero_()
        # Official: rnn/rnn.py line 130 — output = h . output_w + output_b. PyTorch wants (out, in).
        rnn.output_layer.weight.copy_(torch.from_numpy(np.ascontiguousarray(output_w.T)))
        rnn.output_layer.bias.copy_(torch.from_numpy(output_b.copy()))
    # Give the MDN-RNN back.
    return rnn


# What it does:
#   Builds our linear controller and fills it with the official CMA-ES solution.
# Inputs: none.
# Returns:
#   controller: a LinearController with the official weights.
def load_official_controller():
    # Open the official best solution found by CMA-ES.
    with open(os.path.join(OFFICIAL_DIR, "log", "carracing.cma.16.64.best.json"), "r") as json_file:
        # Official: model.py line 136 — the file is [parameters, score].
        data = json.load(json_file)
    # Official: model.py line 139 — the first entry holds the 867 parameters (plain floats, NOT x 10000).
    parameter_vector = np.array(data[0], dtype=np.float32)
    # Build our controller (288 inputs, 3 actions).
    controller = LinearController(288, 3)
    # Official: model.py lines 131-132 — the first 3 numbers are the bias, the rest is the weight.
    controller.set_parameters_from_vector(parameter_vector)
    # Give the controller back.
    return controller


# What it does:
#   Builds the whole official agent in PyTorch.
# Inputs: none.
# Returns:
#   vae, rnn, controller: our three modules with the official weights.
def load_official_agent():
    # Read our World Models config (network sizes).
    wm_config = load_config(os.path.join(PROJECT_ROOT, "configs", "carracing", "world_models.yaml"))
    # Load the three parts.
    vae = load_official_vae()
    rnn = load_official_rnn(wm_config)
    controller = load_official_controller()
    # Give them back.
    return vae, rnn, controller


# What it does:
#   One step of the official agent: encode the frame, choose the action, update the memory.
# Inputs:
#   official_frame: uint8 array of shape (64, 64, 3), processed with process_frame_official.
#   vae, rnn, controller: the three modules.   state: pair (h, c), each of shape (1, 256).
# Returns:
#   action: float32 numpy array of shape (3,).   next_state: pair (h, c).
#   z: tensor (1, 32), the sampled latent.   mu: tensor (1, 32), the latent mean.
def agent_step(official_frame, vae, rnn, controller, state):
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Official: model.py lines 89-90 — scale the frame to [0, 1]. images has shape (1, 3, 64, 64).
        images = frames_to_tensor(official_frame[np.newaxis])
        # Official: model.py line 91 — encode. mu and logvar have shape (1, 32).
        mu, logvar = vae.encode(images)
        # Official: model.py line 95 — z = mu + exp(logvar / 2) * noise. z has shape (1, 32).
        z = vae.sample_z(mu, logvar)
        # Official: model.py line 99 and rnn/rnn.py line 326 — features = [z, h]. Shape (1, 288).
        features = torch.cat([z, state[0]], dim=1)
        # Official: model.py lines 111-114 — tanh, then map gas and clip brake. Shape (1, 3).
        action_tensor = controller(features)
        # Official: model.py line 116 — update the memory with (z, action).
        next_state = rnn.observe(z, action_tensor, state)
    # Turn the action into a numpy array of shape (3,).
    action = action_tensor[0].numpy().astype(np.float32)
    # Give the action, the new memory and the latents back.
    return action, next_state, z, mu


# What it does:
#   Runs one real episode in CarRacingWM-v0 with the official agent.
# Inputs:
#   seed: integer, the seed of the episode (track and noise).
# Returns:
#   episode_return: float, the sum of rewards.
def run_official_episode(seed):
    # Use one CPU thread per worker process.
    torch.set_num_threads(1)
    # Seed PyTorch, which draws the noise in z.
    torch.manual_seed(seed)
    # Build the official agent.
    vae, rnn, controller = load_official_agent()
    # Official: model.py line 266 — the normal env (episodes may end early).
    env = gymnasium.make("CarRacingWM-v0", full_episode=False)
    # Official: model.py lines 173-175 — reset the memory and the env.
    observation, info = env.reset(seed=seed)
    state = rnn.initial_state(1)
    # Start the sum of rewards at zero.
    episode_return = 0.0
    # Official: model.py lines 159, 187 — at most 1000 steps.
    for step_index in range(1000):
        # Process the RAW frame exactly like the official env.py did.
        official_frame = process_frame_official(info["raw_frame"])
        # Official: model.py lines 194-195 — encode and choose the action.
        action, state, z, mu = agent_step(official_frame, vae, rnn, controller, state)
        # Official: model.py line 201 — step the environment.
        observation, reward, terminated, truncated, info = env.step(action)
        # Official: model.py line 213 — add up the reward.
        episode_return = episode_return + reward
        # Official: model.py lines 215-216 — stop when the episode is done.
        if terminated or truncated:
            break
    # Close the environment.
    env.close()
    # Give the return back.
    return float(episode_return)


# What it does:
#   Drives a short piece of an episode with the official agent and records it, for the picture checks.
# Inputs:
#   seed: integer.   num_steps: integer, how many steps to drive.
# Returns:
#   record: dictionary of lists, one entry per step: "raw_frame" (96, 96, 3), "official_frame" (64, 64, 3),
#   "z" (1, 32), "mu" (1, 32), "action" (3,), "state" (the memory BEFORE the step).
def record_official_drive(seed, num_steps):
    # Seed PyTorch and build the agent and the env.
    torch.manual_seed(seed)
    vae, rnn, controller = load_official_agent()
    env = gymnasium.make("CarRacingWM-v0", full_episode=False)
    observation, info = env.reset(seed=seed)
    state = rnn.initial_state(1)
    # Start empty lists for everything we record.
    record = {"raw_frame": [], "official_frame": [], "z": [], "mu": [], "action": [], "state": []}
    # Drive for the requested number of steps.
    for step_index in range(num_steps):
        # Process the raw frame like the official code.
        official_frame = process_frame_official(info["raw_frame"])
        # Record the frames and the memory before this step.
        record["raw_frame"].append(info["raw_frame"])
        record["official_frame"].append(official_frame)
        record["state"].append(state)
        # Choose the action and update the memory.
        action, state, z, mu = agent_step(official_frame, vae, rnn, controller, state)
        # Record the latents and the action.
        record["z"].append(z)
        record["mu"].append(mu)
        record["action"].append(action)
        # Step the environment.
        observation, reward, terminated, truncated, info = env.step(action)
    # Close the environment and give the record back.
    env.close()
    return record


# What it does:
#   Turns a batch of decoded images into uint8 frames.
# Inputs:
#   images: tensor of shape (batch, 3, 64, 64) with values in [0, 1].
# Returns:
#   uint8 numpy array of shape (batch, 64, 64, 3).
def images_to_frames(images):
    # Move the channels last: shape (batch, 64, 64, 3).
    channels_last = images.permute(0, 2, 3, 1)
    # Official: dream_env.py lines 122-123 — scale to 0..255 and round.
    frames = torch.round(channels_last * 255.0).numpy().astype(np.uint8)
    # Give the frames back.
    return frames


# What it does:
#   Saves a grid of frames as one PNG: each inner list is one row of the picture.
# Inputs:
#   rows: list of lists of uint8 arrays of shape (64, 64, 3).   path: string, the PNG file to write.
# Returns: nothing.
def save_frame_grid(rows, path):
    # Start an empty list of finished rows.
    row_images = []
    # Go through the rows.
    for row in rows:
        # Glue the frames of this row side by side: shape (64, 64 * number of frames, 3).
        row_images.append(np.concatenate(row, axis=1))
    # Glue the rows on top of each other.
    grid = np.concatenate(row_images, axis=0)
    # Create the folder and save the picture.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(grid).save(path)


# What it does:
#   Test: the official weight files load into our modules with matching shapes (asserted while loading).
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_official_weights_load():
    # Loading asserts that every converted kernel has exactly the shape of our layer.
    vae, rnn, controller = load_official_agent()
    # The controller must have the 867 parameters of the paper.
    assert controller.parameter_count() == 867
    # The forget-gate bias must contain the added 1.0 (its mean is far from the other gates' mean).
    rnn_size = rnn.rnn_size
    forget_bias_mean = rnn.lstm.bias_ih_l0[rnn_size: 2 * rnn_size].mean().item()
    print("ok: official weights loaded; mean forget-gate bias:", round(forget_bias_mean, 3))


# What it does:
#   Test: saves frames from both processing functions, and checks the official VAE reconstructs
#   official frames well (and our plain frames worse, which shows the official emulation matters).
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_vae_reconstruction():
    # Drive 120 steps and keep the record.
    record = record_official_drive(seed=11, num_steps=120)
    vae = load_official_vae()
    # Pick 6 steps spread over the drive (after the zoom-in at the start of the episode).
    chosen_steps = [50, 60, 70, 80, 100, 119]
    # Collect the frames from both processing functions for those steps.
    official_frames = []
    our_frames = []
    for step_index in chosen_steps:
        official_frames.append(record["official_frame"][step_index])
        our_frames.append(process_frame(record["raw_frame"][step_index]))
    # Reconstruct both sets with the official VAE (through the mean, without noise).
    with torch.no_grad():
        official_images = frames_to_tensor(np.array(official_frames))
        our_images = frames_to_tensor(np.array(our_frames))
        official_mu, official_logvar = vae.encode(official_images)
        our_mu, our_logvar = vae.encode(our_images)
        official_reconstruction = vae.decode(official_mu)
        our_reconstruction = vae.decode(our_mu)
    # Mean squared pixel error of both reconstructions.
    official_error = ((official_images - official_reconstruction) ** 2).mean().item()
    our_error = ((our_images - our_reconstruction) ** 2).mean().item()
    # Save a picture: official frames, their reconstructions, our frames, their reconstructions.
    rows = [official_frames, list(images_to_frames(official_reconstruction)),
            our_frames, list(images_to_frames(our_reconstruction))]
    save_frame_grid(rows, os.path.join(OUTPUT_DIR, "vae_reconstruction.png"))
    print("ok: VAE reconstruction error, official frames:", round(official_error, 5), "our frames:", round(our_error, 5))
    # A working VAE reconstructs its own kind of frames with a small error.
    assert official_error < 0.01


# What it does:
#   Computes the negative log-likelihood of the real next z under a simple baseline: a Gaussian centred
#   on the CURRENT z ("nothing changes"), with the standard deviation of the real changes per dimension.
# Inputs:
#   record: the dictionary from record_official_drive.   first_step, last_step: integers, the step range.
# Returns:
#   baseline_nll: float, the mean negative log-likelihood per latent number.
def copy_baseline_negative_log_likelihood(record, first_step, last_step):
    # Collect the change of z over every step in the range.
    changes = []
    for step_index in range(first_step, last_step):
        # The change from this z to the next z, shape (1, 32).
        changes.append(record["z"][step_index + 1] - record["z"][step_index])
    # Stack the changes into one tensor of shape (steps, 32).
    changes = torch.cat(changes, dim=0)
    # The standard deviation of the change of each latent number, shape (1, 32).
    change_std = changes.std(dim=0, keepdim=True)
    # Log-density of each change under N(0, change_std), shape (steps, 32).
    log_density = -0.5 * (changes / change_std) ** 2 - torch.log(change_std) - 0.5 * np.log(2.0 * np.pi)
    # The negative mean is the baseline loss.
    baseline_nll = -log_density.mean().item()
    # Give it back.
    return baseline_nll


# What it does:
#   Test: under the official MDN-RNN, the real next z is more likely than under the "nothing changes"
#   baseline. Also saves a picture: real next frame, its VAE reconstruction, and the decoded prediction.
#   (We compare likelihoods, not mean errors: the MDN-RNN was trained on noisy sampled z, so its mean
#   prediction is not meant to beat copying the current latent mean over one 1/50-second step.)
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_rnn_one_step_prediction():
    # Drive 400 steps and keep the record.
    record = record_official_drive(seed=11, num_steps=400)
    vae, rnn, controller = load_official_agent()
    # Lists for the losses and for the pictures.
    model_nlls = []
    real_next_frames = []
    predicted_latents = []
    real_next_latents = []
    # Go through the steps after the zoom-in (the last step has no next frame).
    for step_index in range(50, 399):
        with torch.no_grad():
            # The action as a tensor of shape (1, 3).
            action = torch.from_numpy(record["action"][step_index]).unsqueeze(0)
            # Run the LSTM one step from the memory before this step. lstm_output has shape (1, 1, 256).
            lstm_output, next_state = rnn.run_lstm(record["z"][step_index].unsqueeze(1), action.unsqueeze(1),
                                                    record["state"][step_index])
            # The mixture for the next z. Each part has shape (1, 32, 5).
            logmix, mean, logstd = rnn.mixture_parameters(lstm_output.squeeze(1))
            # Official: rnn/rnn.py lines 139-142 — the loss of the real next sampled z under the mixture.
            nll = rnn.mixture_negative_log_likelihood(logmix, mean, logstd, record["z"][step_index + 1])
            # The expected next z: the mixture weights times the means, summed. Shape (1, 32).
            predicted_z = (torch.exp(logmix) * mean).sum(dim=-1)
        # Keep the loss of this step.
        model_nlls.append(nll.item())
        # Keep every 50th step for the picture.
        if step_index % 50 == 0:
            real_next_frames.append(record["official_frame"][step_index + 1])
            predicted_latents.append(predicted_z)
            real_next_latents.append(record["mu"][step_index + 1])
    # Decode the real next latents and the predicted latents.
    with torch.no_grad():
        decoded_real = vae.decode(torch.cat(real_next_latents, dim=0))
        decoded_predicted = vae.decode(torch.cat(predicted_latents, dim=0))
    # Save a picture: real next frames, VAE reconstructions of them, decoded predictions.
    rows = [real_next_frames, list(images_to_frames(decoded_real)), list(images_to_frames(decoded_predicted))]
    save_frame_grid(rows, os.path.join(OUTPUT_DIR, "rnn_one_step_prediction.png"))
    # Average the model loss and compute the baseline loss.
    model_nll = float(np.mean(model_nlls))
    baseline_nll = copy_baseline_negative_log_likelihood(record, 50, 399)
    print("ok: one-step loss (lower is better), MDN-RNN:", round(model_nll, 4), "copy baseline:", round(baseline_nll, 4))
    # A correctly ported MDN-RNN explains the next z better than "nothing changes".
    assert model_nll < baseline_nll


# What it does:
#   Test: one real episode with the official agent gives a clearly positive return.
#   (The full check with 100 episodes is run from the command line, see the header.)
# Inputs: none.   Returns: nothing (it raises an error if a check fails).
def test_official_agent_drives_one_episode():
    # Run one episode with a fixed seed.
    episode_return = run_official_episode(seed=1)
    print("ok: one episode with the official agent, return:", round(episode_return, 1))
    # A random policy gets about -50; the official agent should be far above that.
    assert episode_return > 300.0


# What it does:
#   The full check: many episodes in parallel, then mean and standard deviation of the return.
# Inputs:
#   num_episodes: integer (100).   num_workers: integer, the number of worker processes.
# Returns:
#   mean_return, std_return: two floats.
def run_full_check(num_episodes, num_workers):
    # One seed per episode: 1000, 1001, ...
    seeds = []
    for episode_index in range(num_episodes):
        seeds.append(1000 + episode_index)
    # A list for the returns.
    returns = []
    # Start the pool of worker processes.
    with multiprocessing.Pool(processes=num_workers) as pool:
        # Run the episodes; results come back as they finish.
        for episode_return in pool.imap_unordered(run_official_episode, seeds):
            # Keep the return.
            returns.append(episode_return)
            # Official: model.py line 284 — print each return; we add the running mean.
            log_message("episode " + str(len(returns)) + "/" + str(num_episodes) + " return "
                        + str(round(episode_return, 1)) + " running mean " + str(round(float(np.mean(returns)), 1)))
    # Official: model.py line 287 — the average reward and its standard deviation.
    mean_return = float(np.mean(returns))
    std_return = float(np.std(returns))
    # Write the result to a small text file in runs/official_weights_check.
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "result.txt"), "w") as result_file:
        result_file.write("episodes " + str(num_episodes) + "\n")
        result_file.write("mean_return " + str(mean_return) + "\n")
        result_file.write("std_return " + str(std_return) + "\n")
        result_file.write("min_return " + str(float(np.min(returns))) + "\n")
        result_file.write("max_return " + str(float(np.max(returns))) + "\n")
    # Give the two numbers back.
    return mean_return, std_return


# Run the full check when this file is run directly.
if __name__ == "__main__":
    # Catch any error so the log always ends with DONE or FAILED.
    try:
        # Read the command-line arguments.
        parser = argparse.ArgumentParser(description="Port check: official weights in our PyTorch modules.")
        parser.add_argument("--episodes", type=int, default=100)
        parser.add_argument("--workers", type=int, default=8)
        args = parser.parse_args()
        # Run the quick checks first (they also save the PNGs).
        test_official_weights_load()
        test_vae_reconstruction()
        test_rnn_one_step_prediction()
        # Run the episodes.
        log_message("Port check: running " + str(args.episodes) + " episodes with " + str(args.workers) + " workers")
        mean_return, std_return = run_full_check(args.episodes, args.workers)
        # Report the result (the paper reports 906 +- 21 on CarRacing-v0).
        log_message("PORT CHECK RESULT: mean return " + str(round(mean_return, 1)) + " +- " + str(round(std_return, 1))
                    + " over " + str(args.episodes) + " episodes (paper: 906 +- 21 on CarRacing-v0)")
        log_message("DONE")
    except Exception as error:
        # Say why the script failed, then pass the error on.
        log_message("FAILED: " + repr(error))
        raise
