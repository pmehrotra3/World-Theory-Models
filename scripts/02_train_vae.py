# What this file is for:
#   Stage 2 of the pipeline: train the VAE (the vision model V) on the collected frames.
#   It saves the trained VAE, a CSV log of the losses, and a PNG of reconstructions.
# Which official file it ports:
#   Port of WorldModelsExperiments/carracing/vae_train.py.
# Which scripts use it:
#   Run it directly:  python scripts/02_train_vae.py --env cheetah_run
#   Its output (vae.pt) is read by scripts/03_encode.py and every later stage.

# argparse reads the command-line arguments.
import argparse
# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys
# time measures how long training takes.
import time

# Find the project root folder (the folder above "scripts").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works.
sys.path.insert(0, PROJECT_ROOT)

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors, neural networks and optimizers.
import torch
# PIL saves the PNG image.
from PIL import Image

# Helpers: timestamped printing, configs, episode files, the train/held-out split and the device choice.
from algorithms.world_models.data import log_message, load_config, save_config, load_episode
from algorithms.world_models.data import list_episode_files, split_episode_files, pick_device
# The VAE and its loss.
from algorithms.world_models.vision.vae import ConvVAE, vae_loss


# What it does:
#   Loads the frames of many episodes into one big array.
# Inputs:
#   paths: list of strings, the episode files to load.   label: string used in the progress lines.
# Returns:
#   frames: uint8 tensor of shape (total_frames, 64, 64, 3).
def load_frames(paths, label):
    # A list that will hold the frames of each episode.
    frame_list = []
    # Go through the episode files by number.
    for file_index in range(len(paths)):
        # Official: vae_train.py line 48 — read the "obs" array of this episode, shape (1000, 64, 64, 3).
        episode = load_episode(paths[file_index])
        # Keep the frames.
        frame_list.append(episode["obs"])
        # Official: vae_train.py lines 56-57 — report progress every 100 files.
        if (file_index + 1) % 100 == 0:
            log_message("loaded " + label + " file " + str(file_index + 1) + "/" + str(len(paths)))
    # Official: vae_train.py lines 44-55 — put all frames in one array, shape (total_frames, 64, 64, 3).
    frames = np.concatenate(frame_list, axis=0)
    # Turn the array into a uint8 tensor (it stays on the CPU; batches are moved to the device later).
    frames_tensor = torch.from_numpy(frames)
    # Give the frames back.
    return frames_tensor


# What it does:
#   Turns a batch of uint8 frames into the float images the VAE expects, on the training device.
# Inputs:
#   frames: uint8 tensor of shape (batch, 64, 64, 3).   device: the torch.device to compute on.
# Returns:
#   images: float tensor of shape (batch, 3, 64, 64) with values in [0, 1], on the device.
def frames_to_images(frames, device):
    # Move the batch to the device (GPU or CPU).
    frames_on_device = frames.to(device)
    # Official: vae_train.py line 89 — scale the pixels from 0..255 to floats in [0, 1].
    frames_float = frames_on_device.float() / 255.0
    # Move the channels first, as PyTorch convolutions expect: shape (batch, 3, 64, 64).
    images = frames_float.permute(0, 3, 1, 2)
    # Give the images back.
    return images


# What it does:
#   Measures the loss on held-out frames (no training).
# Inputs:
#   vae: the VAE.   heldout_frames: uint8 tensor (N, 64, 64, 3).   vae_config: the "vae" config section.
#   device: the torch.device.
# Returns:
#   three floats: mean total loss, mean reconstruction loss, mean KL loss.
def evaluate_heldout(vae, heldout_frames, vae_config, device):
    # Lists for the losses of each batch.
    losses = []
    reconstruction_losses = []
    kl_losses = []
    # The batch size is the same as in training.
    batch_size = vae_config["batch_size"]
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Go through the held-out frames in batches.
        for start in range(0, len(heldout_frames) - batch_size + 1, batch_size):
            # Take one batch and turn it into images of shape (batch, 3, 64, 64).
            images = frames_to_images(heldout_frames[start: start + batch_size], device)
            # Run the VAE.
            reconstruction, mu, logvar = vae(images)
            # Compute the official loss.
            loss, reconstruction_loss, kl_loss = vae_loss(images, reconstruction, mu, logvar,
                                                          vae_config["kl_tolerance"], vae_config["z_size"])
            # Keep the three numbers.
            losses.append(loss.item())
            reconstruction_losses.append(reconstruction_loss.item())
            kl_losses.append(kl_loss.item())
    # Give the averages back.
    return float(np.mean(losses)), float(np.mean(reconstruction_losses)), float(np.mean(kl_losses))


# What it does:
#   Saves the VAE weights and the config it was built with.
# Inputs:
#   vae: the VAE.   vae_config: the "vae" config section.   path: string, the checkpoint file.
# Returns: nothing.
def save_checkpoint(vae, vae_config, path):
    # Collect the weights and the config in one dictionary.
    checkpoint = {"state_dict": vae.state_dict(), "vae_config": vae_config}
    # Write to a temporary file first, so a crash never leaves a half-written checkpoint.
    torch.save(checkpoint, path + ".tmp")
    # Rename the finished file to its final name.
    os.replace(path + ".tmp", path)


# What it does:
#   Trains the VAE for one epoch (one pass over all training frames).
# Inputs:
#   vae, optimizer: the model and its Adam optimizer.   train_frames: uint8 tensor (N, 64, 64, 3).
#   vae_config: the "vae" config section.   device: the torch.device.
#   step: integer, the number of training steps done so far.   log_file: the open CSV log file.
#   checkpoint_path: string, where to save the VAE every 5000 steps.
# Returns:
#   step: integer, the number of training steps done after this epoch.
def train_one_epoch(vae, optimizer, train_frames, vae_config, device, step, log_file, checkpoint_path):
    # The batch size (official: 100).
    batch_size = vae_config["batch_size"]
    # Official: vae_train.py line 69 — the number of whole batches in the dataset.
    num_batches = len(train_frames) // batch_size
    # Official: vae_train.py line 85 — shuffle the dataset every epoch. We shuffle the frame numbers instead
    # of the 12 GB array itself, which gives the same batches without copying the data.
    order = torch.randperm(len(train_frames))
    # Official: vae_train.py line 86 — go through the batches.
    for batch_index in range(num_batches):
        # Official: vae_train.py line 87 — the frame numbers of this batch, shape (100,).
        batch_order = order[batch_index * batch_size: (batch_index + 1) * batch_size]
        # Official: vae_train.py line 89 — the batch as float images, shape (100, 3, 64, 64).
        images = frames_to_images(train_frames[batch_order], device)
        # Run the VAE: reconstruction (100, 3, 64, 64), mu and logvar (100, 32).
        reconstruction, mu, logvar = vae(images)
        # Official: vae/vae.py lines 65-79 — the loss.
        loss, reconstruction_loss, kl_loss = vae_loss(images, reconstruction, mu, logvar,
                                                      vae_config["kl_tolerance"], vae_config["z_size"])
        # Clear the old gradients.
        optimizer.zero_grad()
        # Compute the new gradients.
        loss.backward()
        # Official: vae/vae.py lines 83-87 — one Adam step (no gradient clipping).
        optimizer.step()
        # Count this step.
        step = step + 1
        # Official: vae_train.py lines 97-98 — report every 500 steps.
        if step % 500 == 0:
            log_message("step " + str(step) + " loss " + str(round(loss.item(), 3)) + " recon "
                        + str(round(reconstruction_loss.item(), 3)) + " kl " + str(round(kl_loss.item(), 3)))
            log_file.write(str(step) + ",train," + str(loss.item()) + "," + str(reconstruction_loss.item())
                           + "," + str(kl_loss.item()) + "\n")
            log_file.flush()
        # Official: vae_train.py lines 99-100 — save the model every 5000 steps.
        if step % 5000 == 0:
            save_checkpoint(vae, vae_config, checkpoint_path)
    # Give the step counter back.
    return step


# What it does:
#   Saves a PNG with held-out frames (top row) and their reconstructions (bottom row).
# Inputs:
#   vae: the trained VAE.   heldout_frames: uint8 tensor (N, 64, 64, 3).   device: the torch.device.
#   path: string, the PNG file to write.
# Returns: nothing.
def save_reconstructions(vae, heldout_frames, device, path):
    # Pick 10 frames spread evenly over the held-out frames.
    chosen = torch.linspace(100, len(heldout_frames) - 1, 10).long()
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # The chosen frames as images, shape (10, 3, 64, 64).
        images = frames_to_images(heldout_frames[chosen], device)
        # Encode them; we decode the mean (no noise) to see the best reconstruction.
        mu, logvar = vae.encode(images)
        reconstruction = vae.decode(mu)
    # Turn the reconstructions back into uint8 frames, shape (10, 64, 64, 3).
    reconstruction_frames = torch.round(reconstruction.permute(0, 2, 3, 1) * 255.0).cpu().numpy().astype(np.uint8)
    # The original frames as a numpy array, shape (10, 64, 64, 3).
    original_frames = heldout_frames[chosen].numpy()
    # Glue the 10 originals side by side, and the 10 reconstructions side by side.
    top_row = np.concatenate(list(original_frames), axis=1)
    bottom_row = np.concatenate(list(reconstruction_frames), axis=1)
    # Put the two rows on top of each other and save the picture.
    Image.fromarray(np.concatenate([top_row, bottom_row], axis=0)).save(path)


# What it does:
#   The main function: load the data, train the VAE for the configured epochs, save everything.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    # Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Train the VAE (official vae_train.py).")
    # The environment: its configs are in configs/<environment>/ and its results in runs/<environment>/.
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"], default="carracing")
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--wm-config", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = "configs/" + args.env + "/experiment.yaml"
    if args.wm_config is None:
        args.wm_config = "configs/" + args.env + "/world_models.yaml"
    # Read the two config files.
    experiment_config = load_config(os.path.join(PROJECT_ROOT, args.experiment_config))
    wm_config = load_config(os.path.join(PROJECT_ROOT, args.wm_config))
    vae_config = wm_config["vae"]
    # The shared folder of this seed: runs/<experiment>/shared/<seed>.
    shared_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"], "shared", str(args.seed))
    # Save the configs used by this run.
    save_config({"seed": args.seed, "experiment": experiment_config, "world_models": wm_config},
                os.path.join(shared_dir, "vae_config_used.yaml"))
    # Seed the random numbers so the run can be repeated.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # Choose the device (GPU with the most free memory, or CPU).
    device = pick_device(experiment_config["compute"])
    log_message("training the VAE on device " + str(device))
    # Official: vae_train.py lines 61-63 — list the episode files, sorted by name.
    paths = list_episode_files(os.path.join(shared_dir, "episodes"))
    # Ours: hold out the last episodes, to measure the loss on frames the VAE never saw.
    train_paths, heldout_paths = split_episode_files(paths, experiment_config["collect"]["heldout_fraction"])
    # Official: vae_train.py line 65 — load the frames.
    train_frames = load_frames(train_paths, "train")
    heldout_frames = load_frames(heldout_paths, "held-out")
    log_message("train frames " + str(len(train_frames)) + ", held-out frames " + str(len(heldout_frames)))
    # Official: vae_train.py lines 74-80 — build the VAE and its Adam optimizer (learning rate 0.0001).
    vae = ConvVAE(z_size=vae_config["z_size"]).to(device)
    optimizer = torch.optim.Adam(vae.parameters(), lr=vae_config["learning_rate"])
    # Open the CSV log and write its header.
    log_file = open(os.path.join(shared_dir, "vae_train_log.csv"), "w")
    log_file.write("step,split,loss,reconstruction_loss,kl_loss\n")
    # The checkpoint file and the step counter.
    checkpoint_path = os.path.join(shared_dir, "vae.pt")
    step = 0
    start_time = time.time()
    # Official: vae_train.py lines 84-100 — train for NUM_EPOCH (10) epochs.
    for epoch in range(vae_config["num_epochs"]):
        step = train_one_epoch(vae, optimizer, train_frames, vae_config, device, step, log_file, checkpoint_path)
        # Ours: measure the loss on the held-out frames after every epoch.
        heldout_loss, heldout_reconstruction, heldout_kl = evaluate_heldout(vae, heldout_frames, vae_config, device)
        minutes = (time.time() - start_time) / 60.0
        log_message("epoch " + str(epoch + 1) + "/" + str(vae_config["num_epochs"]) + " done, held-out loss "
                    + str(round(heldout_loss, 3)) + " recon " + str(round(heldout_reconstruction, 3)) + " kl "
                    + str(round(heldout_kl, 3)) + ", " + str(round(minutes, 1)) + " min")
        log_file.write(str(step) + ",heldout," + str(heldout_loss) + "," + str(heldout_reconstruction) + ","
                       + str(heldout_kl) + "\n")
        log_file.flush()
    # Official: vae_train.py line 103 — save the final model.
    save_checkpoint(vae, vae_config, checkpoint_path)
    log_file.close()
    # Save the reconstruction picture.
    save_reconstructions(vae, heldout_frames, device, os.path.join(shared_dir, "vae_reconstructions.png"))
    log_message("saved " + checkpoint_path + " and vae_reconstructions.png")


# Run the main function when this file is run directly.
if __name__ == "__main__":
    # Catch any error so the log always ends with DONE or FAILED.
    try:
        main()
        # The last line of the log: the script finished.
        log_message("DONE")
    except Exception as error:
        # Say why the script failed, then pass the error on.
        log_message("FAILED: " + repr(error))
        raise
