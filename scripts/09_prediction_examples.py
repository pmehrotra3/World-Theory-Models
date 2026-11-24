# What this file is for:
#   Stage 9 of the pipeline: pictures of next-frame predictions for the report. From a few start
#   frames of one held-out episode, each memory model (World Models' MDN-RNN, the WTM, and any extra memory
#   files such as a repaired WTM or a fine-tuned MDN-RNN) predicts the next H latent means open loop with the
#   REAL actions, the same way as the fair held-out error (rollout_state_errors): the memory is built from the
#   real past, and the rollout starts from the real latent mean of the start frame. The predicted latents are
#   decoded with the VAE and drawn next to the real frames and their VAE reconstructions. It also writes a CSV
#   with the error of every model at every rollout step (in typical one-step changes), for an error-vs-horizon
#   plot.
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly, for example:
#     python scripts/09_prediction_examples.py --world normal --starts 100,400,700
#     python scripts/09_prediction_examples.py --world SwapPedals --extra-memory world_theory_model:PATH:"WTM repaired (n=100)"

# argparse reads the command-line arguments.
import argparse
# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "scripts").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works.
sys.path.insert(0, PROJECT_ROOT)

# numpy handles arrays of numbers.
import numpy as np
# torch is PyTorch: tensors and neural networks.
import torch
# matplotlib draws the picture; "Agg" draws to files without needing a screen.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Shared helpers (the World Models copy; the WTM copy is identical).
from algorithms.world_models.data import log_message, load_config, load_series, make_sequence_batch, pick_device, \
    list_episode_files, load_episode
# The VAE and the three memory models.
from algorithms.world_models.vision.vae import load_vae
from algorithms.world_models.memory.mdn_rnn import load_memory_model as load_wm_memory
from algorithms.world_theory_model.memory.wtm import load_memory_model as load_wtm_memory
from algorithms.world_theory_model_aux.memory.wtm import load_memory_model as load_wtm_aux_memory


# What it does:
#   Rolls one memory model H steps open loop from one start frame and gives back the predicted latent means.
# Inputs:
#   model: a memory model with sequence_final_state and step_mean.   batch: dictionary from make_sequence_batch
#   with ONE episode (batch size 1).   start: integer, the start frame.   horizon: integer H.
# Returns:
#   predicted: tensor of shape (H, 32), the predicted latent means of frames start+1 .. start+H.
def rollout(model, batch, start, horizon):
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # The memory after reading the real frames 0..start-1 with their real actions.
        state = model.sequence_final_state(batch["z"][:, :start], batch["action"][:, :start])
        # The rollout starts from the real latent MEAN of the start frame (as in the fair held-out error).
        z = batch["mu"][:, start]
        # The predicted means, one per step.
        predicted = []
        for k in range(horizon):
            # One deterministic step with the real action of frame start + k.
            z, state = model.step_mean(z, batch["action"][:, start + k], state)
            predicted.append(z[0])
    # Stack to shape (H, 32).
    return torch.stack(predicted)


# What it does:
#   Decodes latent means with the VAE into uint8 frames.
# Inputs:
#   vae: the ConvVAE.   latents: tensor of shape (count, 32).
# Returns:
#   frames: uint8 numpy array of shape (count, 64, 64, 3).
def decode_frames(vae, latents):
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Decoded images, shape (count, 3, 64, 64), values in [0, 1].
        images = vae.decode(latents)
    # Channels last, scaled to 0..255, as uint8.
    frames = torch.round(images.permute(0, 2, 3, 1) * 255.0).cpu().numpy().astype(np.uint8)
    # Give the frames back.
    return frames


# What it does:
#   Draws one picture: one block per start frame; inside a block, one row per source (real, VAE, models, and the
#   difference heat-maps) and one column per shown rollout step.
# Inputs:
#   blocks: list of dictionaries {"start": int, "rows": list of (label, frames, kind)}, where frames has one entry
#   per SHOWN step: uint8 (64, 64, 3) for kind "rgb", or float (64, 64) in [0, 1] for kind "diff".
#   steps: list of integers, the shown steps (1-based).   title: string.   path: the PNG file to write.
# Returns: nothing.
def draw_picture(blocks, steps, title, path):
    # Rows per block and the total number of rows and columns.
    rows_per_block = len(blocks[0]["rows"])
    total_rows = rows_per_block * len(blocks)
    columns = len(steps)
    # One small square per frame.
    figure, axes = plt.subplots(total_rows, columns, figsize=(columns * 1.05 + 1.9, total_rows * 1.05 + 0.6))
    figure.patch.set_facecolor("#fcfcfb")
    # Go through the blocks and their rows.
    row_index = 0
    for block in blocks:
        for label, frames, kind in block["rows"]:
            for column in range(columns):
                # The axis of this frame.
                axis = axes[row_index][column]
                if kind == "diff":
                    # A difference heat-map: dark = no difference, bright = large difference (fixed scale, so
                    # the rows of the two models can be compared by eye).
                    axis.imshow(frames[column], cmap="magma", vmin=0.0, vmax=0.3)
                else:
                    axis.imshow(frames[column])
                axis.set_xticks([])
                axis.set_yticks([])
                for side in ["top", "right", "bottom", "left"]:
                    axis.spines[side].set_visible(False)
                # Column titles on the first row of each block: the step number.
                if row_index % rows_per_block == 0:
                    axis.set_title("t+" + str(steps[column]), fontsize=8, color="#52514e", pad=2)
            # The row label on the left of the first column, with the start frame on the first row of a block.
            text = label
            if row_index % rows_per_block == 0:
                text = "start t=" + str(block["start"]) + "\n" + label
            axes[row_index][0].set_ylabel(text, rotation=0, ha="right", va="center", fontsize=8, color="#0b0b0b",
                                          labelpad=6)
            row_index = row_index + 1
    # Title and spacing.
    figure.suptitle(title, fontsize=11, color="#0b0b0b", x=0.02, ha="left")
    figure.subplots_adjust(left=0.27, right=0.99, top=0.93, bottom=0.01, wspace=0.04, hspace=0.12)
    # Save and close.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    figure.savefig(path, dpi=160, facecolor="#fcfcfb")
    plt.close(figure)
    log_message("wrote " + path)


# What it does:
#   Draws the error-versus-step curve: one line per model, the error averaged over the start frames.
# Inputs:
#   errors_by_model: dictionary {label: list of (H,) numpy arrays, one per start}.   title: string.
#   path: the PNG file to write.
# Returns: nothing.
def draw_error_curve(errors_by_model, title, path):
    # Colours and markers by position: the WTM versions first (blue, teal, purple, magenta), World Models orange.
    wtm_styles = [("#2a78d6", "o"), ("#1f9d8a", "^"), ("#8c5ad1", "D"), ("#c93c7c", "v")]
    figure, axes = plt.subplots(figsize=(6.4, 4.0))
    figure.patch.set_facecolor("#fcfcfb")
    axes.set_facecolor("#fcfcfb")
    wtm_index = 0
    for label in errors_by_model:
        # The mean curve over the starts, shape (H,).
        curve = np.mean(np.stack(errors_by_model[label]), axis=0)
        steps = np.arange(1, len(curve) + 1)
        if label.startswith("World Models"):
            color = "#eb6834"
            marker = "s"
        else:
            color, marker = wtm_styles[min(wtm_index, len(wtm_styles) - 1)]
            wtm_index = wtm_index + 1
        axes.plot(steps, curve, color=color, marker=marker, linewidth=2, markersize=5, markevery=5,
                  markeredgecolor="#fcfcfb", markeredgewidth=1.2, label=label)
        axes.annotate(format(curve[-1], ".2g"), (steps[-1], curve[-1]), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=9, color="#0b0b0b")
    # Log scale: the two models differ by orders of magnitude.
    axes.set_yscale("log")
    axes.set_xlabel("rollout step (real actions, open loop)", color="#52514e", fontsize=10)
    axes.set_ylabel("squared error, in typical one-step changes", color="#52514e", fontsize=10)
    axes.set_title(title, color="#0b0b0b", fontsize=11, loc="left")
    for side in ["top", "right"]:
        axes.spines[side].set_visible(False)
    axes.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=200, facecolor="#fcfcfb")
    plt.close(figure)
    log_message("wrote " + path)


# What it does:
#   The main function: load everything, roll out every model from every start, draw the picture, write the CSV.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    # Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Pictures of next-frame predictions for the report.")
    # The environment: its configs are in configs/<environment>/ and its results in runs/<environment>/.
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"], default="carracing")
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--seed", type=int, default=0)
    # The run folders of the three memories.
    parser.add_argument("--wm-run", default="world_models")
    parser.add_argument("--wtm-run", default="world_theory_model")
    parser.add_argument("--wtm-aux-run", default="world_theory_model_aux")
    # Extra memory files to show, each as "algo:path:label" (algo is the name of a folder in algorithms/; path relative to the project).
    parser.add_argument("--extra-memory", action="append", default=[])
    # The world: "normal" or a change name (uses the held-out episodes of that change).
    parser.add_argument("--world", default="normal")
    # Which held-out episode (index inside the series of that world) and which start frames.
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--starts", default="60,130")
    # How many steps are rolled out, and which of them are shown in the picture (all steps go into the CSV).
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--show-steps", default="1,2,3,5,10,15,20,30")
    # Where the PNG and CSV go (default: runs/<experiment>/figures/examples_<world>.png / .csv).
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = "configs/" + args.env + "/experiment.yaml"
    # Read the experiment config and work out the folders.
    experiment_config = load_config(os.path.join(PROJECT_ROOT, args.experiment_config))
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    shared_dir = os.path.join(experiment_dir, "shared", str(args.seed))
    # The output paths.
    output = args.output
    if output is None:
        output = os.path.join(experiment_dir, "figures", "examples_" + args.world)
    # The device (the GPU with the most free memory, or the CPU).
    device = pick_device(experiment_config["compute"])
    log_message("device " + str(device))
    # The VAE.
    vae = load_vae(os.path.join(shared_dir, "vae.pt"), device)
    vae.eval()
    # The models to show: label, algorithm, memory file.
    entries = [("World Models (MDN-RNN)", "world_models", os.path.join(experiment_dir, args.wm_run, str(args.seed), "memory.pt")),
               ("WTM", "world_theory_model", os.path.join(experiment_dir, args.wtm_run, str(args.seed), "memory.pt")),
               ("WTM aux", "world_theory_model_aux", os.path.join(experiment_dir, args.wtm_aux_run, str(args.seed), "memory.pt"))]
    for extra in args.extra_memory:
        # Split "algo:path:label" at the first two colons.
        pieces = extra.split(":", 2)
        entries.append((pieces[2], pieces[0], os.path.join(PROJECT_ROOT, pieces[1])))
    # Load the models.
    models = []
    for label, algo, path in entries:
        if algo == "world_models":
            model = load_wm_memory(path, device)
        elif algo == "world_theory_model":
            model = load_wtm_memory(path, device)
        else:
            model = load_wtm_aux_memory(path, device)
        model.eval()
        models.append((label, model))
        log_message("loaded " + label + " from " + path)
    # The episode data of the chosen world: the encoded series and the raw frames.
    if args.world == "normal":
        series = load_series(os.path.join(shared_dir, "series_normal.npz"))
        episode_files = list_episode_files(os.path.join(shared_dir, "episodes_normal"))
    else:
        series = load_series(os.path.join(shared_dir, "series_heldout_" + args.world + ".npz"))
        episode_files = list_episode_files(os.path.join(shared_dir, "episodes_heldout_" + args.world))
    # In the normal world, use a held-out episode (the WTM's settings were fitted on the other ones).
    episode_index = args.episode
    if args.world == "normal" and "is_heldout" in series:
        heldout_indices = np.where(series["is_heldout"])[0]
        if len(heldout_indices) > 0:
            episode_index = int(heldout_indices[min(args.episode, len(heldout_indices) - 1)])
    log_message("world " + args.world + ", episode " + str(episode_index) + " of " + str(len(episode_files)))
    # One-episode batch (sampled z for the memory's past, real means for the starts).
    torch.manual_seed(args.seed)
    batch = make_sequence_batch(series, np.array([episode_index]), device)
    # The raw frames of that episode, shape (L, 64, 64, 3).
    frames = load_episode(episode_files[episode_index])["obs"]
    # The typical one-step change of each latent mean, from the training series (the error unit, as in Phase 2).
    train_series = load_series(os.path.join(shared_dir, "series.npz"))
    change = train_series["mu"][:, 1:, :] - train_series["mu"][:, :-1, :]
    change_scale = torch.from_numpy((change.reshape(-1, change.shape[2]).std(axis=0) + 1e-6).astype(np.float32)).to(device)
    # The start frames and the shown steps (0-based indices into the rollout).
    starts = []
    for piece in args.starts.split(","):
        starts.append(int(piece))
    shown_steps = []
    for piece in args.show_steps.split(","):
        if int(piece) <= args.horizon:
            shown_steps.append(int(piece))
    shown_indices = []
    for step in shown_steps:
        shown_indices.append(step - 1)
    # Go through the start frames.
    blocks = []
    csv_lines = ["world,start,model,step,error"]
    errors_by_model = {}
    for start in starts:
        # The real next frames and the VAE reconstructions of their latent means.
        real_frames = frames[start + 1:start + 1 + args.horizon]
        real_means = batch["mu"][0, start + 1:start + 1 + args.horizon]
        vae_frames = decode_frames(vae, real_means)
        rows = [("real frame", real_frames[shown_indices], "rgb"), ("VAE of real", vae_frames[shown_indices], "rgb")]
        # Every model's rollout, decoded, its difference to the VAE reconstruction, and its per-step error.
        for label, model in models:
            predicted = rollout(model, batch, start, args.horizon)
            predicted_frames = decode_frames(vae, predicted)
            rows.append((label, predicted_frames[shown_indices], "rgb"))
            # Where the prediction differs from the VAE reconstruction of the real frame (so the VAE's own blur
            # is not counted): mean absolute pixel difference over the colour channels, in [0, 1].
            difference = np.abs(predicted_frames.astype(np.float32) - vae_frames.astype(np.float32)).mean(axis=3) / 255.0
            rows.append(("|" + label + " − VAE of real|", difference[shown_indices], "diff"))
            errors = (((predicted - real_means) / change_scale) ** 2).mean(dim=1)
            if label not in errors_by_model:
                errors_by_model[label] = []
            errors_by_model[label].append(errors.cpu().numpy())
            for k in range(args.horizon):
                csv_lines.append(args.world + "," + str(start) + "," + label + "," + str(k + 1) + ","
                                 + format(errors[k].item(), ".4f"))
            log_message("start " + str(start) + " " + label + ": error per step "
                        + " ".join([format(value, ".2f") for value in errors.tolist()]))
        blocks.append({"start": start, "rows": rows})
    # Draw the picture, the error curve, and write the CSV.
    title = "Open-loop prediction with the real actions, " + args.world + " world, held-out episode " + str(episode_index)
    draw_picture(blocks, shown_steps, title, output + ".png")
    draw_error_curve(errors_by_model, args.world + " world: open-loop error vs. rollout step", output + "_error_curve.png")
    with open(output + ".csv", "w") as csv_file:
        csv_file.write("\n".join(csv_lines) + "\n")
    log_message("wrote " + output + ".csv")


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
