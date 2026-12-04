# What this file is for:
#   A picture of what each model imagines after the world changed: one held-out episode of the changed world, a start
#   frame, and the next H frames as they really happened (row 1) and as each adapted model predicts them open loop from
#   the start frame (one row per model and round), decoded back to pixels with the VAE. Needs the run folders
#   (runs/<task>/<run>/0/phase2/<change>/round_<n>/memory.pt) and the held-out episode files of the changed world.
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly, for example:
#   python scripts/11_filmstrip.py --env cheetah_run --change Swap03 --n 20 --rounds 0,20,500 --push 0:1 \
#       --runs world_models_normal:world_models,world_theory_model_normal:world_theory_model --out runs/cheetah_run/figures
#   .claude/jobs/strips_rounds.sh makes every strip of the report.

# argparse reads the command line; os builds paths; sys adds the project folder to the import path; glob lists files.
import argparse
import glob
import os
import sys

# The project root (the folder above scripts/).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# numpy for the frames, torch for the models, PIL to draw the strip.
import numpy as np
import torch
from PIL import Image, ImageDraw
import gymnasium
import envs

from algorithms.world_theory_model.data import load_config
from algorithms.world_theory_model.vision.vae import load_vae, frames_to_tensor
from algorithms.world_models.memory.mdn_rnn import load_memory_model as load_world_models
from algorithms.world_theory_model.memory.wtm import load_memory_model as load_world_theory_model


# What it does:
#   Encodes every frame of an episode to its latent mean, in chunks (to keep memory small).
# Inputs:
#   vae: the VAE.   frames: numpy array (T, 64, 64, 3) of uint8 frames.
# Returns:
#   mu: tensor (T, 32).
def encode_frames(vae, frames):
    pieces = []
    with torch.no_grad():
        for start in range(0, len(frames), 100):
            mu, unused_logvar = vae.encode(frames_to_tensor(frames[start: start + 100]))
            pieces.append(mu)
    return torch.cat(pieces, dim=0)


# What it does:
#   Rolls one model open loop from the start frame: it reads the real latents up to the start to set its memory, then
#   predicts H steps from its own predictions with the real actions.
# Inputs:
#   model: a memory model.   mu: (T, 32) real latent means.   actions: (T, m) tensor.   start: whole number.
#   horizon: whole number H.
# Returns:
#   predicted: tensor (H, 32), the predicted latent means of frames start + 1 .. start + H.
def rollout(model, mu, actions, start, horizon):
    with torch.no_grad():
        state = model.sequence_final_state(mu[:start].unsqueeze(0), actions[:start].unsqueeze(0))
        z = mu[start].unsqueeze(0)
        predicted = []
        for k in range(horizon):
            z, state = model.step_mean(z, actions[start + k].unsqueeze(0), state)
            predicted.append(z[0])
    return torch.stack(predicted)


# What it does:
#   Turns latents into uint8 frames with the VAE's decoder.
# Inputs:
#   vae: the VAE.   latents: tensor (N, 32).
# Returns:
#   numpy array (N, 64, 64, 3) of uint8.
def decode_latents(vae, latents):
    with torch.no_grad():
        images = vae.decode(latents)
    return (images.permute(0, 2, 3, 1).clamp(0, 1).numpy() * 255).astype(np.uint8)


# What it does:
#   Rebuilds one recorded held-out episode when its frame file is not present (for example on the cluster, which only
#   has the encoded series): the simulator is deterministic for a seed, so replaying the recorded actions gives the
#   recorded frames back.
# Inputs:
#   shared: string, the shared folder.   change: string, the world.   env_id: string.   index: which episode.
# Returns:
#   episode: dictionary with "obs" (T, 64, 64, 3), "action" (T, m) and "seed".
def episode_from_series(shared, change, env_id, index):
    series = np.load(os.path.join(shared, "series_heldout_" + change + ".npz"))
    actions = series["action"][index]
    env = gymnasium.make(env_id, full_episode=True)
    obs, info = env.reset(seed=int(series["seed"][index]))
    frames = []
    for t in range(len(actions)):
        frames.append(obs)
        obs, reward, terminated, truncated, info = env.step(actions[t])
        if terminated or truncated:
            break
    env.close()
    return {"obs": np.stack(frames), "action": actions[:len(frames)], "seed": int(series["seed"][index])}


# What it does:
#   Draws the strip: a label column, then one cell per step; rows = the real frames and each model's prediction.
# Inputs:
#   rows: list of [label, frames (H + 1, 64, 64, 3)].   scale: whole number, how much each 64x64 frame is enlarged.
#   title: string drawn above the strip.
# Returns:
#   A PIL image.
args_every = [1]


def draw_strip(rows, scale, title):
    cell = 64 * scale
    gap = 4
    label_width = 150
    top = 26
    width = label_width + len(rows[0][1]) * (cell + gap)
    height = top + len(rows) * (cell + gap)
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((6, 6), title, fill=(25, 25, 25))
    for row_index in range(len(rows)):
        label = rows[row_index][0]
        frames = rows[row_index][1]
        y = top + row_index * (cell + gap)
        draw.text((6, y + cell // 2 - 6), label, fill=(25, 25, 25))
        for step in range(len(frames)):
            x = label_width + step * (cell + gap)
            frame = Image.fromarray(frames[step]).resize((cell, cell), Image.NEAREST)
            image.paste(frame, (x, y))
            if row_index == 0:
                draw.text((x + 2, y - 12), "t+" + str(step * args_every[0]) if step > 0 else "start", fill=(95, 102, 114))
    return image


# What it does:
#   The main function: loads the episode, the VAE and the adapted models, rolls them out and saves the strip.
def main():
    parser = argparse.ArgumentParser(description="Filmstrip of real frames against each model's imagined frames.")
    parser.add_argument("--env", required=True)
    parser.add_argument("--change", required=True)
    parser.add_argument("--n", type=int, required=True, help="the adaptation round (transitions seen)")
    parser.add_argument("--runs", required=True, help="name:algo,name:algo (run folders under runs/<env>/)")
    parser.add_argument("--labels", default="", help="optional display names, comma separated, same order as --runs")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--every", type=int, default=1, help="show every k-th step (the rollout still runs every step)")
    parser.add_argument("--also-n", type=int, default=-1, help="also show each run at this other round (for example 0, the unadapted model)")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--push", default="", help="dim:value[,dim:value]: from the start frame on, hold these commands (others 0) instead of the episode's random actions; the real world is replayed in the changed environment to get its frames")
    parser.add_argument("--auto-start", action="store_true", help="pick the start frame where the real world moves most over the horizon")
    parser.add_argument("--diff", action="store_true", help="under each model's last shown round, add a row of |prediction - real| (amplified 3x)")
    parser.add_argument("--rounds", default="", help="several rounds in one strip, for example 0,20,500 (overrides --n and --also-n for the rows shown)")
    parser.add_argument("--recon-row", action="store_true", help="add row 2: the real frames passed through the shared VAE (encode, then decode), the ceiling any prediction can reach")
    args = parser.parse_args()
    experiment = load_config(os.path.join(PROJECT_ROOT, "configs", args.env, "experiment.yaml"))
    shared = os.path.join(PROJECT_ROOT, "runs", experiment["experiment_name"], "shared", "0")
    device = torch.device("cpu")
    vae = load_vae(os.path.join(shared, "vae.pt"), device)
    vae.eval()
    # The held-out episode of the changed world: its frames and actions.
    files = sorted(glob.glob(os.path.join(shared, "episodes_heldout_" + args.change, "*.npz")))
    if len(files) > 0:
        episode = np.load(files[args.episode])
    else:
        # No frame files (the cluster): replay the recorded episode from its seed and actions.
        episode = episode_from_series(shared, args.change, experiment["environment"]["id_prefix"] + "-" + args.change + "-v0",
                                      args.episode)
    frames = episode["obs"]
    actions = torch.from_numpy(episode["action"].astype(np.float32))
    mu = encode_frames(vae, frames)
    H = args.horizon
    if args.auto_start:
        # The start where the real latent moves most over the horizon (random actions often cancel out).
        best = args.start
        best_move = -1.0
        for t in range(20, len(frames) - H - 1):
            move = float((mu[t + H] - mu[t]).norm())
            if move > best_move:
                best_move = move
                best = t
        args.start = best
    if args.push != "":
        # A held command: replay the episode in the real changed world up to the start (MuJoCo is deterministic for a
        # seed), then apply the command for H steps and record what really happens. The models get the same command.
        held = torch.zeros(actions.shape[1])
        for piece in args.push.split(","):
            dim, value = piece.split(":")
            held[int(dim)] = float(value)
        env_id = experiment["environment"]["id_prefix"] + "-" + args.change + "-v0"
        env = gymnasium.make(env_id)
        obs, info = env.reset(seed=int(episode["seed"]))
        for t in range(args.start):
            obs, reward, terminated, truncated, info = env.step(episode["action"][t])
        replayed = [obs]
        for k in range(H):
            obs, reward, terminated, truncated, info = env.step(held.numpy())
            replayed.append(obs)
        env.close()
        real = np.stack(replayed)
        new_actions = actions.clone()
        new_actions[args.start: args.start + H] = held
        actions = new_actions
        # The start latent comes from the replayed start frame (it should equal the recorded one).
        mu = mu.clone()
        mu[args.start] = encode_frames(vae, real[:1])[0]
    else:
        real = frames[args.start: args.start + H + 1]
    rows = [["real world", real]]
    if args.recon_row:
        # The shared VAE's own reconstruction of the real frames: both models decode through this same VAE, so this row
        # is the best any prediction row could look.
        rows.append(["VAE reconstruction (shared)", decode_latents(vae, encode_frames(vae, real))])
    names = args.runs.split(",")
    labels = args.labels.split(",") if args.labels != "" else []
    loaders = {"world_models": load_world_models, "world_theory_model": load_world_theory_model}
    # The rounds shown: the asked one, and (if given) another, for example 0 = before any data.
    rounds = [args.n]
    if args.also_n >= 0:
        rounds = [args.also_n, args.n]
    if args.rounds != "":
        rounds = []
        for piece in args.rounds.split(","):
            rounds.append(int(piece))
    for index in range(len(names)):
        name, algo = names[index].split(":")
        for round_n in rounds:
            path = os.path.join(PROJECT_ROOT, "runs", experiment["experiment_name"], name, "0", "phase2", args.change,
                                "round_" + str(round_n), "memory.pt")
            model = loaders[algo](path, device)
            model.eval()
            predicted = rollout(model, mu, actions, args.start, H)
            # Column 0 of a model row is the VAE's reconstruction of the start frame, so the rows line up honestly.
            decoded = decode_latents(vae, torch.cat([mu[args.start].unsqueeze(0), predicted], dim=0))
            label = labels[index] if index < len(labels) else name
            if len(rounds) > 1:
                label = label + (", n=" + str(round_n))
            rows.append([label, decoded])
            # The error picture: where the imagined frame differs from the real one (white = large difference).
            if args.diff and round_n == rounds[-1]:
                difference = np.abs(decoded.astype(np.int16) - real.astype(np.int16)) * 3
                rows.append(["  error vs real", np.clip(difference, 0, 255).astype(np.uint8)])
    # Keep every k-th step (the start frame always).
    for row in rows:
        row[1] = row[1][::args.every]
    round_text = str(args.n)
    if len(rounds) > 1:
        round_pieces = []
        for round_n in rounds:
            round_pieces.append(str(round_n))
        round_text = ", ".join(round_pieces)
    title = args.env + " / " + args.change + ", each model after n = " + round_text + " transitions (episode " + str(args.episode) + ", frame " + str(args.start) + ")"
    if args.push != "":
        title = title + "  command held: motor " + args.push.replace(":", " = ").replace(",", ", motor ")
    args_every[0] = args.every
    image = draw_strip(rows, args.scale, title)
    os.makedirs(args.out, exist_ok=True)
    tag = "" if args.push == "" else "_push" + args.push.replace(":", "").replace(",", "_").replace("-", "m").replace(".", "")
    name_rounds = str(args.n)
    if len(rounds) > 1:
        name_rounds = "-".join(round_pieces)
    out_path = os.path.join(args.out, "filmstrip_" + args.change + "_n" + name_rounds + tag + ".png")
    image.save(out_path)
    print("saved " + out_path)


if __name__ == "__main__":
    main()
