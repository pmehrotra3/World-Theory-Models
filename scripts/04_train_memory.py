# What this file is for:
#   Stage 4 of the pipeline: train a memory model M on the encoded series.
#     --algo world_models   trains the World Models MDN-RNN,
#     --algo world_theory_model      trains the normal World Theory Model,
#   Both use the same sequences, batch size, optimizer and element-wise gradient clipping.
#   It also measures the held-out loss during training and fits the linear speed probe.
# Which official file it ports:
#   Port of WorldModelsExperiments/carracing/rnn_train.py.
# Which scripts use it:
#   Run it directly:  python scripts/04_train_memory.py --env cheetah_run --algo world_models
#   Its output (memory.pt) is read by scripts/05_train_controller.py and later stages.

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


# The World Theory Model config file (set in main before build_memory_model runs).
WTM_CONFIG_PATH = "configs/carracing/world_theory_model.yaml"
# The baselines' config file (the --baseline-config option changes it).
BASELINE_CONFIG_PATH = "configs/carracing/baselines.yaml"
# Every memory this script can train: the two main ones and the five baselines of algorithms/baselines/.
ALGO_CHOICES = ["world_models", "world_theory_model", "dreamer_style", "tdmpc2_style", "rim_style", "dreamerv3_official",
                "tdmpc2_official"]
# The World Models config file (set in main before build_memory_model runs).
WM_CONFIG_PATH = "configs/carracing/world_models.yaml"


# What it does:
#   Builds the memory model of the chosen algorithm and gets that algorithm's own data helpers.
#   (Each algorithm folder is self-contained, so the helpers are imported from the chosen folder.)
# Inputs:
#   algo: string, the name of a folder in algorithms/.   experiment_config: dictionary of configs/<environment>/experiment.yaml.
#   series: dictionary from load_series (only needed by the WTM, for its normalization).
#   train_indices: numpy array, the episode numbers used for training.
# Returns:
#   model: the memory model (not yet on the device).   model_config: the config section it was built from.
#   make_sequence_batch: that algorithm's function that builds a batch.
def build_memory_model(algo, experiment_config, series, train_indices):
    # Check which algorithm was asked for.
    if algo == "world_models":
        # World Models: its data helpers and the MDN-RNN.
        from algorithms.world_models.data import load_config, make_sequence_batch
        from algorithms.world_models.memory.mdn_rnn import MDNRNN
        # Read the MDN-RNN section of the World Models config.
        model_config = load_config(os.path.join(PROJECT_ROOT, WM_CONFIG_PATH))["mdn_rnn"]
        # Controlled comparison: the experiment config decides whether the reward head is on.
        model_config["use_reward_head"] = experiment_config["memory"]["wm_use_reward_head"]
        # Build the MDN-RNN.
        model = MDNRNN(model_config)
    elif algo in ["dreamer_style", "tdmpc2_style", "rim_style", "dreamerv3_official", "tdmpc2_official"]:
        # A baseline: its own folder algorithms/<algo>/ (data helpers, model), the shared section of the baselines config
        # plus the model's own section.
        import importlib
        baseline_data = importlib.import_module("algorithms." + algo + ".data")
        baseline_common = importlib.import_module("algorithms." + algo + ".memory.common")
        load_config = baseline_data.load_config
        make_sequence_batch = baseline_data.make_sequence_batch
        build_baseline = baseline_common.build_baseline
        compute_change_scale = baseline_common.compute_change_scale
        config_file = load_config(os.path.join(PROJECT_ROOT, BASELINE_CONFIG_PATH))
        model_config = dict(config_file["shared"])
        model_config.update(config_file[algo])
        model_config["algo"] = algo
        model_config["action_size"] = experiment_config["environment"]["action_size"]
        # Controlled comparison: the experiment config decides whether the reward head is on.
        model_config["use_reward_head"] = experiment_config["memory"]["wm_use_reward_head"]
        # The error unit, from the training episodes. Shape (32,).
        change_scale = compute_change_scale(series["mu"][train_indices])
        model = build_baseline(algo, model_config, change_scale)
    else:
        # World Theory Model: its data helpers and the WTM.
        from algorithms.world_theory_model.data import load_config, make_sequence_batch
        from algorithms.world_theory_model.memory.wtm import WorldTheoryModel, compute_change_scale
        # Read the WTM section of the World Theory Model config.
        model_config = load_config(os.path.join(PROJECT_ROOT, WTM_CONFIG_PATH))["wtm"]
        # The typical size of the one-step change of each latent mean, from the training episodes. Shape (32,).
        change_scale = compute_change_scale(series["mu"][train_indices])
        # Build the WTM with one setting per episode of the series.
        model = WorldTheoryModel(model_config, num_episodes=len(series["mu"]), change_scale=change_scale)
    # Give the model, its config and the batch function back.
    return model, model_config, make_sequence_batch


# What it does:
#   Measures the losses on the fixed held-out batch (no training).
# Inputs:
#   model: the memory model.   heldout_batch: the batch dictionary built once from the held-out episodes.
# Returns:
#   three floats: total loss, state loss, reward loss.
def evaluate_heldout(model, heldout_batch):
    # No training here, so no gradients are needed.
    with torch.no_grad():
        # Compute the same losses as in training.
        losses = model.sequence_loss(heldout_batch)
    # Give the three numbers back as plain floats.
    return losses["loss"].item(), losses["state_loss"].item(), losses["reward_loss"].item()


# What it does:
#   Saves the memory model, its config and its algorithm name.
# Inputs:
#   model: the memory model.   model_config: its config section.   algo: string, the name of a folder in algorithms/.
#   path: string, the checkpoint file.
# Returns: nothing.
def save_checkpoint(model, model_config, algo, path):
    # Collect the weights, the config and the algorithm name in one dictionary.
    checkpoint = {"state_dict": model.state_dict(), "model_config": model_config, "algo": algo}
    # Write to a temporary file first, so a crash never leaves a half-written checkpoint.
    torch.save(checkpoint, path + ".tmp")
    # Rename the finished file to its final name.
    os.replace(path + ".tmp", path)


# What it does:
#   One training step: build a batch, compute the loss, clip the gradients, update the weights.
# Inputs:
#   model, optimizer: the memory model and its Adam optimizer.   series: dictionary from load_series.
#   train_indices: numpy array of training episode numbers.   model_config: the model's config section.
#   make_sequence_batch: the batch function.   random_generator: numpy Generator.   device: torch.device.
# Returns:
#   losses: dictionary of floats ("loss", "state_loss", "reward_loss").
def train_one_step(model, optimizer, series, train_indices, model_config, make_sequence_batch, random_generator, device):
    # Official: rnn_train.py line 29 — pick batch_size (100) different episodes at random.
    shuffled_indices = random_generator.permutation(train_indices)
    batch_indices = shuffled_indices[: model_config["batch_size"]]
    # Official: rnn_train.py lines 30-35 — build the batch; z is sampled again for every batch.
    batch = make_sequence_batch(series, batch_indices, device)
    # Official: rnn_train.py lines 90-94 — the loss over whole episodes (999 transitions).
    losses = model.sequence_loss(batch)
    # Clear the old gradients.
    optimizer.zero_grad()
    # Compute the new gradients.
    losses["loss"].backward()
    # Official: rnn/rnn.py line 167 — clip each gradient element to [-1, 1] (NOT clip by norm).
    torch.nn.utils.clip_grad_value_(model.parameters(), model_config["grad_clip"])
    # Official: rnn/rnn.py line 168 — one Adam step.
    optimizer.step()
    # Turn the three losses into plain floats.
    loss_values = {"loss": losses["loss"].item(), "state_loss": losses["state_loss"].item(),
                   "reward_loss": losses["reward_loss"].item()}
    # Give them back.
    return loss_values


# What it does:
#   Collects the controller's features [z, h] and the true car speed for a set of episodes.
# Inputs:
#   model: the memory model.   series: dictionary from load_series.   episode_indices: numpy array.
#   make_sequence_batch: the batch function.   device: torch.device.   state_index: integer, the entry to predict.
# Returns:
#   features: tensor (rows, 288) with [z of frame t+1, memory after frames 0..t].
#   speed: tensor (rows,), the true speed of the car at frame t+1.
def collect_probe_data(model, series, episode_indices, make_sequence_batch, device, state_index):
    # Lists for the features and speeds of each chunk of episodes.
    feature_list = []
    speed_list = []
    # Go through the episodes in chunks of 50, to keep the memory use small.
    for start in range(0, len(episode_indices), 50):
        # The episode numbers of this chunk.
        chunk_indices = episode_indices[start: start + 50]
        # Build the batch (z is sampled, as the controller will see it).
        batch = make_sequence_batch(series, chunk_indices, device)
        # No training here, so no gradients are needed.
        with torch.no_grad():
            # The memory after reading frames 0..t, for t = 0..L-2. Shape (chunk, L-1, 256).
            hidden = model.sequence_hidden(batch)
        # The latent of frame t+1, shape (chunk, L-1, 32).
        next_z = batch["z"][:, 1:, :]
        # The controller's features [z, h], shape (chunk, L-1, 288).
        features = torch.cat([next_z, hidden], dim=2)
        # The true speed at frame t+1 (one entry of the true state), shape (chunk, L-1).
        speed = torch.from_numpy(series["true_state"][chunk_indices][:, 1:, state_index]).to(device)
        # Flatten episodes and time into rows.
        feature_list.append(features.reshape(-1, features.shape[2]))
        speed_list.append(speed.reshape(-1))
    # Glue the chunks together and give them back.
    return torch.cat(feature_list, dim=0), torch.cat(speed_list, dim=0)


# What it does:
#   Fits a linear map from features to speed on training rows and reports R^2 on held-out rows.
# Inputs:
#   train_features (rows, F), train_speed (rows,): the rows to fit on.
#   heldout_features (rows, F), heldout_speed (rows,): the rows to test on.
# Returns:
#   r_squared: float, 1 minus (squared error / variance of the speed) on the held-out rows.
def linear_probe_r_squared(train_features, train_speed, heldout_features, heldout_speed):
    # Add a column of ones so the linear map has a bias. Use float64 for an accurate solution.
    train_inputs = torch.cat([train_features, torch.ones_like(train_features[:, :1])], dim=1).double()
    heldout_inputs = torch.cat([heldout_features, torch.ones_like(heldout_features[:, :1])], dim=1).double()
    # Solve the least-squares problem with the normal equations: (X^T X) w = X^T y.
    gram_matrix = train_inputs.T @ train_inputs
    # A tiny ridge term keeps the solution stable if some features are nearly identical.
    gram_matrix = gram_matrix + 1e-6 * torch.eye(gram_matrix.shape[0], dtype=torch.float64, device=gram_matrix.device)
    # The right-hand side X^T y, shape (F + 1, 1).
    right_hand_side = train_inputs.T @ train_speed.double().unsqueeze(1)
    # The fitted weights, shape (F + 1, 1).
    weights = torch.linalg.solve(gram_matrix, right_hand_side)
    # Predict the held-out speeds, shape (rows,).
    predicted_speed = (heldout_inputs @ weights).squeeze(1)
    # The squared error of the predictions and the variance of the real speeds.
    squared_error = ((predicted_speed - heldout_speed.double()) ** 2).mean()
    speed_variance = ((heldout_speed.double() - heldout_speed.double().mean()) ** 2).mean()
    # R^2 = 1 - error / variance (1 is perfect, 0 is as good as predicting the mean).
    r_squared = 1.0 - (squared_error / speed_variance).item()
    # Give it back.
    return r_squared


# What it does:
#   Runs the speed probe: R^2 from [z, h] and, for comparison, from z alone.
# Inputs:
#   model: the trained memory model.   series: dictionary from load_series.
#   train_indices, heldout_indices: numpy arrays of episode numbers.   num_probe_episodes: integer.
#   make_sequence_batch: the batch function.   device: torch.device.   state_index: the entry of the true state to predict.
# Returns:
#   two floats: R^2 with features [z, h], and R^2 with z alone.
def run_speed_probe(model, series, train_indices, heldout_indices, num_probe_episodes, make_sequence_batch, device,
                    state_index):
    # Use the first training episodes to fit the probe.
    probe_indices = train_indices[:num_probe_episodes]
    # Collect features and speeds for the fitting rows and the held-out rows.
    train_features, train_speed = collect_probe_data(model, series, probe_indices, make_sequence_batch, device, state_index)
    heldout_features, heldout_speed = collect_probe_data(model, series, heldout_indices, make_sequence_batch, device, state_index)
    # The probe on the full features [z, h].
    r_squared_z_and_h = linear_probe_r_squared(train_features, train_speed, heldout_features, heldout_speed)
    # The probe on z alone (the first 32 columns), to see how much the memory adds.
    r_squared_z_only = linear_probe_r_squared(train_features[:, :32], train_speed, heldout_features[:, :32], heldout_speed)
    # Give both numbers back.
    return r_squared_z_and_h, r_squared_z_only


# What it does:
#   The training loop: train for the configured number of steps, log, evaluate and save checkpoints.
# Inputs:
#   model, model_config, make_sequence_batch: from build_memory_model.   series: dictionary from load_series.
#   train_indices, heldout_indices: numpy arrays.   experiment_config: dictionary.   args: parsed arguments.
#   device: torch.device.   run_dir: string, the output folder.   log_message: the printing helper.
# Returns: nothing.
def train(model, model_config, make_sequence_batch, series, train_indices, heldout_indices, experiment_config,
          args, device, run_dir, log_message):
    # Official: rnn/rnn.py lines 163-164 — Adam with learning rate 0.001. Frozen parameters are left out.
    trainable_parameters = []
    for parameter in model.parameters():
        if parameter.requires_grad:
            trainable_parameters.append(parameter)
    # Ours: an optional L2 weight penalty ("weight_decay" in the model config; 0 = the official recipe).
    weight_decay = 0.0
    if "weight_decay" in model_config:
        weight_decay = model_config["weight_decay"]
    optimizer = torch.optim.Adam(trainable_parameters, lr=model_config["learning_rate"], weight_decay=weight_decay)
    # Ours: with --keep-best, memory.pt is the checkpoint with the lowest held-out loss so far (memory_last.pt is the
    # latest one); without it, memory.pt is simply the latest checkpoint, as in the official recipe.
    best_heldout_loss = None
    eval_every = experiment_config["memory"]["eval_every_steps"]
    if args.eval_every is not None:
        eval_every = args.eval_every
    # The random numbers that pick the batches (a different stream after a resume, so the batches differ).
    random_generator = np.random.default_rng(args.seed + args.resume_step)
    # Build the held-out batch once, so every evaluation uses exactly the same data and the same z samples.
    heldout_batch = make_sequence_batch(series, heldout_indices, device)
    # Open the CSV log and write its header.
    if args.resume_step > 0:
        # Resuming: keep the old rows and append the new ones.
        log_file = open(os.path.join(run_dir, "memory_train_log.csv"), "a")
    else:
        log_file = open(os.path.join(run_dir, "memory_train_log.csv"), "w")
        log_file.write("step,split,loss,state_loss,reward_loss\n")
    start_time = time.time()
    # Official: rnn_train.py line 84 — num_steps (4000) gradient steps (continuing after a resume).
    for step in range(args.resume_step + 1, model_config["num_steps"] + 1):
        # One training step.
        loss_values = train_one_step(model, optimizer, series, train_indices, model_config, make_sequence_batch,
                                     random_generator, device)
        # Stop at once if the loss is not a finite number.
        if not np.isfinite(loss_values["loss"]):
            raise RuntimeError("the training loss is not finite at step " + str(step))
        # Official: rnn_train.py lines 95-100 — report progress (every 100 steps instead of every 20).
        if step % experiment_config["memory"]["log_every_steps"] == 0:
            minutes = (time.time() - start_time) / 60.0
            log_message("step " + str(step) + "/" + str(model_config["num_steps"]) + " loss "
                        + str(round(loss_values["loss"], 4)) + " state " + str(round(loss_values["state_loss"], 4))
                        + " reward " + str(round(loss_values["reward_loss"], 4)) + ", "
                        + str(round(minutes, 1)) + " min")
            log_file.write(str(step) + ",train," + str(loss_values["loss"]) + "," + str(loss_values["state_loss"])
                           + "," + str(loss_values["reward_loss"]) + "\n")
        # Ours: measure the held-out loss and save a checkpoint every eval_every_steps steps.
        if step % eval_every == 0 or step == model_config["num_steps"]:
            heldout_loss, heldout_state, heldout_reward = evaluate_heldout(model, heldout_batch)
            log_message("held-out at step " + str(step) + ": loss " + str(round(heldout_loss, 4)) + " state "
                        + str(round(heldout_state, 4)) + " reward " + str(round(heldout_reward, 4)))
            log_file.write(str(step) + ",heldout," + str(heldout_loss) + "," + str(heldout_state) + ","
                           + str(heldout_reward) + "\n")
            log_file.flush()
            if args.keep_best:
                save_checkpoint(model, model_config, args.algo, os.path.join(run_dir, "memory_last.pt"))
                if best_heldout_loss is None or heldout_loss < best_heldout_loss:
                    best_heldout_loss = heldout_loss
                    save_checkpoint(model, model_config, args.algo, os.path.join(run_dir, "memory.pt"))
                    log_message("best held-out so far: kept the checkpoint of step " + str(step))
            else:
                save_checkpoint(model, model_config, args.algo, os.path.join(run_dir, "memory.pt"))
    # Close the CSV log.
    log_file.close()


# What it does:
#   The main function: load the series, build and train the memory model, run the speed probe.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    # Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Train a memory model (official rnn_train.py).")
    parser.add_argument("--algo", choices=ALGO_CHOICES, required=True)
    # The environment: its configs are in configs/<environment>/ and its results in runs/<environment>/.
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"], default="carracing")
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--seed", type=int, default=0)
    # The run folder name under runs/<experiment>/ (default: the algorithm name). Used for variants.
    parser.add_argument("--run-name", default=None)
    # WTM only: do not train the dynamics again; load the saved model, train only its reward network again
    # (with the dynamics frozen), and redo the after-training step.
    parser.add_argument("--refit-reward-only", action="store_true")
    # Resume an interrupted training: load the saved weights and continue from this step number
    # (the step of the last saved checkpoint, from memory_train_log.csv). Adam's running averages are
    # not saved, so they start again from zero; the CSV log is appended to.
    parser.add_argument("--resume-step", type=int, default=0)
    # Iterative training: extra encoded series files (paths relative to the project root) added to the training
    # episodes, a checkpoint to start the weights from, and a shorter number of steps for the retrain.
    parser.add_argument("--extra-series", nargs="*", default=[])
    # The encoded series file in runs/<experiment>/shared/<seed>/ to train on (default: the training worlds' series.npz;
    # for example series_normal1000.npz to train on normal-world episodes only).
    parser.add_argument("--series", default="series.npz")
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    # The World Theory Model config file (default: configs/<environment>/<algo>.yaml).
    parser.add_argument("--wtm-config", default=None)
    # The World Models config file (default: configs/<environment>/world_models.yaml).
    parser.add_argument("--wm-config", default=None)
    # The baselines' config file (default: configs/<environment>/baselines.yaml).
    parser.add_argument("--baseline-config", default=None)
    # Keep the checkpoint with the lowest held-out loss as memory.pt (early stopping); the latest one is memory_last.pt.
    parser.add_argument("--keep-best", action="store_true")
    # Measure the held-out loss every this many steps (default: the experiment config's eval_every_steps).
    parser.add_argument("--eval-every", type=int, default=None)
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = "configs/" + args.env + "/experiment.yaml"
    # Make the chosen WTM config visible to build_memory_model (a module-level name set once, before use).
    if args.wtm_config is not None:
        globals()["WTM_CONFIG_PATH"] = args.wtm_config
    elif args.algo == "world_theory_model":
        globals()["WTM_CONFIG_PATH"] = "configs/" + args.env + "/" + args.algo + ".yaml"
    globals()["WM_CONFIG_PATH"] = "configs/" + args.env + "/world_models.yaml"
    if args.wm_config is not None:
        globals()["WM_CONFIG_PATH"] = args.wm_config
    globals()["BASELINE_CONFIG_PATH"] = "configs/" + args.env + "/baselines.yaml"
    if args.baseline_config is not None:
        globals()["BASELINE_CONFIG_PATH"] = args.baseline_config
    # Each algorithm folder is self-contained, so take the helpers from the chosen algorithm's folder.
    if args.algo == "world_models":
        from algorithms.world_models.data import log_message, load_config, save_config, load_series, pick_device
    elif args.algo == "world_theory_model":
        from algorithms.world_theory_model.data import log_message, load_config, save_config, load_series, pick_device
    else:
        import importlib
        baseline_data = importlib.import_module("algorithms." + args.algo + ".data")
        log_message = baseline_data.log_message
        load_config = baseline_data.load_config
        save_config = baseline_data.save_config
        load_series = baseline_data.load_series
        pick_device = baseline_data.pick_device
    # Read the experiment config and work out the folders.
    experiment_config = load_config(os.path.join(PROJECT_ROOT, args.experiment_config))
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    shared_dir = os.path.join(experiment_dir, "shared", str(args.seed))
    run_name = args.algo
    if args.run_name is not None:
        run_name = args.run_name
    run_dir = os.path.join(experiment_dir, run_name, str(args.seed))
    os.makedirs(run_dir, exist_ok=True)
    # Seed the random numbers and choose the device.
    torch.manual_seed(args.seed)
    device = pick_device(experiment_config["compute"])
    # Official: rnn_train.py lines 61-66 — load the encoded series.
    series = load_series(os.path.join(shared_dir, args.series))
    log_message("training series: " + args.series)
    # Iterative training: append the episodes of the extra series files (all of them are training data).
    for extra_path in args.extra_series:
        extra = load_series(os.path.join(PROJECT_ROOT, extra_path))
        log_message("adding " + str(len(extra["mu"])) + " episodes from " + extra_path)
        for key in series:
            series[key] = np.concatenate([series[key], extra[key]], axis=0)
    # The episode numbers for training and for the held-out loss.
    train_indices = np.where(~series["is_heldout"])[0]
    heldout_indices = np.where(series["is_heldout"])[0]
    # Build the model and move it to the device.
    model, model_config, make_sequence_batch = build_memory_model(args.algo, experiment_config, series, train_indices)
    # The WTM's reward network convention ("persistent" or "fresh") comes from the experiment config.
    if args.algo == "world_theory_model":
        model.reward_mode = experiment_config["memory"]["wtm_reward_mode"]
        log_message("wtm reward mode " + model.reward_mode)
    # A shorter retrain (iterative training) overrides the number of steps.
    if args.num_steps is not None:
        model_config["num_steps"] = args.num_steps
    # Iterative training: start from the weights of an earlier checkpoint. The WTM's per-episode settings table
    # may be larger now (more episodes): the old rows are copied and the new rows start at zero.
    if args.init_from is not None:
        checkpoint = torch.load(os.path.join(PROJECT_ROOT, args.init_from), map_location="cpu")
        saved = checkpoint["state_dict"]
        if "theta_per_episode" in saved:
            new_table = model.state_dict()["theta_per_episode"].clone()
            old_rows = saved["theta_per_episode"].shape[0]
            new_table[:old_rows] = saved["theta_per_episode"]
            saved["theta_per_episode"] = new_table
            # An older World Theory Model has no motor knobs saved: use the fresh ones (all 1).
            from algorithms.world_theory_model.memory.wtm import complete_state_dict
            saved = complete_state_dict(model, saved)
        model.load_state_dict(saved)
        log_message("initialised the weights from " + args.init_from)
    # When resuming, copy the saved weights into the freshly built model.
    if args.resume_step > 0:
        checkpoint = torch.load(os.path.join(run_dir, "memory.pt"), map_location="cpu")
        saved = checkpoint["state_dict"]
        if args.algo == "world_theory_model":
            # An older World Theory Model has no motor knobs saved: use the fresh ones (all 1).
            from algorithms.world_theory_model.memory.wtm import complete_state_dict
            saved = complete_state_dict(model, saved)
        model.load_state_dict(saved)
        log_message("resuming from the checkpoint at step " + str(args.resume_step))
    model = model.to(device)
    # The optional multi-step loss is switched on for training only (the two main memories have it).
    if getattr(model, "rollout_weight", 0.0) > 0.0:
        if args.algo == "world_models":
            # The unit of its error: the typical one-step change, as in the World Theory Model.
            from algorithms.world_models.memory.adapt import compute_change_scale
            model.rollout_scale = torch.from_numpy(compute_change_scale(series["mu"][train_indices])).to(device)
        else:
            model.rollout_loss_on = True
        log_message("multi-step loss on: weight " + str(model.rollout_weight) + ", horizon " + str(model.rollout_horizon))
    # Save the configs used by this run.
    save_config({"seed": args.seed, "algo": args.algo, "experiment": experiment_config, "model": model_config},
                os.path.join(run_dir, "memory_config_used.yaml"))
    log_message("training " + args.algo + " memory on " + str(device) + ": " + str(len(train_indices))
                + " training episodes, " + str(len(heldout_indices)) + " held-out episodes")
    # Check whether only the reward network is to be trained again.
    if args.refit_reward_only:
        # Load the already trained model instead of training the dynamics again.
        from algorithms.world_theory_model.memory.wtm import load_memory_model, refit_reward_network
        model = load_memory_model(os.path.join(run_dir, "memory.pt"), device)
        # Which next latent the reward network is trained on (experiment config; "persistent" or "fresh").
        model.reward_mode = experiment_config["memory"]["wtm_reward_mode"]
        log_message("reward mode " + model.reward_mode)
        refit_config = load_config(os.path.join(PROJECT_ROOT, WTM_CONFIG_PATH))["reward_refit"]
        refit_reward_network(model, series, train_indices, refit_config, make_sequence_batch, device, log_message)
    else:
        # Train.
        train(model, model_config, make_sequence_batch, series, train_indices, heldout_indices, experiment_config,
              args, device, run_dir, log_message)
    # The linear probe from [z, h] to the true car speed.
    r_squared_z_and_h, r_squared_z_only = run_speed_probe(model, series, train_indices, heldout_indices,
                                                          experiment_config["memory"]["probe_train_episodes"],
                                                          make_sequence_batch, device,
                                                          experiment_config["environment"]["probe_state_index"])
    log_message("SPEED PROBE: R^2 from [z, h] = " + str(round(r_squared_z_and_h, 4)) + ", R^2 from z alone = "
                + str(round(r_squared_z_only, 4)))
    # Write the probe result to a small text file next to the checkpoint.
    with open(os.path.join(run_dir, "speed_probe.txt"), "w") as probe_file:
        probe_file.write("r_squared_z_and_h " + str(r_squared_z_and_h) + "\n")
        probe_file.write("r_squared_z_only " + str(r_squared_z_only) + "\n")
    # With --keep-best, memory.pt holds the best held-out checkpoint: load it back, so the steps below (the WTM's
    # finishing step and its save) work on the kept weights and not on the last ones.
    if args.keep_best and not args.refit_reward_only:
        best_checkpoint = torch.load(os.path.join(run_dir, "memory.pt"), map_location=device)
        model.load_state_dict(best_checkpoint["state_dict"])
        log_message("loaded the best held-out checkpoint back for the finishing steps")
    # The WTM has one more step after training: fit one setting to normal-world data and record epsilon_0.
    if args.algo == "world_theory_model":
        from algorithms.world_theory_model.memory.wtm import finish_training
        # The settings of fit_theta (steps, learning rate) from the World Theory Model config.
        fit_config = load_config(os.path.join(PROJECT_ROOT, WTM_CONFIG_PATH))["fit_theta"]
        # Episodes from the NORMAL world (CarRacingWM-v0), encoded by scripts/03_encode.py --normal-world.
        normal_series = load_series(os.path.join(shared_dir, "series_normal.npz"))
        finish_training(model, fit_config, normal_series, make_sequence_batch, device, log_message)
        save_checkpoint(model, model_config, args.algo, os.path.join(run_dir, "memory.pt"))
    log_message("saved " + os.path.join(run_dir, "memory.pt"))


# Run the main function when this file is run directly.
if __name__ == "__main__":
    # The printing helper is needed here too (the World Models copy; both copies are identical).
    from algorithms.world_models.data import log_message as log_final_line
    # Catch any error so the log always ends with DONE or FAILED.
    try:
        main()
        # The last line of the log: the script finished.
        log_final_line("DONE")
    except Exception as error:
        # Say why the script failed, then pass the error on.
        log_final_line("FAILED: " + repr(error))
        raise
