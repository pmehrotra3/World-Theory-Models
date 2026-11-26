# What this file is for:
#   Collects everything the multi-task report shows: the scores, the adaptation errors and small film strips of every
#   task in its normal and altered worlds (same start, same actions). It writes reports/assets/data.json and *.jpg.
# Which scripts use it:
#   None. Run from the project root on the server: .venv/bin/python .claude/jobs/report_assets.py

# base64 and io are not needed: the images are saved as files.
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.getcwd())
import numpy as np
import yaml
from PIL import Image
import gymnasium
import envs

OUT = "reports/assets"
os.makedirs(OUT, exist_ok=True)
TASKS = ["cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"]
data = {"scores": {}, "matched": {}, "retrain": {}, "controller": {}, "params": {}}

# 1. Scores: mean and standard deviation over the evaluation episodes, per task, run and world.
for task in TASKS + ["carracing"]:
    data["scores"][task] = {}
    for folder in sorted(glob.glob("runs/" + task + "/*/0")):
        run = folder.split("/")[2]
        row = {}
        for path in glob.glob(folder + "/eval_*-v0.txt"):
            world = re.sub(r"^eval_[A-Za-z]+WM-?", "", os.path.basename(path)).replace("-v0.txt", "").replace("v0.txt", "")
            text = open(path).read()
            values = []
            for key in ["mean_return", "std_return", "episodes"]:
                values.append(float(re.search(key + r" ([-0-9.e]+)", text).group(1)))
            row[world if world != "" else "normal"] = values
        if len(row) > 0:
            data["scores"][task][run] = row

# 2. The fair adaptation test: error over 10 steps against the number of transitions.
for task in TASKS:
    data["matched"][task] = {}
    changes = yaml.safe_load(open("configs/" + task + "/experiment.yaml"))["phase2"]["changes"]
    for change in changes:
        entry = {"lines": {}}
        for row in csv.DictReader(open("runs/" + task + "/matched/" + change + ".csv")):
            if row["test_set"] != "matched":
                continue
            value = float(row["error_mean1to10"])
            if row["algo"] == "nothing_changes":
                entry["baseline"] = value
            else:
                key = row["algo"] + "|" + row["edit_order"]
                entry["lines"].setdefault(key, []).append([int(row["n"]), value])
        data["matched"][task][change] = entry

# 3. Controller training: the evaluation every 25 generations.
for task in TASKS:
    data["controller"][task] = {}
    for path in sorted(glob.glob("runs/logs/" + task + "/05_world_*.log")):
        points = []
        for found in re.finditer(r"EVAL generation (\d+): mean solution on \d+ episodes = ([-0-9.]+)", open(path).read()):
            points.append([int(found.group(1)), float(found.group(2))])
        data["controller"][task][os.path.basename(path)[3:-4]] = points

# 4. Retraining test on cheetah.
for line in open("runs/logs/retrain_test.log"):
    parts = line.split()
    if len(parts) > 5 and parts[1] in ["SwapSides", "DisableHalf"]:
        points = []
        for index in range(3, len(parts), 2):
            points.append([int(parts[index].rstrip(":")), float(parts[index + 1])])
        data["retrain"][parts[0] + "|" + parts[1] + "|" + parts[2]] = points

# 5. Sizes of the trained memories.
import torch
for run in ["world_models", "world_theory_model", "world_theory_model_aux"]:
    checkpoint = torch.load("runs/cheetah_run/" + run + "/0/memory.pt", map_location="cpu", weights_only=False)
    for value in (checkpoint.values() if isinstance(checkpoint, dict) else []):
        if isinstance(value, dict):
            total = 0
            for tensor in value.values():
                if hasattr(tensor, "numel"):
                    total = total + tensor.numel()
            if total > 1000:
                data["params"][run] = total

json.dump(data, open(OUT + "/data.json", "w"))

# 6. Film strips: the same start and the same random actions (each held for 8 steps) in every world.
PREFIX = {"cheetah_run": "CheetahRunWM", "walker_walk": "WalkerWalkWM", "hopper_stand": "HopperStandWM",
          "finger_spin": "FingerSpinWM", "reacher_easy": "ReacherEasyWM"}
for task in TASKS:
    module = __import__("envs." + task + ".base", fromlist=["CAMERA_ID"])
    changes = yaml.safe_load(open("configs/" + task + "/experiment.yaml"))["phase2"]["changes"]
    for change in ["normal"] + changes:
        name = PREFIX[task] + ("-v0" if change == "normal" else "-" + change + "-v0")
        env = gymnasium.make(name)
        env.reset(seed=11)
        actions = np.random.default_rng(3).uniform(-1, 1, (20, env.action_space.shape[0])).astype(np.float32)
        frames = []
        for step in range(61):
            if step % 15 == 0:
                physics = env.unwrapped.inner_env.physics
                frames.append(physics.render(height=144, width=144, camera_id=module.CAMERA_ID).copy())
            env.step(actions[step // 8])
        Image.fromarray(np.concatenate(frames, axis=1)).save(OUT + "/" + task + "_" + change + ".jpg", quality=80)
        env.close()
env = gymnasium.make("CarRacingWM-v0")
frame, info = env.reset(seed=11)
for step in range(60):
    frame, reward, terminated, truncated, info = env.step(np.array([0.0, 0.3, 0.0], dtype=np.float32))
Image.fromarray(np.asarray(frame)).resize((144, 144), Image.BICUBIC).save(OUT + "/carracing_normal.jpg", quality=85)
print("DONE", len(glob.glob(OUT + "/*.jpg")), data["params"])
