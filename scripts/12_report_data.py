# What this file is for:
#   Stage 12 of the pipeline: builds the data file of the report from the fair-test CSVs (<results folder>/<task>/matched_normal/,
#   matched_sens/, matched_n0/, base_check/ and the cheetah replicate): for every task and model the mean 10-step error
#   over the task's worlds at every n (mean of the repeats), the per-world errors, the per-repeat means (spread), the
#   steps to recover (first n with 50% / 90% of the error drop from n=0 to the largest n), the sensitivity and ablation
#   variants, the hedged-start test and the base-model check. Both held-out sets are kept ("matched": the same 20 fixed
#   episodes for every model; "official": the adaptation held-out set).
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly:  python scripts/12_report_data.py results/csv results/report_data.json
#   The first argument is the folder that holds one sub-folder of result CSVs per task (the released copies are in
#   results/csv).
#   scripts/13_report_tables.py turns its output into the Markdown tables; the results page reads it as well.

# csv reads the result files; glob lists them; os builds paths; re parses run names; sys reads the arguments;
# json writes the output; collections groups the rows.
import csv
import glob
import os
import re
import sys
import json
import collections
root = sys.argv[1]; out_path = sys.argv[2]
TASKS = {"cheetah_run": "Cheetah", "walker_walk": "Walker", "hopper_stand": "Hopper", "finger_spin": "Finger",
         "reacher_easy": "Reacher", "carracing": "CarRacing"}
MODELS = {"world_models_normal": "World Models", "world_theory_model_normal": "WTM (search + knobs)",
          "world_theory_model_normal_noknobs": "WTM (no knobs)", "nothing_changes": "Nothing changes",
          "dreamer_style_normal": "DreamerV3-style", "tdmpc2_style_normal": "TD-MPC2-style", "rim_style_normal": "RIM-style",
          "dreamerv3_official_normal": "DreamerV3 (official RSSM)", "tdmpc2_official_normal": "TD-MPC2 (official)",
          "wtm_kb": "WTM (early-stopping memory)", "wtm_ms": "WTM (multi-step memory)", "wm_ms": "World Models (multi-step memory)",
          "wtm_shared": "WTM (shared settings)", "wtm_ms_shared": "WTM (multi-step + shared settings)"}
MASSIVE = ["DisableHalf", "WeakAll", "SwapSides", "FlipAll", "HeavyGravity", "HugeDamping"]
# The worlds a task's means are taken over, when that is not all of them. Empty: every task, CarRacing included,
# is averaged over all of its changed worlds.
MAIN_WORLDS = {}


def mean(values):
    return sum(values) / len(values)


# What it does:
#   Gives a run name the form used in the released results. A fresh run made by scripts/run.sh names its runs after
#   the algorithm ("world_models", "world_models_r1"); the released CSVs carry the study's names ("world_models_normal",
#   "world_models_normal_r1"). Both mean the same model, so the first form is turned into the second.
# Inputs:
#   name: string, the "algo" column of a fair-test CSV.
# Returns:
#   string, the name with "_normal" added when that makes it a known model.
def canonical(name):
    match = re.match(r"^(.*?)(_r\d)?$", name)
    base = match.group(1)
    suffix = match.group(2) or ""
    if base not in MODELS and base + "_normal" in MODELS:
        base = base + "_normal"
    return base + suffix


def analyse(folder, main_worlds=None):
    d = collections.defaultdict(list)          # (set, model, world, n) -> errors over repeats
    per_repeat = collections.defaultdict(list)  # (set, run name, n) -> errors over worlds
    for f in sorted(glob.glob(folder + "/*.csv")):
        world = os.path.basename(f)[:-4]
        for r in csv.DictReader(open(f)):
            # Only a fresh run's folder ("matched") uses the short names; the released folders are read as they are
            # (some of them also hold earlier runs under the short names, which are not part of the study).
            run_name = r["algo"]
            if os.path.basename(folder) == "matched":
                run_name = canonical(run_name)
            base = re.sub(r"_r\d$", "", run_name)
            if base not in MODELS:
                continue
            value = float(r["error_mean1to10"])
            d[(r["test_set"], base, world, int(r["n"]))].append(value)
            per_repeat[(r["test_set"], run_name, int(r["n"]))].append(value)
    worlds = sorted(set(k[2] for k in d)); ns = sorted(set(k[3] for k in d))
    # The worlds the means are taken over (the main set when one is given and its worlds have results).
    mean_worlds = worlds
    if main_worlds is not None:
        mean_worlds = [w for w in main_worlds if w in worlds]
    result = {"worlds": worlds, "main_worlds": mean_worlds, "ns": ns, "sets": {}}
    for test_set in ["matched", "official"]:
        block = {"mean": {}, "per_world": {}, "recover": {}, "repeats": {}, "small_massive": {}}
        for model in MODELS:
            series = []
            for n in ns:
                vals = [mean(d[(test_set, model, w, n)]) for w in mean_worlds if (test_set, model, w, n) in d]
                series.append(mean(vals) if len(vals) == len(mean_worlds) else None)
            if all(v is None for v in series):
                continue
            block["mean"][model] = series
            block["per_world"][model] = {w: [mean(d[(test_set, model, w, n)]) if (test_set, model, w, n) in d else None
                                             for n in ns] for w in worlds}
            # Small (one-motor or one background setting) against massive worlds.
            for group, members in [("small", [w for w in mean_worlds if w not in MASSIVE]), ("massive", [w for w in mean_worlds if w in MASSIVE])]:
                rows = []
                for n in ns:
                    vals = [mean(d[(test_set, model, w, n)]) for w in members if (test_set, model, w, n) in d]
                    rows.append(mean(vals) if vals and len(vals) == len(members) else None)
                block["small_massive"].setdefault(model, {})[group] = rows
            # Steps to recover.
            if model != "nothing_changes":
                rec = {}
                for w in worlds:
                    if (model, w) and (test_set, model, w, 0) in d and (test_set, model, w, ns[-1]) in d:
                        e0 = mean(d[(test_set, model, w, 0)]); final = mean(d[(test_set, model, w, ns[-1])])
                        marks = []
                        for share in [0.5, 0.9]:
                            target = e0 - share * (e0 - final); hit = None
                            for n in ns:
                                if (test_set, model, w, n) in d and mean(d[(test_set, model, w, n)]) <= target:
                                    hit = n; break
                            marks.append(hit)
                        rec[w] = marks
                block["recover"][model] = rec
            # Per-repeat means over worlds (the spread).
            reps = {}
            for key in per_repeat:
                if key[0] == test_set and re.sub(r"_r\d$", "", key[1]) == model:
                    reps.setdefault(key[1], {})[key[2]] = mean(per_repeat[key])
            block["repeats"][model] = {name: [reps[name].get(n) for n in ns] for name in sorted(reps)}
        result["sets"][test_set] = block
    return result


data = {"tasks": {}, "task_names": TASKS, "model_names": MODELS}
# CarRacing's fair test uses matched episodes of the data-collection policy ("official") when they exist, else the
# "driving" ones: with uniformly random pedals the car crawls and predicting "nothing changes" passes the test.
for task in TASKS:
    folder = os.path.join(root, task, "matched_normal")
    # A fresh run made by scripts/run.sh writes its fair test to <task>/matched/.
    if not glob.glob(folder + "/*.csv"):
        folder = os.path.join(root, task, "matched")
    if task == "carracing":
        for car_folder in ["matched_official", "matched_driving"]:
            if glob.glob(os.path.join(root, task, car_folder, "*.csv")):
                folder = os.path.join(root, task, car_folder)
                break
    if glob.glob(folder + "/*.csv"):
        data["tasks"][task] = analyse(folder, MAIN_WORLDS.get(task))
faistos = os.path.join(root, "cheetah_run", "matched_normal_faistos")
if glob.glob(faistos + "/*.csv"):
    data["cheetah_faistos"] = analyse(faistos)
# The sensitivity / ablation variants (cheetah, hopper): each compared with the main WTM and World Models on the worlds
# the variant has results for; and the hedged-start test at n = 0.
VARIANT_LABELS = {"hold00": "held-out gate 0% (main: 2%)", "hold05": "held-out gate 5%", "hold10": "held-out gate 10%",
                  "nofinetune": "no fine-tune edit", "norelink": "no re-link edit", "nosettings": "no settings edit",
                  "noknobs": "no gains and offsets",
                  "strict20": "edits need 20 transitions (main: 2)", "strict20_hold05": "20 transitions and a 5% gate"}


def load_folder(folder):
    d = collections.defaultdict(list)
    for f in glob.glob(folder + "/*.csv"):
        world = os.path.basename(f)[:-4]
        for r in csv.DictReader(open(f)):
            if r["test_set"] != "matched":
                continue
            d[(re.sub(r"_r\d$", "", r["algo"]), world, int(r["n"]))].append(float(r["error_mean1to10"]))
    return d


data["variants"] = {}
for task in ["cheetah_run", "hopper_stand"]:
    folder = os.path.join(root, task, "matched_sens")
    if not glob.glob(folder + "/*.csv"):
        continue
    d = load_folder(folder)
    worlds = sorted(set(k[1] for k in d)); ns = sorted(set(k[2] for k in d))
    rows = []
    for key, label in VARIANT_LABELS.items():
        name = "world_theory_model_normal_" + key
        have = [w for w in worlds if (name, w, ns[-1]) in d]
        if not have:
            continue
        def series(model):
            out = []
            for n in ns:
                per = [mean(d[(model, w, n)]) for w in have if (model, w, n) in d]
                out.append(mean(per) if len(per) == len(have) else None)
            return out
        # The variant's error per world and round, so that tables can average all their rows over the same worlds.
        per_world = {}
        for w in have:
            per_world[w] = []
            for n in ns:
                per_world[w].append(mean(d[(name, w, n)]) if (name, w, n) in d else None)
        rows.append({"key": key, "label": label, "worlds": len(have), "variant": series(name),
                     "main": series("world_theory_model_normal"), "wm": series("world_models_normal"),
                     "per_world": per_world})
    # The main WTM's error per world and round in the same folder.
    main_per_world = {}
    for w in worlds:
        if ("world_theory_model_normal", w, ns[-1]) in d:
            main_per_world[w] = []
            for n in ns:
                key_n = ("world_theory_model_normal", w, n)
                main_per_world[w].append(mean(d[key_n]) if key_n in d else None)
    data["variants"][task] = {"ns": ns, "rows": rows, "main_per_world": main_per_world}
# The base-model check (scripts/10_base_check.py): both trained memories and the baseline on the UNCHANGED normal world
# (official = held-out training episodes, matched = 20 new random-action episodes); 10-step error, same unit as above.
data["base"] = {}
for task in ["cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy", "carracing"]:
    path = os.path.join(root, task, "base_check", "Normal.csv")
    if not os.path.exists(path):
        continue
    entry = {}
    for r in csv.DictReader(open(path)):
        entry.setdefault(r["algo"], {})[r["test_set"]] = {"step1": float(r["error_step1"]),
                                                          "mean1to10": float(r["error_mean1to10"]),
                                                          "mean1to30": float(r["error_mean1to30"])}
    data["base"][task] = entry
# The same check for EVERY trained memory (the two main ones, the five rivals and, on hopper and walker, the multi-step
# and early-stopped memories), run in one pass on the lab server, so all models are
# scored on the same episodes: <results folder>/<task>/base_check_all/Normal.csv.
data["base_all"] = {}
for task in ["cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy", "carracing"]:
    path = os.path.join(root, task, "base_check_all", "Normal.csv")
    if not os.path.exists(path):
        continue
    entry = {}
    for r in csv.DictReader(open(path)):
        entry.setdefault(r["algo"], {})[r["test_set"]] = {"step1": float(r["error_step1"]),
                                                          "mean1to10": float(r["error_mean1to10"]),
                                                          "mean1to30": float(r["error_mean1to30"])}
    data["base_all"][task] = entry
data["hedged"] = {}
for task in ["cheetah_run", "hopper_stand", "finger_spin"]:
    folder = os.path.join(root, task, "matched_n0")
    if not glob.glob(folder + "/*.csv"):
        continue
    d = load_folder(folder)
    worlds = sorted(set(k[1] for k in d))
    entry = {}
    for m in ["nothing_changes", "world_models_normal", "world_theory_model_normal", "world_theory_model_normal_prior05"]:
        vals = [mean(d[(m, w, 0)]) for w in worlds if (m, w, 0) in d]
        entry[m] = mean(vals) if vals else None
        entry[m + "_per_world"] = {w: mean(d[(m, w, 0)]) for w in worlds if (m, w, 0) in d}
    data["hedged"][task] = entry
json.dump(data, open(out_path, "w"))
for task in data["tasks"]:
    m = data["tasks"][task]["sets"]["matched"]["mean"]
    ns = data["tasks"][task]["ns"]
    print(task.ljust(13), "n:", ns)
    for model in m:
        print("   ", model.ljust(36), " ".join("%6.2f" % v if v is not None else "     -" for v in m[model]))
print("written", out_path, os.path.getsize(out_path), "bytes")
