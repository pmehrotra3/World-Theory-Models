# What this file is for:
#   Stage 10 of the pipeline: writes the report tables as Markdown from the data file of scripts/09_collect_results.py: the
#   summary over tasks (both held-out sets), per task the mean error at every n, the per-world table at n = 20 and
#   n = 500, the steps to recover, the repeat spread, the cheetah replicate, the sensitivity and ablation variants, the
#   base-model check and the hedged start.
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly:  python scripts/10_results_tables.py results/report_data.json results/tables.md

# json reads the data file; sys reads the arguments.
import json
import os
import sys
data = json.load(open(sys.argv[1]))
out = open(sys.argv[2], "w")
NAMES = data["model_names"]; TASKS = data["task_names"]
ORDER = ["cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy", "carracing"]
MODELS = ["world_models_normal", "world_theory_model_normal", "world_theory_model_normal_noknobs", "dreamer_style_normal",
          "tdmpc2_style_normal", "rim_style_normal", "dreamerv3_official_normal", "tdmpc2_official_normal", "wtm_kb", "wtm_ms",
          "wm_ms"]


def f(v):
    if v is None:
        return "–"
    return "%.2f" % v if v < 100 else "%.0f" % v


def w(line=""):
    out.write(line + "\n")


w("# World Theory Model against World Models, strict setting: tables")
w()
w("Both models trained on the normal world only (1,000 random-policy episodes per task, the task's VAE). After the change, "
  "each adapts from the same n transitions (random exploration). Evaluation: 10-step open-loop prediction error on fixed "
  "held-out episodes of the changed world, in units of one normal-world step; mean of 3 adaptation repeats. "
  "\"matched\" = the same 20 fixed episodes for every model; \"official\" = the held-out set used during adaptation.")
w()
# Summary over tasks.
for test_set in ["matched", "official"]:
    w("## Summary, %s set (mean over each task's worlds)" % test_set)
    w()
    w("| task | n | World Models | WTM (search + knobs) | WTM better by | WTM (no knobs) | worlds won (WTM vs WM) |")
    w("|---|---|---|---|---|---|---|")
    for t in ORDER:
        if t not in data["tasks"]:
            continue
        task = data["tasks"][t]; b = task["sets"][test_set]; ns = task["ns"]
        for n in [0, 20, 100, 500, 10000]:
            if n not in ns:
                continue
            i = ns.index(n)
            wm = b["mean"].get("world_models_normal"); wtm = b["mean"].get("world_theory_model_normal"); nok = b["mean"].get("world_theory_model_normal_noknobs")
            if not wm or not wtm or wm[i] is None or wtm[i] is None:
                continue
            won = 0; cnt = 0
            for world in task["worlds"]:
                a = b["per_world"]["world_theory_model_normal"][world][i]; d = b["per_world"]["world_models_normal"][world][i]
                if a is not None and d is not None:
                    cnt += 1; won += 1 if a < d else 0
            better = "%+.0f%%" % (100 * (wm[i] - wtm[i]) / wm[i])
            w("| %s | %d | %s | %s | %s | %s | %d / %d |" % (TASKS[t], n, f(wm[i]), f(wtm[i]), better, f(nok[i]) if nok else "–", won, cnt))
    w()
# Per task.
for t in ORDER:
    if t not in data["tasks"]:
        continue
    task = data["tasks"][t]; ns = task["ns"]
    w("## %s" % TASKS[t])
    w()
    for test_set in ["matched", "official"]:
        b = task["sets"][test_set]
        # The mean runs over the task's main worlds (CarRacing: the 7 main worlds; its 5 subtle worlds are in the
        # per-world table only).
        if len(task["main_worlds"]) == len(task["worlds"]):
            w("### Mean 10-step error over %d worlds, %s set" % (len(task["worlds"]), test_set))
        else:
            w("### Mean 10-step error over the %d main worlds (of %d), %s set" % (len(task["main_worlds"]), len(task["worlds"]), test_set))
        w()
        w("| model | " + " | ".join("n=%d" % n for n in ns) + " |")
        w("|---|" + "---|" * len(ns))
        for m in ["nothing_changes"] + MODELS:
            if m in b["mean"]:
                w("| %s | " % NAMES[m] + " | ".join(f(v) for v in b["mean"][m]) + " |")
        w()
        if test_set == "matched":
            for n in [20, 500]:
                if n not in ns:
                    continue
                i = ns.index(n)
                w("### Per world at n=%d, matched set" % n)
                w()
                # The models that have results in this task (the baselines only after their runs).
                present = []
                for m in MODELS:
                    if m in b["per_world"]:
                        present.append(m)
                w("| world | " + " | ".join(NAMES[m] for m in present) + " |")
                w("|---|" + "---|" * len(present))
                for world in task["worlds"]:
                    cells = []
                    for m in present:
                        cells.append(f(b["per_world"][m][world][i]))
                    w("| %s | %s |" % (world, " | ".join(cells)))
                w()
            w("### Steps to recover (first n with 50%% / 90%% of the error drop from n=0 to n=%d), matched set" % ns[-1])
            w()
            w("| world | WTM (search + knobs) | World Models | WTM (no knobs) |")
            w("|---|---|---|---|")
            for world in task["worlds"]:
                cells = []
                for m in ["world_theory_model_normal", "world_models_normal", "world_theory_model_normal_noknobs"]:
                    r = b["recover"].get(m, {}).get(world)
                    cells.append("%s / %s" % tuple("never" if x is None else str(x) for x in r) if r else "–")
                w("| %s | %s |" % (world, " | ".join(cells)))
            w()
            w("### Repeat spread (mean over worlds, per adaptation repeat), matched set")
            w()
            w("| run | " + " | ".join("n=%d" % n for n in ns) + " |")
            w("|---|" + "---|" * len(ns))
            for m in MODELS:
                for name, row in sorted(b["repeats"].get(m, {}).items()):
                    w("| %s | " % name + " | ".join(f(v) for v in row) + " |")
            w()
if "cheetah_faistos" in data:
    b = data["cheetah_faistos"]["sets"]["matched"]; ns = data["cheetah_faistos"]["ns"]
    w("## Cheetah, independent replicate (the same trained memories, adaptation and evaluation rerun on a second machine, 1 adaptation repeat), matched set")
    w()
    w("| model | " + " | ".join("n=%d" % n for n in ns) + " |")
    w("|---|" + "---|" * len(ns))
    for m in MODELS:
        if m in b["mean"]:
            w("| %s | " % NAMES[m] + " | ".join(f(v) for v in b["mean"][m]) + " |")
    w()
# The sensitivity and ablation variants: each compared with the main WTM and World Models on the worlds the variant
# has results for (one adaptation repeat per variant; the main rows here are the main run's first repeat, which shares
# the variant's exploration seed, so equal numbers mean the setting changed no decision).
SHOW_NS = [0, 5, 20, 100, 500, 10000]
if "variants" in data and data["variants"]:
    w("## Sensitivity and ablation (cheetah and hopper; one adaptation repeat per variant; matched set)")
    w()
    w("Each variant is compared with the main WTM and World Models on the same worlds (the main run's first repeat, which "
      "uses the variant's exploration seed). Mean 10-step error.")
    w()
    for task in ["cheetah_run", "hopper_stand"]:
        if task not in data["variants"]:
            continue
        block = data["variants"][task]; ns = block["ns"]
        keep = []
        for n in SHOW_NS:
            if n in ns:
                keep.append(ns.index(n))
        w("### " + TASKS[task])
        w()
        w("| variant | worlds | " + " | ".join("n=%d" % ns[i] for i in keep) + " |")
        w("|---|---|" + "---|" * len(keep))
        for row in block["rows"]:
            w("| **%s** | %d | " % (row["label"], row["worlds"]) + " | ".join(f(row["variant"][i]) for i in keep) + " |")
            w("| main WTM, same worlds | %d | " % row["worlds"] + " | ".join(f(row["main"][i]) for i in keep) + " |")
            w("| World Models, same worlds | %d | " % row["worlds"] + " | ".join(f(row["wm"][i]) for i in keep) + " |")
        w()
# The base-model check: both trained memories on the unchanged normal world (no change, no adaptation).
if "base" in data and data["base"]:
    w("## Base-model check: the unchanged normal world (no change, no adaptation)")
    w()
    w("10-step open-loop error of the two trained memories on the normal world itself, same unit as above. \"official\" = the "
      "held-out episodes of the training series; \"matched\" = 20 new episodes with uniformly random actions. A model that is "
      "already weak here cannot be rescued by adaptation.")
    w()
    w("| task | set | nothing changes | World Models | WTM | WTM early-stopped | WTM multi-step | World Models multi-step | WTM 1-step | World Models 1-step |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for task in ORDER:
        if task not in data["base"]:
            continue
        e = data["base"][task]
        for set_name in ["matched", "official"]:
            extra = []
            for name in ["wtm_kb", "wtm_ms", "wm_ms"]:
                if name in e:
                    extra.append(f(e[name][set_name]["mean1to10"]))
                else:
                    extra.append("–")
            w("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (TASKS.get(task, task), set_name, f(e["nothing_changes"][set_name]["mean1to10"]),
              f(e["world_models_normal"][set_name]["mean1to10"]), f(e["world_theory_model_normal"][set_name]["mean1to10"]), extra[0], extra[1], extra[2],
              f(e["world_theory_model_normal"][set_name]["step1"]), f(e["world_models_normal"][set_name]["step1"])))
    w()
# The same check for every trained memory, one pass on the lab server (all models on the same episodes).
if "base_all" in data and data["base_all"]:
    w("## Base-model check, every model (the unchanged normal world; one pass on the lab server)")
    w()
    w("10-step open-loop error of every trained memory on the normal world itself, before any change and any adaptation, "
      "all models scored on the same episodes in one run (runs/<task>/base_check_all/). The best model of each row is in bold. "
      "The CarRacing matched episodes use the official data-collection controller, as its evaluation does.")
    w()
    base_models = ["world_theory_model_normal", "world_models_normal", "dreamer_style_normal", "tdmpc2_style_normal",
                   "rim_style_normal", "dreamerv3_official_normal", "tdmpc2_official_normal"]
    w("| task | set | " + " | ".join(NAMES[m] for m in base_models) + " | WTM multi-step | World Models multi-step | nothing changes |")
    w("|---|---|" + "---|" * (len(base_models) + 3))
    for task in ORDER:
        if task not in data["base_all"]:
            continue
        e = data["base_all"][task]
        for set_name in ["matched", "official"]:
            values = []
            for m in base_models:
                values.append(e[m][set_name]["mean1to10"])
            best = min(values)
            cells = []
            for v in values:
                if v == best:
                    cells.append("**" + f(v) + "**")
                else:
                    cells.append(f(v))
            extra = []
            for name in ["wtm_ms", "wm_ms"]:
                if name in e:
                    extra.append(f(e[name][set_name]["mean1to10"]))
                else:
                    extra.append("–")
            w("| %s | %s | %s | %s | %s | %s |" % (TASKS.get(task, task), set_name, " | ".join(cells), extra[0], extra[1],
              f(e["nothing_changes"][set_name]["mean1to10"])))
    w()
# The hedged start (every motor gain 0.5 before any data), scored at n = 0 only.
if "hedged" in data and data["hedged"]:
    w("## Hedged start at n = 0 (every motor gain 0.5 until data arrives), matched set")
    w()
    w("Mean 10-step error before any data of the changed world, and per world. \"Nothing changes\" predicts no change.")
    w()
    HEDGED = ["nothing_changes", "world_models_normal", "world_theory_model_normal", "world_theory_model_normal_prior05"]
    HEDGED_NAMES = ["nothing changes", "World Models", "WTM", "WTM, hedged start"]
    for task in ["cheetah_run", "hopper_stand", "finger_spin"]:
        if task not in data["hedged"]:
            continue
        e = data["hedged"][task]
        worlds = sorted(e["world_theory_model_normal_per_world"].keys())
        w("### " + TASKS[task])
        w()
        w("| world | " + " | ".join(HEDGED_NAMES) + " |")
        w("|---|" + "---|" * len(HEDGED))
        cells = []
        for m in HEDGED:
            cells.append(f(e.get(m)))
        w("| **mean** | " + " | ".join(cells) + " |")
        for world in worlds:
            cells = []
            for m in HEDGED:
                cells.append(f(e[m + "_per_world"].get(world)))
            w("| %s | " % world + " | ".join(cells) + " |")
        w()
out.close()
print("written", sys.argv[2])


# The main result as ONE table (results.csv, next to the Markdown file): for every task and model the mean 10-step
# prediction error at every n, as the mean over the task's changed worlds ("ALL (mean)") and for every changed world.
# Mean over the adaptation seeds; lower is better; an empty cell means that n was not run (the car stops at 100).
SUMMARY_TASKS = ["cheetah_run", "finger_spin", "reacher_easy", "carracing", "hopper_stand", "walker_walk"]
SUMMARY_MODELS = [["world_theory_model_normal", "WTM (ours)"], ["world_models_normal", "World Models"],
                  ["dreamer_style_normal", "DreamerV3-style"], ["tdmpc2_style_normal", "TD-MPC2-style"],
                  ["rim_style_normal", "RIM"], ["dreamerv3_official_normal", "DreamerV3 RSSM (official)"],
                  ["tdmpc2_official_normal", "TD-MPC2 dynamics (official)"], ["nothing_changes", "Nothing changes"]]
SUMMARY_NS = [0, 1, 5, 20, 50, 100, 500, 2500, 10000]


# What it does:
#   One line of results.csv: the errors of one model at every n of SUMMARY_NS.
# Inputs:
#   task_name, world_name, model_name: strings.   ns: the task's list of n.   values: the errors, one per n of ns.
# Returns:
#   string (one CSV line, no newline).
def summary_line(task_name, world_name, model_name, ns, values):
    cells = [task_name, world_name, model_name]
    for n in SUMMARY_NS:
        if n in ns and values[ns.index(n)] is not None:
            cells.append("%.3f" % values[ns.index(n)])
        else:
            cells.append("")
    return ",".join(cells)


summary_path = os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "results.csv")
summary_lines = []
header = ["task", "changed_world", "model"]
for n in SUMMARY_NS:
    header.append("error_n%d" % n)
summary_lines.append(",".join(header))
for task in SUMMARY_TASKS:
    if task not in data["tasks"]:
        continue
    entry = data["tasks"][task]
    matched = entry["sets"]["matched"]
    for model, model_name in SUMMARY_MODELS:
        if model in matched["mean"]:
            summary_lines.append(summary_line(task, "ALL (mean)", model_name, entry["ns"], matched["mean"][model]))
    for world in entry["worlds"]:
        for model, model_name in SUMMARY_MODELS:
            if model in matched["per_world"] and world in matched["per_world"][model]:
                summary_lines.append(summary_line(task, world, model_name, entry["ns"], matched["per_world"][model][world]))
summary_file = open(summary_path, "w")
summary_file.write("\n".join(summary_lines) + "\n")
summary_file.close()
print("written", summary_path)
