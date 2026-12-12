# What this file does:
#   The visualiser: draws the results from a results data file (the JSON written by scripts/09_collect_results.py).
#   It has two uses.
#     1. The report (no arguments): reads results/report_data.json and results/probe_data.json (the released results)
#        and writes every figure of the report to report/figures/*.pdf and every table to report/tables/*.tex, so that
#        no number in the report is typed in by hand (the report \input{}s the tables).
#     2. Your own run (--data and --out): reads the data file of a run made by scripts/run.sh and writes, for whatever
#        tasks and models that run has, the error curves (curves.pdf: 10-step error against n, one panel per task)
#        and the same numbers as one table (results.csv, next to the figures folder).
# Which scripts use it:
#   python scripts/11_plot_results.py                                                    # the report's figures and tables
#   python scripts/11_plot_results.py --data runs/<name>/results.json --out runs/<name>/figures      # your own run
#   scripts/run.sh calls it (its  plot  stage, and  report  when the report is made).

# argparse reads the command-line arguments.
import argparse
# json reads the data files; os builds paths.
import json
import os

# matplotlib draws the figures (no display needed).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# The project root (the folder above scripts/) and the report's output folders.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES = os.path.join(ROOT, "report", "figures")
TABLES = os.path.join(ROOT, "report", "tables")

# The tasks in report order and their display names.
TASKS = [["cheetah_run", "Cheetah"], ["finger_spin", "Finger"], ["reacher_easy", "Reacher"], ["carracing", "CarRacing"],
         ["hopper_stand", "Hopper"], ["walker_walk", "Walker"]]
# The models in table order: run name, display name.
MODELS = [["world_theory_model_normal", "WTM (ours)"], ["world_models_normal", "World Models"],
          ["dreamer_style_normal", "DreamerV3-style"], ["tdmpc2_style_normal", "TD-MPC2-style"],
          ["rim_style_normal", "RIM"], ["dreamerv3_official_normal", "DreamerV3 RSSM"],
          ["tdmpc2_official_normal", "TD-MPC2 dynamics"]]
# Colours: the WTM, World Models, the five rivals (muted), nothing changes.
COLOR_WTM = "#1b7f79"
COLOR_WM = "#9a6b2f"
COLOR_RIVALS = ["#7a7a7a", "#a0a0a0", "#bdbdbd", "#5c5c5c", "#8f8f8f"]


# What it does:
#   Formats a number with the given decimals, or a dash when missing.
# Inputs:
#   value: float or None.   decimals: integer.
# Returns:
#   string.
def fmt(value, decimals=2):
    if value is None:
        return "--"
    return ("%." + str(decimals) + "f") % value


# What it does:
#   The mean error of one model at one round for one task, or None.
# Inputs:
#   task: the task entry of report_data.   model: run name.   n: integer.   test_set: "matched" or "official".
# Returns:
#   float or None.
def mean_at(task, model, n, test_set="matched"):
    means = task["sets"][test_set]["mean"]
    if model not in means or n not in task["ns"]:
        return None
    value = means[model][task["ns"].index(n)]
    return value


# What it does:
#   Counts the worlds (of the task's main worlds) where model_a has the lower error than model_b at round n.
# Inputs:
#   task: the task entry.   model_a, model_b: run names.   n: integer.   test_set: string.
# Returns:
#   wins: integer.   total: integer.
def wins_at(task, model_a, model_b, n, test_set="matched"):
    per_world = task["sets"][test_set]["per_world"]
    index = task["ns"].index(n)
    wins = 0
    total = 0
    for world in task["main_worlds"]:
        if model_a not in per_world or model_b not in per_world:
            continue
        a = per_world[model_a][world][index]
        b = per_world[model_b][world][index]
        if a is None or b is None:
            continue
        total = total + 1
        if a < b:
            wins = wins + 1
    return wins, total


# What it does:
#   Writes one LaTeX fragment.
# Inputs:
#   name: file name without folder.   lines: list of strings.
# Returns: nothing.
def write_table(name, lines):
    with open(os.path.join(TABLES, name), "w") as table_file:
        table_file.write("\n".join(lines) + "\n")


# What it does:
#   Figure 1 of the results: the error against n for every task and all seven models. The memories trained with
#   the multi-step loss are drawn separately (figure_multistep).
# Inputs:
#   data: the report data.
# Returns: nothing (writes figures/curves.pdf).
def figure_curves(data):
    figure, axes = plt.subplots(2, 3, figsize=(7.0, 4.2))
    for index in range(len(TASKS)):
        key, name = TASKS[index]
        task = data["tasks"][key]
        axis = axes[index // 3][index % 3]
        ns = task["ns"]
        positions = list(range(len(ns)))
        means = task["sets"]["matched"]["mean"]
        # The five further baselines first (thin), then World Models and ours on top (thick).
        for model_index in range(len(WORLD_MODELS) - 1, -1, -1):
            model, label, color = WORLD_MODELS[model_index]
            line_width = 1.0
            marker_size = 2.2
            if model_index < 2:
                line_width = 1.6
                marker_size = 3
            axis.plot(positions, means[model], color=color, marker="o", markersize=marker_size, linewidth=line_width,
                      label=label, zorder=10 - model_index)
        labels = []
        for n in ns:
            if n >= 1000:
                labels.append(str(n // 1000) + "k")
            else:
                labels.append(str(n))
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=6)
        axis.tick_params(axis="y", labelsize=6)
        axis.set_title(name, fontsize=8)
        axis.set_ylim(bottom=0)
        axis.grid(True, color="#e6e6e6", linewidth=0.5)
        for side in ["top", "right"]:
            axis.spines[side].set_visible(False)
        if index % 3 == 0:
            axis.set_ylabel("10-step error", fontsize=7)
        if index >= 3:
            axis.set_xlabel("$n$ real transitions", fontsize=7)
    handles, labels = axes[1][2].get_legend_handles_labels()
    # The legend in the order ours, World Models, then the further baselines (they were drawn in reverse).
    handles.reverse()
    labels.reverse()
    figure.legend(handles, labels, loc="upper center", ncol=7, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.02),
                  columnspacing=1.0, handlelength=1.4)
    figure.tight_layout(rect=[0, 0, 1, 0.95])
    figure.savefig(os.path.join(FIGURES, "curves.pdf"), bbox_inches="tight")
    plt.close(figure)


# The seven models of the per-world figure, in drawing order, with their colours: ours, World Models, then the five
# further baselines (the two DreamerV3 memories share a hue, and so do the two TD-MPC2 memories).
WORLD_MODELS = [["world_theory_model_normal", "WTM (ours)", "#1b7f79"],
                ["world_models_normal", "World Models", "#9a6b2f"],
                ["dreamer_style_normal", "DreamerV3-style", "#3b6ea5"],
                ["dreamerv3_official_normal", "DreamerV3 RSSM", "#9dbfe0"],
                ["tdmpc2_style_normal", "TD-MPC2-style", "#7d4f9e"],
                ["tdmpc2_official_normal", "TD-MPC2 dynamics", "#c7a9dc"],
                ["rim_style_normal", "RIM", "#8a8a8a"]]
# The order and the plain names of the worlds in the per-world figure (the names of the table of changed worlds).
WORLD_ORDER = [["Disable0", "Disable one"], ["Weak", "Weaken one"], ["Swap0", "Swap two"], ["Flip0", "Reverse one"],
               ["LowFriction", "Surroundings, small"], ["HighDamping", "Surroundings, small"],
               ["DisableHalf", "Disable half"], ["WeakAll", "Weaken all"], ["SwapSides", "Swap sides"],
               ["FlipAll", "Reverse all"], ["HeavyGravity", "Surroundings, large"], ["HugeDamping", "Surroundings, large"],
               ["NoGas", "No gas"], ["NoBrake", "No brake"], ["NoSteer", "No steering"], ["WeakGas", "Weak gas"],
               ["WeakSteer", "Weak steering"], ["SwapPedalsWeakSteer", "Swap pedals, weak steering"],
               ["SwapPedals", "Swap pedals"], ["FlipSteer", "Reverse steering"], ["StuckRight", "Steering stuck right"],
               ["StuckLeft", "Steering stuck left"], ["AlwaysGas", "Gas stuck on"], ["LowGrip", "Low grip"]]


# What it does:
#   Puts the worlds of one task in the order of WORLD_ORDER and gives each its plain name.
# Inputs:
#   worlds: list of world names of the task (for example "Swap03").
# Returns:
#   list of [world name, plain name] pairs.
def ordered_worlds(worlds):
    pairs = []
    for entry in WORLD_ORDER:
        prefix = entry[0]
        for world in worlds:
            # An exact name, or the one-component worlds whose name ends in the component number ("Weak3", "Swap03").
            matches = world == prefix
            if prefix in ["Weak", "Swap0"] and world.startswith(prefix) and world[len(prefix):].isdigit():
                matches = True
            already = False
            for pair in pairs:
                if pair[0] == world:
                    already = True
            if matches and not already:
                pairs.append([world, entry[1]])
    return pairs


# What it does:
#   The per-world figure: for every task, the error of all seven models in every changed world after n transitions
#   (one group of bars per world).
# Inputs:
#   data: the report data.   n: the round shown.
# Returns: nothing (writes figures/worlds_all.pdf).
def figure_worlds_all(data, n):
    figure, axes = plt.subplots(3, 2, figsize=(7.0, 7.2))
    for index in range(len(TASKS)):
        key, name = TASKS[index]
        task = data["tasks"][key]
        axis = axes[index // 2][index % 2]
        per_world = task["sets"]["matched"]["per_world"]
        round_index = task["ns"].index(n)
        pairs = ordered_worlds(task["worlds"])
        width = 0.8 / len(WORLD_MODELS)
        for model_index in range(len(WORLD_MODELS)):
            model, label, color = WORLD_MODELS[model_index]
            heights = []
            positions = []
            for world_index in range(len(pairs)):
                heights.append(per_world[model][pairs[world_index][0]][round_index])
                positions.append(world_index - 0.4 + width * (model_index + 0.5))
            axis.bar(positions, heights, width=width * 0.92, color=color, label=label)
        tick_labels = []
        for pair in pairs:
            tick_labels.append(pair[1])
        axis.set_xticks(list(range(len(pairs))))
        axis.set_xticklabels(tick_labels, fontsize=5.5, rotation=40, ha="right", rotation_mode="anchor")
        axis.tick_params(axis="y", labelsize=6)
        axis.set_title(name, fontsize=8)
        axis.grid(True, axis="y", color="#e6e6e6", linewidth=0.5)
        axis.set_axisbelow(True)
        for side in ["top", "right"]:
            axis.spines[side].set_visible(False)
        if index % 2 == 0:
            axis.set_ylabel("10-step error at $n=" + str(n) + "$", fontsize=7)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=7, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.0),
                  columnspacing=1.0, handlelength=1.2)
    figure.tight_layout(rect=[0, 0, 1, 0.97])
    figure.savefig(os.path.join(FIGURES, "worlds_all.pdf"), bbox_inches="tight")
    plt.close(figure)


# What it does:
#   The figure of the multi-step ablation: for every task that has memories trained with the multi-step loss (hopper
#   and walker), the error against n of both memories with the single-step loss (solid) and the multi-step loss (dashed).
# Inputs:
#   data: the report data.
# Returns: nothing (writes figures/multistep.pdf).
def figure_multistep(data):
    # The tasks that have the multi-step memories.
    chosen = []
    for index in range(len(TASKS)):
        key, name = TASKS[index]
        if "wtm_ms" in data["tasks"][key]["sets"]["matched"]["mean"]:
            chosen.append((key, name))
    if len(chosen) == 0:
        return
    figure, axes = plt.subplots(1, len(chosen), figsize=(3.4 * len(chosen) / 2.0 + 1.6, 2.3), squeeze=False)
    for index in range(len(chosen)):
        key, name = chosen[index]
        task = data["tasks"][key]
        axis = axes[0][index]
        ns = task["ns"]
        positions = list(range(len(ns)))
        means = task["sets"]["matched"]["mean"]
        axis.plot(positions, means["world_models_normal"], color=COLOR_WM, marker="o", markersize=3, linewidth=1.4, label="World Models, single-step")
        axis.plot(positions, means["world_theory_model_normal"], color=COLOR_WTM, marker="o", markersize=3, linewidth=1.4, label="WTM, single-step")
        axis.plot(positions, means["wm_ms"], color=COLOR_WM, marker="s", markersize=2.5, linewidth=1.0, linestyle="--", label="World Models, multi-step")
        axis.plot(positions, means["wtm_ms"], color=COLOR_WTM, marker="s", markersize=2.5, linewidth=1.0, linestyle="--", label="WTM, multi-step")
        labels = []
        for n in ns:
            if n >= 1000:
                labels.append(str(n // 1000) + "k")
            else:
                labels.append(str(n))
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=6)
        axis.tick_params(axis="y", labelsize=6)
        axis.set_title(name, fontsize=8)
        axis.set_ylim(bottom=0)
        axis.grid(True, color="#e6e6e6", linewidth=0.5)
        for side in ["top", "right"]:
            axis.spines[side].set_visible(False)
        if index == 0:
            axis.set_ylabel("10-step error", fontsize=7)
        axis.set_xlabel("$n$ real transitions", fontsize=7)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    figure.tight_layout(rect=[0, 0, 1, 0.86])
    figure.savefig(os.path.join(FIGURES, "multistep.pdf"), bbox_inches="tight")
    plt.close(figure)


# What it does:
#   The rivals figure: the error of every model at n = 0, 20 and 500 (car: 100) for every task, as grouped bars.
# Inputs:
#   data: the report data.
# Returns: nothing (writes figures/rivals.pdf).
def figure_rivals(data):
    figure, axes = plt.subplots(2, 3, figsize=(7.0, 4.0))
    colors = [COLOR_WTM, COLOR_WM] + COLOR_RIVALS
    for index in range(len(TASKS)):
        key, name = TASKS[index]
        task = data["tasks"][key]
        axis = axes[index // 3][index % 3]
        late = 100 if key == "carracing" else 500
        rounds = [0, 20, late]
        width = 0.8 / len(MODELS)
        for model_index in range(len(MODELS)):
            model, label = MODELS[model_index]
            values = []
            for n in rounds:
                values.append(mean_at(task, model, n))
            xs = []
            for round_index in range(len(rounds)):
                xs.append(round_index + (model_index - (len(MODELS) - 1) / 2.0) * width)
            axis.bar(xs, values, width=width * 0.95, color=colors[model_index], label=label)
        axis.set_xticks(range(len(rounds)))
        axis.set_xticklabels(["$n=0$", "$n=20$", "$n=" + str(late) + "$"], fontsize=6)
        axis.tick_params(axis="y", labelsize=6)
        axis.set_title(name, fontsize=8)
        axis.grid(True, axis="y", color="#e6e6e6", linewidth=0.5)
        axis.set_axisbelow(True)
        for side in ["top", "right"]:
            axis.spines[side].set_visible(False)
        if index % 3 == 0:
            axis.set_ylabel("10-step error", fontsize=7)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=7, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 1.02))
    figure.tight_layout(rect=[0, 0, 1, 0.95])
    figure.savefig(os.path.join(FIGURES, "rivals.pdf"))
    plt.close(figure)


# What it does:
#   Per-world bars at n = 20 for one task (WTM against World Models).
# Inputs:
#   data: the report data.   key: task key.   n: the round.   file_name: output name.
# Returns: nothing.
def figure_worlds(data, key, n, file_name):
    task = data["tasks"][key]
    per_world = task["sets"]["matched"]["per_world"]
    index = task["ns"].index(n)
    worlds = task["main_worlds"]
    figure, axis = plt.subplots(figsize=(3.4, 2.4))
    positions = list(range(len(worlds)))
    wtm = []
    wm = []
    for world in worlds:
        wtm.append(per_world["world_theory_model_normal"][world][index])
        wm.append(per_world["world_models_normal"][world][index])
    axis.barh([p + 0.2 for p in positions], wm, height=0.38, color=COLOR_WM, label="World Models")
    axis.barh([p - 0.2 for p in positions], wtm, height=0.38, color=COLOR_WTM, label="WTM (ours)")
    axis.set_yticks(positions)
    axis.set_yticklabels(worlds, fontsize=6)
    axis.invert_yaxis()
    axis.tick_params(axis="x", labelsize=6)
    axis.set_xlabel("10-step error at $n=" + str(n) + "$", fontsize=7)
    axis.grid(True, axis="x", color="#e6e6e6", linewidth=0.5)
    axis.set_axisbelow(True)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    axis.legend(fontsize=6, frameon=False)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, file_name))
    plt.close(figure)


# What it does:
#   The base-model figure: every model's 10-step error on the unchanged normal world, per task.
# Inputs:
#   data: the report data.
# Returns: nothing (writes figures/base.pdf).
def figure_base(data):
    figure, axis = plt.subplots(figsize=(7.0, 2.2))
    colors = [COLOR_WTM, COLOR_WM] + COLOR_RIVALS
    width = 0.8 / len(MODELS)
    for model_index in range(len(MODELS)):
        model, label = MODELS[model_index]
        values = []
        xs = []
        for task_index in range(len(TASKS)):
            key = TASKS[task_index][0]
            values.append(data["base_all"][key][model]["matched"]["mean1to10"])
            xs.append(task_index + (model_index - (len(MODELS) - 1) / 2.0) * width)
        axis.bar(xs, values, width=width * 0.95, color=colors[model_index], label=label)
    names = []
    for key, name in TASKS:
        names.append(name)
    axis.set_xticks(range(len(TASKS)))
    axis.set_xticklabels(names, fontsize=7)
    axis.tick_params(axis="y", labelsize=6)
    axis.set_ylabel("10-step error, normal world", fontsize=7)
    axis.grid(True, axis="y", color="#e6e6e6", linewidth=0.5)
    axis.set_axisbelow(True)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    axis.legend(fontsize=6, frameon=False, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "base.pdf"))
    plt.close(figure)


# What it does:
#   Builds a table of WTM against World Models at n = 0, 20, 500 and 10,000 (car: 0, 20, 100) with worlds won.
# Inputs:
#   data: the report data.   rows: list of [task key, row name, WTM run, World Models run].   first: the header of
#   the first column.
# Returns: the lines of the table.
def pair_table_lines(data, rows, first):
    lines = ["\\begin{tabular}{l" + "cc" * 4 + "}", "\\toprule",
             "& \\multicolumn{2}{c}{$n=0$} & \\multicolumn{2}{c}{$n=20$} & \\multicolumn{2}{c}{$n=500$} & \\multicolumn{2}{c}{$n=10{,}000$} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}",
             first + " & WTM / WM & won & WTM / WM & won & WTM / WM & won & WTM / WM & won \\\\", "\\midrule"]
    for key, name, a, b in rows:
        task = data["tasks"][key]
        rounds = [0, 20, 500, 10000]
        if key == "carracing":
            rounds = [0, 20, 100, None]
        cells = [name]
        for n in rounds:
            if n is None or n not in task["ns"]:
                cells.append("--")
                cells.append("--")
                continue
            va = mean_at(task, a, n)
            vb = mean_at(task, b, n)
            wins, total = wins_at(task, a, b, n)
            if va < vb:
                cells.append("\\textbf{" + fmt(va) + "} / " + fmt(vb))
            else:
                cells.append(fmt(va) + " / \\textbf{" + fmt(vb) + "}")
            cells.append(str(wins) + "/" + str(total))
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return lines


# What it does:
#   The main table: WTM against World Models on every task.
# Inputs:
#   data: the report data.
# Returns: nothing (writes tables/main.tex).
def table_main(data):
    rows = []
    for key, name in TASKS:
        rows.append([key, name, "world_theory_model_normal", "world_models_normal"])
    write_table("main.tex", pair_table_lines(data, rows, "Task"))


# What it does:
#   The table of the multi-step ablation (appendix): on the tasks that have memories trained with the multi-step loss
#   (hopper and walker), WTM against World Models with the single-step loss and with the multi-step loss.
# Inputs:
#   data: the report data.
# Returns: nothing (writes tables/multistep.tex).
def table_multistep(data):
    rows = []
    for key, name in TASKS:
        if "wtm_ms" in data["tasks"][key]["sets"]["matched"]["mean"]:
            rows.append([key, name + ", single-step", "world_theory_model_normal", "world_models_normal"])
            rows.append([key, name + ", multi-step", "wtm_ms", "wm_ms"])
    write_table("multistep.tex", pair_table_lines(data, rows, "Task, training loss"))


# What it does:
#   The rivals table: every model's mean error at n = 0, 20 and 500 (car 100) per task.
# Inputs:
#   data: the report data.
# Returns: nothing (writes tables/rivals.tex).
def table_rivals(data):
    header = "Task & $n$"
    for model, label in MODELS:
        header = header + " & " + label
    lines = ["\\begin{tabular}{ll" + "c" * len(MODELS) + "}", "\\toprule", header + " \\\\", "\\midrule"]
    for key, name in TASKS:
        task = data["tasks"][key]
        late = 100 if key == "carracing" else 500
        for n in [0, 20, late]:
            values = []
            for model, label in MODELS:
                values.append(mean_at(task, model, n))
            best = None
            for value in values:
                if value is not None and (best is None or value < best):
                    best = value
            cells = [name if n == 0 else "", str(n)]
            for value in values:
                if value is None:
                    cells.append("--")
                elif value == best:
                    cells.append("\\textbf{" + fmt(value) + "}")
                else:
                    cells.append(fmt(value))
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    write_table("rivals.tex", lines)


# What it does:
#   The base-model table: every model on the unchanged normal world (matched set), plus the multi-step memories.
# Inputs:
#   data: the report data.
# Returns: nothing (writes tables/base.tex).
def table_base(data):
    header = "Task"
    for model, label in MODELS:
        header = header + " & " + label
    header = header + " & Nothing changes"
    lines = ["\\begin{tabular}{l" + "c" * (len(MODELS) + 1) + "}", "\\toprule", header + " \\\\", "\\midrule"]
    for key, name in TASKS:
        base = data["base_all"][key]
        values = []
        for model, label in MODELS:
            values.append(base[model]["matched"]["mean1to10"])
        best = min(values)
        cells = [name]
        for value in values:
            if value == best:
                cells.append("\\textbf{" + fmt(value) + "}")
            else:
                cells.append(fmt(value))
        cells.append(fmt(base["nothing_changes"]["matched"]["mean1to10"]))
        lines.append(" & ".join(cells) + " \\\\")
        if "wtm_ms" in base:
            a = base["wtm_ms"]["matched"]["mean1to10"]
            b = base["wm_ms"]["matched"]["mean1to10"]
            cells = [name + ", multi-step", "\\textbf{" + fmt(a) + "}" if a < b else fmt(a), "\\textbf{" + fmt(b) + "}" if b < a else fmt(b)]
            for extra in range(len(MODELS) - 2 + 1):
                cells.append("")
            lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    write_table("base.tex", lines)


# What it does:
#   The per-world tables of the appendix: one per task, WTM against World Models at n = 20 and n = 500 (car 100),
#   plus the multi-step memories on hopper and walker.
# Inputs:
#   data: the report data.
# Returns: nothing (writes tables/worlds_<task>.tex).
def tables_worlds(data):
    for key, name in TASKS:
        task = data["tasks"][key]
        per_world = task["sets"]["matched"]["per_world"]
        late = 100 if key == "carracing" else 500
        pairs = [["world_theory_model_normal", "world_models_normal"]]
        if "wtm_ms" in per_world:
            pairs.append(["wtm_ms", "wm_ms"])
        columns = "l" + "cc" * len(pairs) * 2
        head1 = "World"
        head2 = ""
        for pair_index in range(len(pairs)):
            pair_name = "main memories" if pair_index == 0 else "multi-step memories"
            head1 = head1 + " & \\multicolumn{4}{c}{" + pair_name + "}"
            head2 = head2 + " & WTM & WM & WTM & WM"
        lines = ["\\begin{tabular}{" + columns + "}", "\\toprule", head1 + " \\\\"]
        sub = ""
        for pair_index in range(len(pairs)):
            sub = sub + " & \\multicolumn{2}{c}{$n=20$} & \\multicolumn{2}{c}{$n=" + str(late) + "$}"
        lines.append(sub + " \\\\")
        lines.append(head2 + " \\\\")
        lines.append("\\midrule")
        worlds = list(task["worlds"])
        for world in worlds:
            cells = [world]
            for a, b in pairs:
                for n in [20, late]:
                    index = task["ns"].index(n)
                    va = per_world[a][world][index]
                    vb = per_world[b][world][index]
                    if va is None or vb is None:
                        cells.append("--")
                        cells.append("--")
                    elif va < vb:
                        cells.append("\\textbf{" + fmt(va) + "}")
                        cells.append(fmt(vb))
                    else:
                        cells.append(fmt(va))
                        cells.append("\\textbf{" + fmt(vb) + "}")
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        write_table("worlds_" + key + ".tex", lines)


# The rows of the two ablation tables, in the order shown, with their names in the notation of the report.
# The repair with one stage removed.
ABLATION_STAGE_ROWS = [["nosettings", "No refit of the settings"], ["norelink", "No re-link stage"],
                       ["nofinetune", "No fine-tune stage"], ["noknobs", "No gains and offsets"]]
# The repair with a threshold changed.
ABLATION_THRESHOLD_ROWS = [["hold00", "$\\delta$ lowered to 0 (no held-out test)"], ["hold05", "$\\delta$ raised to 0.05"],
                           ["hold10", "$\\delta$ raised to 0.10"], ["strict20", "Minimum raised to 20 transitions"]]


# What it does:
#   Writes one ablation table (cheetah, one repeat): the full repair of the main experiment in the first row and one
#   variant per further row, every row averaged over the same worlds (those that every row of the table has results
#   for), so that the rows can be compared directly.
# Inputs:
#   data: the report data.   rows: list of [variant key, row name].   name: the file name of the table.
#   first_label: the name of the first row (the full repair of the main experiment).
# Returns: the number of worlds the table is averaged over (writes tables/<name>).
def write_ablation_table(data, rows, name, first_label):
    variants = data["variants"]["cheetah_run"]
    ns = variants["ns"]
    rows_by_key = {}
    for row in variants["rows"]:
        rows_by_key[row["key"]] = row
    # The worlds that the main run and every variant of this table have.
    common = []
    for world in sorted(variants["main_per_world"]):
        in_all = True
        for key, label in rows:
            if key in rows_by_key and world not in rows_by_key[key]["per_world"]:
                in_all = False
        if in_all:
            common.append(world)
    series = [[first_label, variants["main_per_world"]]]
    for key, label in rows:
        if key in rows_by_key:
            series.append([label, rows_by_key[key]["per_world"]])
    lines = ["\\begin{tabular}{lccccc}", "\\toprule",
             "Repair & $n=5$ & $n=20$ & $n=100$ & $n=500$ & $n=10{,}000$ \\\\", "\\midrule"]
    for index in range(len(series)):
        label, per_world = series[index]
        cells = [label]
        for n in [5, 20, 100, 500, 10000]:
            total = 0.0
            for world in common:
                total = total + per_world[world][ns.index(n)]
            cells.append(fmt(total / len(common)))
        lines.append(" & ".join(cells) + " \\\\")
        if index == 0:
            lines.append("\\midrule")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    write_table(name, lines)
    print(name + ": averaged over " + str(len(common)) + " worlds: " + ", ".join(common))
    return len(common)


# What it does:
#   The two ablation tables: the repair with one stage removed, and the repair with a threshold changed.
# Inputs:
#   data: the report data.
# Returns: nothing (writes tables/ablation_stages.tex and tables/ablation_thresholds.tex).
def table_ablation(data):
    write_ablation_table(data, ABLATION_STAGE_ROWS, "ablation_stages.tex", "Full repair")
    write_ablation_table(data, ABLATION_THRESHOLD_ROWS, "ablation_thresholds.tex",
                         "Default: $\\delta = 0.02$, minimum of 2 transitions")


# What it does:
#   The probe table and figure, when probe_data.json exists: latent, pose and pixel scores, WTM against World Models,
#   at n = 20 and n = 500 (car 100), with worlds won.
# Inputs:
#   probe: the probe data, or None.
# Returns: nothing (writes tables/probe.tex and figures/probe.pdf).
def table_probe(probe):
    scores = [["latent_mean1to10", "latent", 2, 1.0], ["pose_rmse_mean1to10", "pose (rad)", 3, 1.0],
              ["pixel_vs_recon_mean1to10", "pixel vs recon. ($\\times 10^3$)", 2, 1000.0]]
    lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
             "& & \\multicolumn{3}{c}{$n=20$} & \\multicolumn{3}{c}{$n=500$} \\\\",
             "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
             "Task & Score & WTM & WM & won & WTM & WM & won \\\\", "\\midrule"]
    summary = {}
    for key, name in TASKS:
        if key not in probe["tasks"]:
            continue
        # The pose and pixel scores are reported for the continuous-control tasks only.
        if key == "carracing":
            continue
        entry = probe["tasks"][key]
        pairs = [["", "world_theory_model_normal", "world_models_normal"]]
        late = "100" if key == "carracing" else "500"
        for suffix, a, b in pairs:
            first = True
            for column, label, decimals, scale in scores:
                cells = [name + suffix if first else "", label]
                first = False
                for n in ["20", late]:
                    total_a = 0.0
                    total_b = 0.0
                    wins = 0
                    count = 0
                    for world in entry["scores"]:
                        runs = entry["scores"][world].get("matched", {})
                        if a in runs and b in runs and n in runs[a] and n in runs[b]:
                            va = runs[a][n][column]
                            vb = runs[b][n][column]
                            total_a = total_a + va
                            total_b = total_b + vb
                            count = count + 1
                            if va < vb:
                                wins = wins + 1
                    if count == 0:
                        cells.extend(["--", "--", "--"])
                        continue
                    va = total_a / count * scale
                    vb = total_b / count * scale
                    if va != va or vb != vb:
                        cells.extend(["--", "--", "--"])
                        continue
                    if va < vb:
                        cells.append("\\textbf{" + fmt(va, decimals) + "}")
                        cells.append(fmt(vb, decimals))
                    else:
                        cells.append(fmt(va, decimals))
                        cells.append("\\textbf{" + fmt(vb, decimals) + "}")
                    cells.append(str(wins) + "/" + str(count))
                    summary[(key + suffix, column, n)] = [va, vb, wins, count]
                if cells[2] == "--" and cells[5] == "--":
                    continue
                lines.append(" & ".join(cells) + " \\\\")
            lines.append("\\addlinespace[2pt]")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    write_table("probe.tex", lines)
    # The read-out accuracy and floors per task, as a small table.
    lines = ["\\begin{tabular}{lll}", "\\toprule", "Task & Read-out $R^2$ (pose numbers used) & Pose floor, rad \\\\", "\\midrule"]
    for key, name in TASKS:
        if key not in probe["tasks"]:
            continue
        entry = probe["tasks"][key]
        text = ""
        for world in entry["reports"]:
            report = entry["reports"][world]
            pieces = []
            for position in range(len(report["pose_dims"])):
                index = report["pose_dims"][position]
                label = report["pose_names"][position] if "pose_names" in report else str(index)
                pieces.append(label.replace("_", "\\_") + " " + "%.2f" % report["r2_per_state_number"][index])
            text = ", ".join(pieces)
            break
        floors = []
        for world in entry["floors"]:
            if "matched" in entry["floors"][world]:
                floors.append(entry["floors"][world]["matched"]["pose_rmse_mean1to10"])
        floor = fmt(sum(floors) / len(floors), 3) if floors else "--"
        if text == "":
            text = "no state number readable from a frame; pose score skipped"
            floor = "--"
        lines.append(name + " & " + text + " & " + floor + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    write_table("probe_readout.tex", lines)


# What it does:
#   Writes the results as ONE table (results.csv): for every task and model the mean 10-step prediction error at every
#   n, as the mean over the task's changed worlds ("ALL (mean)") and for every changed world. Mean over the adaptation
#   seeds; lower is better; an empty cell means that n was not run (the car stops at 100).
# Inputs:
#   data: the results data (scripts/09_collect_results.py).   path: string, the CSV file to write.
# Returns: nothing (writes the file).
def write_results_csv(data, path):
    all_ns = [0, 1, 5, 20, 50, 100, 500, 2500, 10000]
    names = MODELS + [["nothing_changes", "Nothing changes"]]
    header = ["task", "changed_world", "model"]
    for n in all_ns:
        header.append("error_n%d" % n)
    lines = [",".join(header)]
    for key, task_name in TASKS:
        if key not in data["tasks"]:
            continue
        task = data["tasks"][key]
        matched = task["sets"]["matched"]
        # First the mean over the task's changed worlds, then one block per changed world.
        blocks = [["ALL (mean)", matched["mean"]]]
        for world in task["worlds"]:
            of_world = {}
            for model, label in names:
                if model in matched["per_world"] and world in matched["per_world"][model]:
                    of_world[model] = matched["per_world"][model][world]
            blocks.append([world, of_world])
        for world, values in blocks:
            for model, label in names:
                if model not in values:
                    continue
                # The two baselines built on official code say so in the table.
                if model.endswith("_official_normal"):
                    label = label + " (official)"
                cells = [key, world, label]
                for n in all_ns:
                    if n in task["ns"] and values[model][task["ns"].index(n)] is not None:
                        cells.append("%.3f" % values[model][task["ns"].index(n)])
                    else:
                        cells.append("")
                lines.append(",".join(cells))
    with open(path, "w") as table_file:
        table_file.write("\n".join(lines) + "\n")
    print("wrote " + path)


# What it does:
#   Draws the results of one run made by scripts/run.sh: the 10-step error against n for every task the run has, one
#   line per model, with the "nothing changes" baseline dashed; and writes the same numbers as a table.
# Inputs:
#   data: the run's data (scripts/09_collect_results.py).   out: string, the folder to write to.
# Returns: nothing (writes <out>/curves.pdf and, next to <out>, results.csv).
def figure_run(data, out):
    os.makedirs(out, exist_ok=True)
    # The tasks this run has, in report order.
    present = []
    for key, name in TASKS:
        if key in data["tasks"]:
            present.append([key, name])
    if len(present) == 0:
        print("no evaluation results found: run the  test  stage first")
        return
    # The colour of each model: the WTM, World Models, then the five rivals in grey.
    colors = {"world_theory_model_normal": COLOR_WTM, "world_models_normal": COLOR_WM}
    for index in range(2, len(MODELS)):
        colors[MODELS[index][0]] = COLOR_RIVALS[index - 2]
    figure, axes = plt.subplots(1, len(present), figsize=(max(4.8, 3.2 * len(present)), 3.0), squeeze=False)
    for index in range(len(present)):
        key, name = present[index]
        task = data["tasks"][key]
        axis = axes[0][index]
        ns = task["ns"]
        positions = list(range(len(ns)))
        means = task["sets"]["matched"]["mean"]
        for model, label in MODELS + [["nothing_changes", "Nothing changes"]]:
            if model not in means:
                continue
            if model == "nothing_changes":
                # The baseline has one number (it never adapts): a level line across the panel.
                axis.axhline(means[model][0], color="#444444", linewidth=1.0, linestyle=":", label=label)
            else:
                axis.plot(positions, means[model], color=colors[model], marker="o", markersize=3, linewidth=1.4, label=label)
        labels = []
        for n in ns:
            if n >= 1000:
                labels.append(str(n // 1000) + "k")
            else:
                labels.append(str(n))
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=6)
        axis.tick_params(axis="y", labelsize=6)
        worlds_word = " changed worlds)"
        if len(task["main_worlds"]) == 1:
            worlds_word = " changed world)"
        axis.set_title(name + " (mean of " + str(len(task["main_worlds"])) + worlds_word, fontsize=8)
        axis.set_ylim(bottom=0)
        axis.grid(True, color="#e6e6e6", linewidth=0.5)
        for side in ["top", "right"]:
            axis.spines[side].set_visible(False)
        axis.set_xlabel("$n$ real transitions of the changed world", fontsize=7)
        if index == 0:
            axis.set_ylabel("10-step error", fontsize=7)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.tight_layout()
    # The legend sits under the panels; "tight" keeps it inside the saved picture.
    figure.legend(handles, labels, loc="upper center", ncol=4, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    figure.savefig(os.path.join(out, "curves.pdf"), bbox_inches="tight")
    figure.savefig(os.path.join(out, "curves.png"), bbox_inches="tight", dpi=200)
    print("wrote " + os.path.join(out, "curves.pdf") + " and curves.png")
    # The same numbers, and every changed world, as one table next to the figures folder: runs/<name>/results.csv.
    write_results_csv(data, os.path.join(os.path.dirname(os.path.abspath(out)), "results.csv"))


# What it does:
#   Runs everything: the report's figures and tables (no arguments), or the figure of one run (--data and --out).
# Inputs: none (command line).   Returns: nothing.
def main():
    parser = argparse.ArgumentParser(description="Draw the results from a results data file.")
    # The data file of your own run and the folder to draw into; without them the report is rebuilt.
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.data is not None:
        if args.out is None:
            args.out = os.path.join(os.path.dirname(os.path.abspath(args.data)), "figures")
        with open(args.data) as data_file:
            figure_run(json.load(data_file), args.out)
        return
    os.makedirs(FIGURES, exist_ok=True)
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(ROOT, "results", "report_data.json")) as data_file:
        data = json.load(data_file)
    figure_curves(data)
    figure_multistep(data)
    figure_worlds_all(data, 20)
    figure_rivals(data)
    figure_base(data)
    figure_worlds(data, "cheetah_run", 20, "worlds_cheetah.pdf")
    figure_worlds(data, "carracing", 20, "worlds_car.pdf")
    table_main(data)
    table_multistep(data)
    table_rivals(data)
    table_base(data)
    tables_worlds(data)
    table_ablation(data)
    # The released results in the layout of a run: results/results.csv and results/figures/curves.pdf, curves.png.
    figure_run(data, os.path.join(ROOT, "results", "figures"))
    probe_path = os.path.join(ROOT, "results", "probe_data.json")
    if os.path.exists(probe_path):
        with open(probe_path) as probe_file:
            table_probe(json.load(probe_file))
        print("probe tables written")
    print("figures and tables written to report/figures and report/tables")


if __name__ == "__main__":
    main()
