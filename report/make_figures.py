# What this file does:
#   Makes every figure and every table of the report from the report data files, so that no number in the report is
#   typed in by hand: report_material/report_data.json (the main study) and, when it exists,
#   report_material/probe_data.json (the probe scores). Figures go to report/figures/*.pdf, LaTeX table fragments to
#   report/tables/*.tex (the report \input{}s them).
# Which scripts use it:
#   Run it directly from the project root:  python3 report/make_figures.py

# json reads the data files; os builds paths.
import json
import os

# matplotlib draws the figures (no display needed).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# The project root (the folder above report/) and the output folders.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES = os.path.join(ROOT, "report", "figures")
TABLES = os.path.join(ROOT, "report", "tables")

# The tasks in report order and their display names.
TASKS = [["cheetah_run", "Cheetah"], ["finger_spin", "Finger"], ["reacher_easy", "Reacher"], ["carracing", "CarRacing"],
         ["hopper_stand", "Hopper"], ["walker_walk", "Walker"]]
# The models in table order: run name, display name.
MODELS = [["world_theory_model_normal", "WTM (ours)"], ["world_models_normal", "World Models"],
          ["dreamer_style_normal", "DreamerV3-style"], ["tdmpc2_style_normal", "TD-MPC2-style"],
          ["rim_style_normal", "RIM-style"], ["dreamerv3_official_normal", "DreamerV3 RSSM"],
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
#   Figure 1 of the results: the error against n for every task, WTM against World Models (hopper and walker also
#   with the multi-step memories, dashed).
# Inputs:
#   data: the report data.
# Returns: nothing (writes figures/curves.pdf).
def figure_curves(data):
    figure, axes = plt.subplots(2, 3, figsize=(7.0, 4.0))
    for index in range(len(TASKS)):
        key, name = TASKS[index]
        task = data["tasks"][key]
        axis = axes[index // 3][index % 3]
        ns = task["ns"]
        positions = list(range(len(ns)))
        wtm = task["sets"]["matched"]["mean"]["world_theory_model_normal"]
        wm = task["sets"]["matched"]["mean"]["world_models_normal"]
        axis.plot(positions, wm, color=COLOR_WM, marker="o", markersize=3, linewidth=1.4, label="World Models")
        axis.plot(positions, wtm, color=COLOR_WTM, marker="o", markersize=3, linewidth=1.4, label="WTM (ours)")
        means = task["sets"]["matched"]["mean"]
        if "wtm_ms" in means:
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
        if index % 3 == 0:
            axis.set_ylabel("10-step error", fontsize=7)
        if index >= 3:
            axis.set_xlabel("$n$ real transitions", fontsize=7)
    handles, labels = axes[1][2].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.02))
    figure.tight_layout(rect=[0, 0, 1, 0.95])
    figure.savefig(os.path.join(FIGURES, "curves.pdf"))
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
#   The main table: WTM against World Models at n = 0, 20, 500 and 10,000 (car: 0, 20, 100) with worlds won.
# Inputs:
#   data: the report data.
# Returns: nothing (writes tables/main.tex).
def table_main(data):
    lines = ["\\begin{tabular}{l" + "cc" * 4 + "}", "\\toprule",
             "& \\multicolumn{2}{c}{$n=0$} & \\multicolumn{2}{c}{$n=20$} & \\multicolumn{2}{c}{$n=500$} & \\multicolumn{2}{c}{$n=10{,}000$} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}",
             "Task & WTM / WM & won & WTM / WM & won & WTM / WM & won & WTM / WM & won \\\\", "\\midrule"]
    rows = []
    for key, name in TASKS:
        rows.append([key, name, "world_theory_model_normal", "world_models_normal"])
        if "wtm_ms" in data["tasks"][key]["sets"]["matched"]["mean"]:
            rows.append([key, name + ", multi-step", "wtm_ms", "wm_ms"])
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
    write_table("main.tex", lines)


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


# What it does:
#   The ablation table (cheetah, one repeat): each variant against the main WTM on the same worlds at n = 20 and 500.
# Inputs:
#   data: the report data.
# Returns: nothing (writes tables/ablation.tex).
def table_ablation(data):
    variants = data["variants"]["cheetah_run"]
    ns = variants["ns"]
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Variant & worlds & $n=5$ & $n=20$ & $n=100$ & $n=500$ & $n=10{,}000$ \\\\", "\\midrule"]
    for row in variants["rows"]:
        cells = [row["label"].replace("%", "\\%"), str(row["worlds"])]
        for n in [5, 20, 100, 500, 10000]:
            cells.append(fmt(row["variant"][ns.index(n)]) + " / " + fmt(row["main"][ns.index(n)]))
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    write_table("ablation.tex", lines)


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
             "& & \\multicolumn{3}{c}{$n=20$} & \\multicolumn{3}{c}{$n=500$ (car 100)} \\\\",
             "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
             "Task & Score & WTM & WM & won & WTM & WM & won \\\\", "\\midrule"]
    summary = {}
    for key, name in TASKS:
        if key not in probe["tasks"]:
            continue
        entry = probe["tasks"][key]
        pairs = [["", "world_theory_model_normal", "world_models_normal"]]
        if key in ["hopper_stand", "walker_walk"]:
            pairs.append([", multi-step", "wtm_ms", "wm_ms"])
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
#   Runs everything.
# Inputs: none.   Returns: nothing.
def main():
    os.makedirs(FIGURES, exist_ok=True)
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(ROOT, "report_material", "report_data.json")) as data_file:
        data = json.load(data_file)
    figure_curves(data)
    figure_rivals(data)
    figure_base(data)
    figure_worlds(data, "cheetah_run", 20, "worlds_cheetah.pdf")
    figure_worlds(data, "carracing", 20, "worlds_car.pdf")
    table_main(data)
    table_rivals(data)
    table_base(data)
    tables_worlds(data)
    table_ablation(data)
    probe_path = os.path.join(ROOT, "report_material", "probe_data.json")
    if os.path.exists(probe_path):
        with open(probe_path) as probe_file:
            table_probe(json.load(probe_file))
        print("probe tables written")
    print("figures and tables written to report/figures and report/tables")


if __name__ == "__main__":
    main()
