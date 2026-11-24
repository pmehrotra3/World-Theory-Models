# What this file is for:
#   Builds the final HTML report (reports/final_report.html) from the template reports/report_template.html.
#   The template holds the text and the architecture drawings; this script fills in everything that comes from
#   the runs: the result tables (read from the evaluation files, the CMA-ES logs, the Phase 2 CSVs and the
#   prediction-example CSVs) and the pictures (PNG files embedded as data URIs, so the report is ONE file).
#   Placeholders in the template:  {{NORMAL_WORLD}}  {{ABLATIONS}}  {{SWEEP}}  {{PHASE2}}  {{SUMMARY}}  {{EXAMPLES}}  {{DATE}}
#   {{IMG:relative/path.png}}  (relative to the project root).
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly:
#     python scripts/10_report.py
#   Re-run it whenever new results exist; it never changes the runs.

# argparse reads the command-line arguments.
import argparse
# base64 turns a PNG file into text that an <img> tag can hold.
import base64
# datetime stamps the report.
import datetime
# os builds file paths; re finds the placeholders; sys lets us add the project folder to the import path.
import os
import re
import sys

# Find the project root folder (the folder above "scripts").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works.
sys.path.insert(0, PROJECT_ROOT)

# pandas reads the CSV files.
import pandas as pd

# Helpers: timestamped printing and reading configs.
from algorithms.world_models.data import log_message, load_config



# What it does:
#   Reads one evaluation file (eval_CarRacingWM-...-v0.txt) written by 06_evaluate.py.
# Inputs:
#   path: string.
# Returns:
#   values: dictionary {"episodes", "mean_return", "std_return", ...} of floats, or None if the file is missing.
def read_eval(path):
    # Missing file: no result yet.
    if not os.path.exists(path):
        return None
    # Each line is "name value".
    values = {}
    with open(path) as eval_file:
        for line in eval_file:
            pieces = line.split()
            if len(pieces) == 2:
                values[pieces[0]] = float(pieces[1])
    # Give the values back.
    return values


# What it does:
#   Reads the CMA-ES checkpoint evaluations ("EVAL generation N: mean solution on 64 episodes = X") of a run.
# Inputs:
#   log_path: string, runs/logs/cmaes_05_<run>.log.
# Returns:
#   checkpoints: dictionary {generation (int): return (float)} (empty if the log is missing).
def read_cmaes_checkpoints(log_path):
    # Missing log: nothing.
    checkpoints = {}
    if not os.path.exists(log_path):
        return checkpoints
    # Find every EVAL line.
    pattern = re.compile(r"EVAL generation (\d+): mean solution on \d+ episodes = ([-\d.]+)")
    with open(log_path) as log_file:
        for line in log_file:
            match = pattern.search(line)
            if match is not None:
                checkpoints[int(match.group(1))] = float(match.group(2))
    # Give them back.
    return checkpoints


# What it does:
#   Reads the training summary of a memory model from its 04_train_memory log: the held-out one-step state
#   error, the held-out reward error and the speed probe.
# Inputs:
#   log_path: string, runs/logs/04_train_memory_<memory run>_seed0.log.
# Returns:
#   summary: dictionary {"state", "reward", "probe"} of floats (None where the line is missing).
def read_memory_summary(log_path):
    # Start with nothing.
    summary = {"state": None, "reward": None, "probe": None}
    if not os.path.exists(log_path):
        return summary
    # The two lines we need.
    heldout_pattern = re.compile(r"held-out at step 4000: loss [-\d.]+ state ([-\d.]+) reward ([-\d.]+)")
    probe_pattern = re.compile(r"SPEED PROBE: R\^2 from \[z, h\] = ([-\d.]+)")
    with open(log_path) as log_file:
        for line in log_file:
            match = heldout_pattern.search(line)
            if match is not None:
                summary["state"] = float(match.group(1))
                summary["reward"] = float(match.group(2))
            match = probe_pattern.search(line)
            if match is not None:
                summary["probe"] = float(match.group(1))
    # Give the summary back.
    return summary


# What it does:
#   Formats a number for a table cell.
# Inputs:
#   value: float or None.   digits: integer, decimals.
# Returns:
#   text: string ("–" for None).
def fmt(value, digits=1):
    if value is None:
        return "–"
    return format(value, "." + str(digits) + "f")


# What it does:
#   Builds an HTML table.
# Inputs:
#   header: list of strings.   rows: list of lists of strings.   caption: string (may be empty).
# Returns:
#   html: string.
def html_table(header, rows, caption=""):
    # The header row.
    parts = ["<table>"]
    if caption != "":
        parts.append("<caption>" + caption + "</caption>")
    parts.append("<thead><tr>")
    for cell in header:
        parts.append("<th>" + cell + "</th>")
    parts.append("</tr></thead><tbody>")
    # The body rows: the first cell is a row label.
    for row in rows:
        parts.append("<tr>")
        for index, cell in enumerate(row):
            if index == 0:
                parts.append("<th scope=\"row\">" + cell + "</th>")
            else:
                parts.append("<td>" + cell + "</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    # Give the table back as one string.
    return "".join(parts)


# What it does:
#   The normal-world table: return of the controller (100 episodes), the second seed if it exists, the CMA-ES
#   checkpoints, the memory's held-out one-step error, reward error and speed probe.
# Inputs:
#   experiment_dir: string.   runs: list of {"run", "label", "memory_log"}.
# Returns:
#   html: string.
def table_normal_world(experiment_dir, runs, environment_config):
    # The header: the generations at which CMA-ES evaluated the mean solution.
    generations = [25, 50, 75, 100, 125, 150]
    header = ["Agent", "Return, 100 episodes", "2nd CMA-ES seed"]
    for generation in generations:
        header.append("gen " + str(generation))
    header = header + ["held-out 1-step state error", "held-out reward error", "speed probe R²"]
    rows = []
    for run in runs:
        # The final evaluation and the second seed's.
        final = read_eval(os.path.join(experiment_dir, run["run"], "0", "eval_" + environment_config["id_prefix"] + "-v0.txt"))
        second = read_eval(os.path.join(experiment_dir, run["run"] + "_controller_seed1", "0", "eval_" + environment_config["id_prefix"] + "-v0.txt"))
        # Skip runs without a controller yet.
        if final is None:
            continue
        row = [run["label"], fmt(final["mean_return"]) + " ± " + fmt(final["std_return"])]
        if second is None:
            row.append("–")
        else:
            row.append(fmt(second["mean_return"]) + " ± " + fmt(second["std_return"]))
        # The checkpoints.
        checkpoints = read_cmaes_checkpoints(os.path.join(PROJECT_ROOT, "runs", "logs", "cmaes_05_" + run["run"] + ".log"))
        for generation in generations:
            row.append(fmt(checkpoints.get(generation), 0))
        # The memory summary.
        summary = read_memory_summary(os.path.join(PROJECT_ROOT, "runs", "logs", run["memory_log"]))
        row = row + [fmt(summary["state"], 3), fmt(summary["reward"], 3), fmt(summary["probe"], 2)]
        rows.append(row)
    # Give the table back.
    return html_table(header, rows)


# What it does:
#   The sweep table: return in each changed world without any adaptation.
# Inputs:
#   experiment_dir: string.   runs: list of run dictionaries.
# Returns:
#   html: string.
def table_sweep(experiment_dir, runs, environment_config):
    header = ["World"]
    for run in runs:
        header.append(run["label"])
    rows = []
    # The normal world first, then the changes.
    worlds = [("normal", "eval_" + environment_config["id_prefix"] + "-v0.txt")]
    for change in environment_config["evaluation_changes"]:
        worlds.append((change, "eval_" + environment_config["id_prefix"] + "-" + change + "-v0.txt"))
    for name, file_name in worlds:
        row = [name]
        for run in runs:
            result = read_eval(os.path.join(experiment_dir, run["run"], "0", file_name))
            if result is None:
                row.append("–")
            else:
                row.append(fmt(result["mean_return"], 0))
        rows.append(row)
    # Give the table back.
    return html_table(header, rows)


# What it does:
#   The Phase 2 tables, from figures/all_results.csv: for each change, the 10-step held-out error and the real
#   return of every run at every n.
# Inputs:
#   figures_dir: string.   runs: list of run dictionaries.
# Returns:
#   html: string (a note if the file is missing).
def table_phase2(figures_dir, runs):
    path = os.path.join(figures_dir, "all_results.csv")
    if not os.path.exists(path):
        return "<p class=\"muted\">Phase 2 results are not available yet.</p>"
    table = pd.read_csv(path)
    # The run column exists only in the multi-run version of 08_figures.py.
    if "run" not in table.columns:
        table["run"] = table["algo"]
    parts = []
    # Go through the changes in the file.
    for change in table["change"].unique():
        change_rows = table[table["change"] == change]
        n_values = sorted(change_rows["n"].unique())
        header = ["Run"]
        for n in n_values:
            header.append("n = " + str(n))
        error_rows = []
        return_rows = []
        for run in runs:
            run_rows = change_rows[change_rows["run"] == run["run"]].groupby("n").mean(numeric_only=True)
            if len(run_rows) == 0:
                continue
            error_row = [run["label"]]
            return_row = [run["label"]]
            for n in n_values:
                if n in run_rows.index:
                    error_row.append(fmt(run_rows.loc[n, "heldout_rollout_error"], 3))
                    return_row.append(fmt(run_rows.loc[n, "return_mean"], 0))
                else:
                    error_row.append("–")
                    return_row.append("–")
            error_rows.append(error_row)
            return_rows.append(return_row)
        parts.append("<h4>" + change + "</h4>")
        parts.append(html_table(header, error_rows, "Held-out 10-step prediction error (squared, in typical one-step changes; lower is better)"))
        parts.append(html_table(header, return_rows, "Real return in the changed world (50 episodes, fixed seeds)"))
    # Give all tables back.
    return "".join(parts)


# What it does:
#   The "how many transitions to learn the change" table, from figures/summary_table.csv.
# Inputs:
#   figures_dir: string.
# Returns:
#   html: string (a note if the file is missing).
def table_summary(figures_dir):
    path = os.path.join(figures_dir, "summary_table.csv")
    if not os.path.exists(path):
        return "<p class=\"muted\">The summary table is written by scripts/08_figures.py; not available yet.</p>"
    table = pd.read_csv(path)
    header = ["Run", "Change", "error at n=0", "best error", "first n within 20% of best", "return at n=0",
              "best return", "first n within 10% of best"]
    rows = []
    for index in range(len(table)):
        entry = table.iloc[index]
        rows.append([str(entry["label"]), str(entry["change"]), fmt(entry["rollout_error_n0"], 3),
                     fmt(entry["rollout_error_best"], 3), str(int(entry["first_n_error_within_20pct_of_best"])),
                     fmt(entry["return_n0"], 0), fmt(entry["return_best"], 0),
                     str(int(entry["first_n_return_within_10pct_of_best"]))])
    # Give the table back.
    return html_table(header, rows)


# What it does:
#   The prediction-example error table, from figures/examples_<world>.csv: the error of each model at rollout
#   steps 1, 5 and 10, averaged over the start frames.
# Inputs:
#   figures_dir: string.   worlds: list of strings.
# Returns:
#   html: string.
def table_examples(figures_dir, worlds):
    # The rollout steps shown as columns (only those present in the files are used).
    shown_steps = [1, 5, 10, 20, 30]
    header = ["World", "Model"]
    for step in shown_steps:
        header.append("step " + str(step))
    header.append("mean over all steps")
    rows = []
    for world in worlds:
        path = os.path.join(figures_dir, "examples_" + world + ".csv")
        if not os.path.exists(path):
            continue
        table = pd.read_csv(path)
        # Average over the start frames, per model and step.
        means = table.groupby(["model", "step"])["error"].mean()
        for model in table["model"].unique():
            row = [world, model]
            for step in shown_steps:
                if (model, step) in means.index:
                    row.append(fmt(means[(model, step)], 3))
                else:
                    row.append("–")
            row.append(fmt(means[model].mean(), 3))
            rows.append(row)
    # Give the table back.
    if len(rows) == 0:
        return "<p class=\"muted\">No prediction examples yet.</p>"
    return html_table(header, rows)


# What it does:
#   Turns a PNG file into a data URI for an <img> tag.
# Inputs:
#   relative_path: string, relative to the project root.
# Returns:
#   uri: string (an empty 1x1 image note if the file is missing).
def image_uri(relative_path):
    path = os.path.join(PROJECT_ROOT, relative_path)
    if not os.path.exists(path):
        log_message("missing image: " + relative_path)
        return ""
    with open(path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("ascii")
    return "data:image/png;base64," + encoded


# What it does:
#   The main function: read the template, fill every placeholder, write the report.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    # Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Build the final HTML report.")
    # The environment: its configs are in configs/<environment>/ and its results in runs/<environment>/.
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"], default="carracing")
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--template", default="reports/report_template.html")
    parser.add_argument("--output", default="reports/final_report.html")
    parser.add_argument("--figures-dir", default="figures")
    # The World Models run and the WTM runs ("folder=label", comma separated; missing runs are skipped).
    parser.add_argument("--wm-run", default="world_models")
    parser.add_argument("--wtm-runs", default="world_theory_model=WTM,world_theory_model_aux=WTM aux")
    # The ablation runs ("folder=label", comma separated), shown in a table of their own.
    parser.add_argument("--ablations", default="ablation_normal_action_input=WTM with memory input [z a],"
                                               "ablation_aux_weight1=WTM aux with weight 1")
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = "configs/" + args.env + "/experiment.yaml"
    # Folders.
    experiment_config = load_config(os.path.join(PROJECT_ROOT, args.experiment_config))
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    figures_dir = os.path.join(experiment_dir, args.figures_dir)
    # The runs: World Models first, then the WTM versions.
    runs = [{"run": args.wm_run, "label": "World Models", "memory_log": "04_train_memory_" + args.wm_run + "_seed0.log"}]
    for entry in args.wtm_runs.split(","):
        pieces = entry.strip().split("=", 1)
        label = pieces[0]
        if len(pieces) == 2:
            label = pieces[1]
        memory_name = pieces[0]
        runs.append({"run": pieces[0], "label": label, "memory_log": "04_train_memory_" + memory_name + "_seed0.log"})
    # Read the template.
    with open(os.path.join(PROJECT_ROOT, args.template)) as template_file:
        html = template_file.read()
    # The tables.
    html = html.replace("{{NORMAL_WORLD}}", table_normal_world(experiment_dir, runs, experiment_config["environment"]))
    # The ablations get their own table, so they are never mixed with the three algorithms.
    ablations = []
    for entry in args.ablations.split(","):
        pieces = entry.strip().split("=", 1)
        ablations.append({"run": pieces[0], "label": pieces[1], "memory_log": "04_train_memory_" + pieces[0] + "_seed0.log"})
    html = html.replace("{{ABLATIONS}}", table_normal_world(experiment_dir, ablations, experiment_config["environment"]))
    html = html.replace("{{SWEEP}}", table_sweep(experiment_dir, runs, experiment_config["environment"]))
    html = html.replace("{{PHASE2}}", table_phase2(figures_dir, runs))
    html = html.replace("{{SUMMARY}}", table_summary(figures_dir))
    html = html.replace("{{EXAMPLES}}", table_examples(figures_dir, ["normal", "SwapPedals", "WeakGas"]))
    html = html.replace("{{DATE}}", datetime.date.today().isoformat())
    # The images: every {{IMG:path}} becomes a data URI.
    image_pattern = re.compile(r"\{\{IMG:([^}]+)\}\}")
    position = 0
    while True:
        match = image_pattern.search(html, position)
        if match is None:
            break
        uri = image_uri(match.group(1))
        html = html[:match.start()] + uri + html[match.end():]
        position = match.start() + len(uri)
    # Write the report.
    output_path = os.path.join(PROJECT_ROOT, args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as output_file:
        output_file.write(html)
    log_message("wrote " + output_path + " (" + str(os.path.getsize(output_path) // 1024) + " KB)")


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
