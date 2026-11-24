# What this file is for:
#   Stage 8 of the pipeline: draw the figures of Phase 2. For each change it draws two figures, each with
#   World Models and one or more WTM versions, with the mean +- standard deviation over the seeds:
#     1. held-out prediction error vs. number of real transitions since the change,
#     2. real return vs. number of real transitions since the change.
#   It also writes summary_table.csv: per run and change, the first n at which the error and the return are
#   within a tolerance of their best ("how many real transitions does the model need to learn the change").
# Which official file it ports:
#   None.
# Which scripts use it:
#   Run it directly:  python scripts/08_figures.py
#   It reads runs/<experiment>/<algo>/<seed>/phase2/<change>/adapt_results.csv (written by 07_adapt.py)
#   and writes PNG files and one summary CSV to runs/<experiment>/figures/.

# argparse reads the command-line arguments.
import argparse
# os builds file paths; sys lets us add the project folder to the import path.
import os
import sys

# Find the project root folder (the folder above "scripts").
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Add the project root to the import path, so "import algorithms" works.
sys.path.insert(0, PROJECT_ROOT)

# matplotlib draws the figures; "Agg" draws to files without needing a screen.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# pandas reads the CSV files and groups their rows.
import pandas as pd

# Helpers: timestamped printing and reading configs.
from algorithms.world_models.data import log_message, load_config

# How the runs are drawn. The colour belongs to the run and never changes between figures. World Models always
# gets the orange square; the WTM versions get the other colours in the order they are given on the command line.
# The colours come from a palette checked for colour-blind readers; the different marker shapes mean the lines
# can also be told apart without colour.
WM_STYLE = {"color": "#eb6834", "marker": "s"}
WTM_STYLES = [
    {"color": "#2a78d6", "marker": "o"},
    {"color": "#1f9d8a", "marker": "^"},
    {"color": "#8c5ad1", "marker": "D"},
    {"color": "#c93c7c", "marker": "v"},
    {"color": "#6b6b6b", "marker": "P"},
]
# The colours of the text and of the quiet parts of a figure (grid and axes).
TEXT_COLOR = "#0b0b0b"
SECONDARY_TEXT_COLOR = "#52514e"
GRID_COLOR = "#e1e0d9"
AXIS_COLOR = "#c3c2b7"
SURFACE_COLOR = "#fcfcfb"


# What it does:
#   Reads one adapt_results.csv file and marks its rows with the run name and the change name.
# Inputs:
#   path: string, the CSV file.   run_name: string, the run folder name.   change: string, the change name
#   under which the rows are stored (for a re-link-first folder this is "<change>_relink_first").
# Returns:
#   table: a pandas DataFrame, or None if the file does not exist yet.
def read_result_file(path, run_name, change):
    # Skip runs that have not been done yet.
    if not os.path.exists(path):
        log_message("missing (skipped): " + path)
        return None
    # Read the file.
    table = pd.read_csv(path)
    # Mark the rows: the run they belong to and the change (the CSV itself says only "SwapPedals").
    table["run"] = run_name
    table["change"] = change
    # Give the table back.
    return table


# What it does:
#   Reads every adapt_results.csv of the experiment into one table, for all runs. For a WTM run that also has a
#   "<change>_relink_first" folder, those rows are read as the change "<change>_relink_first"; the World Models
#   rows of the plain change are copied under that name so the figure still shows both algorithms.
# Inputs:
#   experiment_dir: string, the folder runs/<experiment>.   experiment_config: dictionary.
#   runs: list of dictionaries {"algo": "world_models" or "world_theory_model", "run": run folder name, "label": legend text}.
# Returns:
#   table: a pandas DataFrame with the columns of the CSV files plus "run" (empty if no file exists yet).
def load_results(experiment_dir, experiment_config, runs):
    # A list for the tables of the single files, and the names of the re-link-first changes that were found.
    tables = []
    relink_changes = []
    # Go through every run, every seed and every change.
    for run in runs:
        for seed in experiment_config["seeds"]:
            for change in experiment_config["phase2"]["changes"]:
                # The folder of this run's Phase 2 results for this change.
                phase2_dir = os.path.join(experiment_dir, run["run"], str(seed), "phase2")
                # The plain results.
                table = read_result_file(os.path.join(phase2_dir, change, "adapt_results.csv"), run["run"], change)
                if table is not None:
                    tables.append(table)
                # WTM only: the re-link-first results, if that folder exists.
                if run["algo"] != "world_models":
                    relink_path = os.path.join(phase2_dir, change + "_relink_first", "adapt_results.csv")
                    if os.path.exists(relink_path):
                        tables.append(read_result_file(relink_path, run["run"], change + "_relink_first"))
                        if change not in relink_changes:
                            relink_changes.append(change)
    # With no files at all, give back an empty table.
    if len(tables) == 0:
        return pd.DataFrame()
    # Glue the tables together.
    table = pd.concat(tables, ignore_index=True)
    # Copy the World Models rows of each plain change under the re-link-first name.
    wm_run = ""
    for run in runs:
        if run["algo"] == "world_models":
            wm_run = run["run"]
    copies = []
    for change in relink_changes:
        wm_rows = table[(table["run"] == wm_run) & (table["change"] == change)].copy()
        wm_rows["change"] = change + "_relink_first"
        copies.append(wm_rows)
    if len(copies) > 0:
        table = pd.concat([table] + copies, ignore_index=True)
    # Give the full table back.
    return table


# What it does:
#   Averages one column over the seeds, for each run, change and n.
# Inputs:
#   table: the DataFrame from load_results.   column: string, the column to average.
# Returns:
#   summary: DataFrame with the columns run, change, n, mean, std, num_seeds.
def summarize(table, column):
    # Group the rows that belong to the same run, change and n.
    grouped = table.groupby(["run", "change", "n"])[column]
    # The mean, the standard deviation and the number of seeds of each group.
    summary = grouped.agg(["mean", "std", "count"]).reset_index()
    # With one seed the standard deviation is undefined; show it as 0.
    summary["std"] = summary["std"].fillna(0.0)
    # Give the count column a clearer name.
    summary = summary.rename(columns={"count": "num_seeds"})
    # Give the summary back.
    return summary


# What it does:
#   Makes the quiet parts of a figure quiet: light grid, thin axes, no box around the plot.
# Inputs:
#   axes: the matplotlib axes of the figure.
# Returns: nothing.
def style_axes(axes):
    # The plot area gets the chart surface colour.
    axes.set_facecolor(SURFACE_COLOR)
    # Remove the top and right border lines.
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    # Make the remaining two border lines thin and light.
    axes.spines["left"].set_color(AXIS_COLOR)
    axes.spines["bottom"].set_color(AXIS_COLOR)
    # Light horizontal grid lines only, drawn behind the data.
    axes.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    # Tick labels in the secondary text colour.
    axes.tick_params(colors=SECONDARY_TEXT_COLOR, labelsize=10)


# What it does:
#   Draws one figure: one line per run over the numbers of real transitions.
# Inputs:
#   summary: DataFrame from summarize, already limited to ONE change.
#   runs: list of dictionaries {"algo", "run", "label", "color", "marker"} in drawing order.
#   settings: dictionary with "title", "subtitle", "y_label", "log_y" (bool) and "path" (the PNG file).
# Returns: nothing.
def draw_figure(summary, runs, settings):
    # Create the figure and its single plot (one y-axis only).
    figure, axes = plt.subplots(figsize=(6.4, 4.2))
    figure.patch.set_facecolor(SURFACE_COLOR)
    # The n values of this change, in order. They are drawn evenly spaced (0, 1, 5, 20, 50, 100 would
    # otherwise crowd the small values together).
    n_values = sorted(summary["n"].unique())
    positions = list(range(len(n_values)))
    # Draw the runs in the fixed order they were given (WTM versions first, World Models last).
    for style in runs:
        # The rows of this run, sorted by n.
        rows = summary[summary["run"] == style["run"]].sort_values("n")
        # Skip a run that has no results yet.
        if len(rows) == 0:
            continue
        # The x position of each row: the place of its n in the list of n values.
        row_positions = []
        for n in rows["n"]:
            row_positions.append(n_values.index(n))
        # The band of mean - std to mean + std, lightly shaded.
        axes.fill_between(row_positions, rows["mean"] - rows["std"], rows["mean"] + rows["std"],
                          color=style["color"], alpha=0.15, linewidth=0)
        # The line of the means: 2 points wide, with markers ringed in the surface colour.
        axes.plot(row_positions, rows["mean"], color=style["color"], marker=style["marker"], linewidth=2,
                  markersize=7, markeredgecolor=SURFACE_COLOR, markeredgewidth=1.5, label=style["label"])
        # Write the last value next to the end of the line (in text colour, not in the line's colour).
        last_value = rows["mean"].iloc[-1]
        axes.annotate(format(last_value, ".3g"), (row_positions[-1], last_value), xytext=(8, 0),
                      textcoords="offset points", va="center", fontsize=10, color=TEXT_COLOR)
    # Use a logarithmic y-axis if asked (prediction errors can differ by orders of magnitude).
    if settings["log_y"]:
        axes.set_yscale("log")
    # Label the x-axis positions with the real n values.
    axes.set_xticks(positions)
    axes.set_xticklabels([str(n) for n in n_values])
    # Leave room on the right for the value labels.
    axes.set_xlim(-0.3, len(n_values) - 1 + 0.8)
    # Axis labels and title.
    axes.set_xlabel("real transitions since the change", color=SECONDARY_TEXT_COLOR, fontsize=10)
    axes.set_ylabel(settings["y_label"], color=SECONDARY_TEXT_COLOR, fontsize=10)
    # The title on the first line, and the note about seeds on a smaller second line below it.
    axes.set_title(settings["title"] + "\n", color=TEXT_COLOR, fontsize=12, loc="left")
    axes.text(0.0, 1.03, settings["subtitle"], transform=axes.transAxes, color=SECONDARY_TEXT_COLOR, fontsize=9)
    # Quiet grid and axes, and a legend without a box.
    style_axes(axes)
    axes.legend(frameon=False, fontsize=10, labelcolor=TEXT_COLOR)
    # Save the figure and close it.
    figure.tight_layout()
    figure.savefig(settings["path"], dpi=200, facecolor=SURFACE_COLOR)
    plt.close(figure)
    log_message("wrote " + settings["path"])


# What it does:
#   Finds the first n at which a column is "good enough": within a tolerance of the best value over all n.
# Inputs:
#   rows: DataFrame of ONE run and change, sorted by n.   column: string.   tolerance: float (relative).
#   lower_is_better: bool, True for errors and False for returns.
# Returns:
#   first_n: int, the first n that is within the tolerance of the best value (0 if n = 0 already is).
def first_good_n(rows, column, tolerance, lower_is_better):
    # The best value over all n.
    values = rows[column].tolist()
    n_values = rows["n"].tolist()
    if lower_is_better:
        best = min(values)
    else:
        best = max(values)
    # Walk the rounds in order and stop at the first one that is close enough to the best.
    for index in range(len(values)):
        if lower_is_better and values[index] <= best * (1.0 + tolerance):
            return n_values[index]
        if (not lower_is_better) and values[index] >= best - abs(best) * tolerance:
            return n_values[index]
    # Only reached if no value matched (cannot happen, the best itself matches).
    return n_values[-1]


# What it does:
#   Writes one compact table, one row per run and change: the 10-step error and the return at n = 0 and at the
#   last n, their best values, and the first n at which each is within 20% (error) or 10% (return) of its best.
#   That "first n" is the answer to "how many real transitions does the model need to learn the change".
# Inputs:
#   table: the DataFrame from load_results.   runs: list of run dictionaries.   path: the CSV file to write.
# Returns: nothing.
def write_summary_table(table, runs, path):
    # The rows of the compact table.
    summary_rows = []
    # Go through every run and every change.
    for run in runs:
        for change in table["change"].unique():
            # This run's rows for this change, averaged over seeds, sorted by n.
            rows = table[(table["run"] == run["run"]) & (table["change"] == change)]
            if len(rows) == 0:
                continue
            rows = rows.groupby("n")[["heldout_rollout_error", "return_mean"]].mean().reset_index().sort_values("n")
            # The numbers of the row.
            summary_rows.append({
                "run": run["run"], "label": run["label"], "change": change,
                "rollout_error_n0": rows["heldout_rollout_error"].iloc[0],
                "rollout_error_last": rows["heldout_rollout_error"].iloc[-1],
                "rollout_error_best": rows["heldout_rollout_error"].min(),
                "first_n_error_within_20pct_of_best": first_good_n(rows, "heldout_rollout_error", 0.2, True),
                "return_n0": rows["return_mean"].iloc[0],
                "return_last": rows["return_mean"].iloc[-1],
                "return_best": rows["return_mean"].max(),
                "first_n_return_within_10pct_of_best": first_good_n(rows, "return_mean", 0.1, False),
            })
    # Write the table.
    pd.DataFrame(summary_rows).to_csv(path, index=False)
    log_message("wrote " + path)


# What it does:
#   The main function: read all results, write the summary table and the two figures per change.
# Inputs: none (it reads the command line).   Returns: nothing.
def main():
    # Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Draw the Phase 2 figures.")
    # The environment: its configs are in configs/<environment>/ and its results in runs/<environment>/.
    parser.add_argument("--env", choices=["carracing", "cheetah_run", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"], default="carracing")
    # Another experiment config (None = configs/<environment>/experiment.yaml).
    parser.add_argument("--experiment-config", default=None)
    # The World Models run folder (under runs/<experiment>/) that holds its Phase 2 results.
    parser.add_argument("--wm-run", default="world_models")
    # The WTM run folders, comma separated, each as "folder=legend text" (the legend text is optional).
    # Several WTM versions are drawn against the one World Models run, in this order.
    parser.add_argument("--wtm-runs", default="world_theory_model=WTM,world_theory_model_aux=WTM aux")
    # The output folder name under runs/<experiment>/ (default "figures").
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()
    if args.experiment_config is None:
        args.experiment_config = "configs/" + args.env + "/experiment.yaml"
    # Read the experiment config and work out the folders.
    experiment_config = load_config(os.path.join(PROJECT_ROOT, args.experiment_config))
    experiment_dir = os.path.join(PROJECT_ROOT, "runs", experiment_config["experiment_name"])
    figures_dir = os.path.join(experiment_dir, args.figures_dir)
    os.makedirs(figures_dir, exist_ok=True)
    # Build the list of runs: the WTM versions first (in the given order), World Models last. Each entry
    # carries its folder name, legend text, colour and marker.
    runs = []
    for index, entry in enumerate(args.wtm_runs.split(",")):
        # Split "folder=legend text"; without "=", the legend text is the folder name.
        pieces = entry.strip().split("=", 1)
        label = pieces[0]
        if len(pieces) == 2:
            label = pieces[1]
        # Pick the next WTM colour and marker (fixed order, never cycled: at most 5 WTM versions).
        if index >= len(WTM_STYLES):
            raise RuntimeError("at most " + str(len(WTM_STYLES)) + " WTM runs can be drawn")
        runs.append({"algo": "world_theory_model", "run": pieces[0], "label": label,
                     "color": WTM_STYLES[index]["color"], "marker": WTM_STYLES[index]["marker"]})
    runs.append({"algo": "world_models", "run": args.wm_run, "label": "World Models",
                 "color": WM_STYLE["color"], "marker": WM_STYLE["marker"]})
    # Read every result file.
    table = load_results(experiment_dir, experiment_config, runs)
    if len(table) == 0:
        raise RuntimeError("no adapt_results.csv files were found")
    # Average the measured columns over the seeds.
    error_summary = summarize(table, "heldout_state_error")
    rollout_summary = summarize(table, "heldout_rollout_error")
    reward_error_summary = summarize(table, "heldout_reward_error")
    return_summary = summarize(table, "return_mean")
    # Write all results as one table too, so the numbers behind the figures can be read directly.
    table.to_csv(os.path.join(figures_dir, "all_results.csv"), index=False)
    # Also write a compact table: one row per run and change, with the columns the report needs.
    write_summary_table(table, runs, os.path.join(figures_dir, "summary_table.csv"))
    # How many seeds went into the figures (for the titles).
    num_seeds = int(table["seed"].nunique())
    seeds_text = "mean +- std over " + str(num_seeds) + " seed(s)"
    # The changes to draw: the config's changes plus any re-link-first variants that were found.
    changes = []
    for change in table["change"].unique():
        changes.append(change)
    # Draw the figures of each change.
    for change in changes:
        # Figure 1: held-out prediction error vs. n.
        draw_figure(error_summary[error_summary["change"] == change], runs,
                    {"title": change + ": held-out next-latent error (1 step)", "subtitle": seeds_text,
                     "y_label": "squared error, in typical one-step changes", "log_y": True,
                     "path": os.path.join(figures_dir, change + "_state_error.png")})
        # Figure 1b: the same error over a 10-step open-loop rollout.
        draw_figure(rollout_summary[rollout_summary["change"] == change], runs,
                    {"title": change + ": held-out 10-step rollout error", "subtitle": seeds_text,
                     "y_label": "squared error, in typical one-step changes", "log_y": True,
                     "path": os.path.join(figures_dir, change + "_rollout_error.png")})
        # Figure 2: real return vs. n.
        draw_figure(return_summary[return_summary["change"] == change], runs,
                    {"title": change + ": real return in the changed world", "subtitle": seeds_text,
                     "y_label": "return (real episodes, fixed seeds)", "log_y": False,
                     "path": os.path.join(figures_dir, change + "_return.png")})
        # Extra figure: held-out reward error vs. n.
        draw_figure(reward_error_summary[reward_error_summary["change"] == change], runs,
                    {"title": change + ": held-out reward error", "subtitle": seeds_text,
                     "y_label": "squared reward error", "log_y": True,
                     "path": os.path.join(figures_dir, change + "_reward_error.png")})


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
