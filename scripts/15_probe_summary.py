# What this file does:
#   Summarises the probe scores written by scripts/14_motion_score.py (runs/<task>/<folder>/<world>.csv) into one data
#   file and one Markdown file: per task and held-out set, the mean over worlds and repeats of the latent, pose and
#   pixel errors of the World Theory Model and World Models at every round, the number of worlds each score is won in,
#   and the read-out accuracy and floors. Rows named <run>_r1 / _r2 are repeats of <run> and are averaged in.
# Which scripts use it:
#   Run it directly after cluster/collect_probe.sh:
#   python scripts/15_probe_summary.py "<project root>" report_material/probe_data.json report_material/probe_tables.md

# csv reads the score files; json writes the data file; os and sys handle paths and arguments; glob lists files.
import csv
import glob
import json
import os
import sys

# The tasks in report order, their display names and the folder of the scores.
TASKS = [["cheetah_run", "Cheetah"], ["finger_spin", "Finger"], ["reacher_easy", "Reacher"], ["carracing", "CarRacing"],
         ["hopper_stand", "Hopper"], ["walker_walk", "Walker"]]
# The model pairs compared: display name, WTM run, World Models run.
PAIRS = [["main memories", "world_theory_model_normal", "world_models_normal"],
         ["multi-step memories", "wtm_ms", "wm_ms"]]
# The scores shown: column name in the CSV, display name, how many decimals.
SCORES = [["latent_mean1to10", "latent error (10 steps)", 2], ["pose_rmse_mean1to10", "pose error, radians (10 steps)", 3],
          ["pixel_vs_recon_mean1to10", "pixel error vs VAE reconstruction x1000 (10 steps)", 2],
          ["pixel_mean1to10", "pixel error vs real frame x1000 (10 steps)", 2],
          ["latent_step1", "latent error (1 step)", 2], ["pose_rmse_step1", "pose error, radians (1 step)", 3]]
# Pixel errors are shown times 1000.
SCALE = {"pixel_vs_recon_mean1to10": 1000.0, "pixel_mean1to10": 1000.0, "pixel_step1": 1000.0, "pixel_vs_recon_step1": 1000.0}


# What it does:
#   Reads every score CSV of one task into a nested dictionary and averages the repeats.
# Inputs:
#   folder: string, the folder with <world>.csv files.
# Returns:
#   scores: dictionary world -> test set -> run -> n -> column -> mean value over the repeats.
#   floors: dictionary world -> test set -> column -> floor value.
def read_task(folder):
    scores = {}
    floors = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        world = os.path.basename(path)[:-4]
        scores[world] = {}
        floors[world] = {}
        sums = {}
        with open(path) as csv_file:
            for row in csv.DictReader(csv_file):
                test_set = row["test_set"]
                if row["algo"] == "readout_floor":
                    floors[world][test_set] = {}
                    for column in row:
                        if column not in ["algo", "edit_order", "n", "test_set"]:
                            floors[world][test_set][column] = float(row[column])
                    continue
                run = row["algo"]
                if run.endswith("_r1") or run.endswith("_r2"):
                    run = run[:-3]
                n = int(row["n"])
                key = (test_set, run, n)
                if key not in sums:
                    sums[key] = {"count": 0}
                sums[key]["count"] = sums[key]["count"] + 1
                for column in row:
                    if column not in ["algo", "edit_order", "n", "test_set"]:
                        sums[key][column] = sums[key].get(column, 0.0) + float(row[column])
        for key in sums:
            test_set, run, n = key
            if test_set not in scores[world]:
                scores[world][test_set] = {}
            if run not in scores[world][test_set]:
                scores[world][test_set][run] = {}
            means = {}
            for column in sums[key]:
                if column != "count":
                    means[column] = sums[key][column] / sums[key]["count"]
            means["repeats"] = sums[key]["count"]
            scores[world][test_set][run][n] = means
    return scores, floors


# What it does:
#   Reads the read-out reports of one task.
# Inputs:
#   folder: string.
# Returns:
#   dictionary world -> the report dictionary.
def read_reports(folder):
    reports = {}
    for path in sorted(glob.glob(os.path.join(folder, "*_readout.json"))):
        world = os.path.basename(path)[:-len("_readout.json")]
        with open(path) as report_file:
            reports[world] = json.load(report_file)
    return reports


# What it does:
#   The mean of one score over the worlds for one run and round, and the number of worlds where the first run beats
#   the second.
# Inputs:
#   scores: from read_task.   test_set, run_a, run_b: strings.   n: integer.   column: string.
# Returns:
#   mean_a, mean_b: floats (None when a world is missing).   wins_a: integer.   worlds: integer (how many compared).
def compare(scores, test_set, run_a, run_b, n, column):
    total_a = 0.0
    total_b = 0.0
    wins = 0
    count = 0
    for world in scores:
        if test_set not in scores[world]:
            continue
        runs = scores[world][test_set]
        if run_a not in runs or run_b not in runs or n not in runs[run_a] or n not in runs[run_b]:
            continue
        a = runs[run_a][n][column]
        b = runs[run_b][n][column]
        total_a = total_a + a
        total_b = total_b + b
        count = count + 1
        if a < b:
            wins = wins + 1
    if count == 0:
        return None, None, 0, 0
    return total_a / count, total_b / count, wins, count


# What it does:
#   Formats a number with the score's scale and decimals.
# Inputs:
#   value: float or None.   column: string.   decimals: integer.
# Returns:
#   string.
def fmt(value, column, decimals):
    if value is None:
        return "-"
    return ("%." + str(decimals) + "f") % (value * SCALE.get(column, 1.0))


# What it does:
#   The main function: reads every task, writes the data file and the Markdown tables.
# Inputs: none (command line: project root, output json, output markdown).   Returns: nothing.
def main():
    root = sys.argv[1]
    out_json = sys.argv[2]
    out_md = sys.argv[3]
    folder_name = "motion_normal"
    if len(sys.argv) > 4:
        folder_name = sys.argv[4]
    data = {"tasks": {}}
    lines = []
    lines.append("# Probe scores: motion against looks (post hoc, added after the pictures raised the question)")
    lines.append("")
    lines.append("The same adapted memories and the same held-out episodes as the fair test, scored three ways: the latent error "
                 "(the fair test's number), the pose error (a frozen read-out network, fit once on normal-world frames, turns "
                 "each predicted code into MuJoCo's joint positions; root-mean-square error in radians against the recorded "
                 "pose), and the pixel error of the decoded prediction against the shared VAE's reconstruction of the real frame "
                 "(which removes the VAE's own limits, identical for both models). Means over 3 adaptation repeats and the "
                 "task's worlds; wins = worlds where the WTM's error is lower. The read-out's own error on the real frame's code "
                 "(the floor) is listed per task.")
    lines.append("")
    for task, task_name in TASKS:
        folder = os.path.join(root, "runs", task, folder_name)
        if not os.path.isdir(folder):
            continue
        scores, floors = read_task(folder)
        reports = read_reports(folder)
        data["tasks"][task] = {"name": task_name, "scores": {}, "floors": floors, "reports": reports}
        # The data file keeps every mean (world -> set -> run -> n -> column), with n as a string key.
        for world in scores:
            data["tasks"][task]["scores"][world] = {}
            for test_set in scores[world]:
                data["tasks"][task]["scores"][world][test_set] = {}
                for run in scores[world][test_set]:
                    data["tasks"][task]["scores"][world][test_set][run] = {}
                    for n in scores[world][test_set][run]:
                        data["tasks"][task]["scores"][world][test_set][run][str(n)] = scores[world][test_set][run][n]
        rounds = set()
        for world in scores:
            for test_set in scores[world]:
                for run in scores[world][test_set]:
                    for n in scores[world][test_set][run]:
                        rounds.add(n)
        rounds = sorted(rounds)
        lines.append("## " + task_name + " (" + str(len(scores)) + " worlds)")
        lines.append("")
        # The read-out accuracy and the floor.
        r2_lines = []
        for world in reports:
            report = reports[world]
            names = report.get("pose_names", [])
            r2 = report["r2_per_state_number"]
            pieces = []
            for index in report["pose_dims"]:
                name = names[report["pose_dims"].index(index)] if len(names) > 0 else str(index)
                pieces.append(name + " " + "%.2f" % r2[index])
            r2_lines.append(", ".join(pieces))
            break
        if len(r2_lines) > 0:
            lines.append("Read-out R^2 on held-out normal frames (pose numbers used): " + r2_lines[0] + ".")
        floor_text = []
        for test_set in ["matched", "official"]:
            total = 0.0
            count = 0
            for world in floors:
                if test_set in floors[world]:
                    total = total + floors[world][test_set]["pose_rmse_mean1to10"]
                    count = count + 1
            if count > 0:
                floor_text.append(test_set + " set %.3f rad" % (total / count))
        if len(floor_text) > 0:
            lines.append("Pose floor (the read-out on the real frame's own code, mean over worlds): " + "; ".join(floor_text) + ".")
        lines.append("")
        for pair_name, run_a, run_b in PAIRS:
            present = False
            for world in scores:
                for test_set in scores[world]:
                    if run_a in scores[world][test_set] and run_b in scores[world][test_set]:
                        present = True
            if not present:
                continue
            for test_set in ["matched", "official"]:
                lines.append("### " + pair_name + ", " + test_set + " set: WTM vs World Models (wins / worlds)")
                lines.append("")
                header = "| score |"
                rule = "|---|"
                for n in rounds:
                    header = header + " n = " + str(n) + " |"
                    rule = rule + "---|"
                lines.append(header)
                lines.append(rule)
                for column, score_name, decimals in SCORES:
                    row = "| " + score_name + " |"
                    for n in rounds:
                        mean_a, mean_b, wins, count = compare(scores, test_set, run_a, run_b, n, column)
                        if count == 0:
                            row = row + " - |"
                            continue
                        a_text = fmt(mean_a, column, decimals)
                        b_text = fmt(mean_b, column, decimals)
                        if mean_a < mean_b:
                            a_text = "**" + a_text + "**"
                        else:
                            b_text = "**" + b_text + "**"
                        row = row + " " + a_text + " vs " + b_text + " (" + str(wins) + "/" + str(count) + ") |"
                    lines.append(row)
                lines.append("")
    with open(out_json, "w") as json_file:
        json.dump(data, json_file, indent=1)
    with open(out_md, "w") as md_file:
        md_file.write("\n".join(lines) + "\n")
    print("wrote " + out_json + " and " + out_md + " for " + str(len(data["tasks"])) + " tasks")


# Run the main function when this file is run directly.
if __name__ == "__main__":
    main()
