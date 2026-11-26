# Assembles reports/multi_task_report.html from the template, the result files and the film strips (file assembly only).
import base64, csv, glob, json, os, re
data = {"matched": {}, "scores": {}, "sweep": [], "other_scores": {}}
RUNS = ["world_models", "world_models_mix10", "world_theory_model", "world_theory_model_theta8", "world_theory_model_aux"]
for change in ["DisableHalf", "WeakAll", "SwapSides", "FlipAll", "HeavyGravity"]:
    entry = {"lines": {}}
    for row in csv.DictReader(open("runs/cheetah_run/matched/" + change + ".csv")):
        if row["test_set"] != "matched":
            continue
        point = [int(row["n"]), float(row["error_mean1to10"]), float(row["accuracy_mean1to10"])]
        if row["algo"] == "nothing_changes":
            entry["baseline"] = point[1:]
        else:
            entry["lines"].setdefault(row["algo"] + "|" + row["edit_order"], []).append(point)
    data["matched"][change] = entry
for run in RUNS:
    row = {}
    for path in glob.glob("runs/cheetah_run/" + run + "/0/eval_CheetahRunWM*-v0.txt"):
        world = re.sub(r"^eval_CheetahRunWM-?", "", os.path.basename(path)).replace("-v0.txt", "").replace("v0.txt", "")
        text = open(path).read()
        row[world if world else "normal"] = [float(re.search(r"mean_return ([-0-9.e]+)", text).group(1)),
                                             float(re.search(r"std_return ([-0-9.e]+)", text).group(1))]
    data["scores"][run] = row
for row in csv.DictReader(open("runs/cheetah_run/sweep_errors.csv")):
    data["sweep"].append([row["model"], float(row["step1"]), float(row["mean1to10"]), float(row["mean1to30"])])
old = json.load(open("reports/assets/data.json"))
for task in ["carracing", "walker_walk", "hopper_stand", "finger_spin", "reacher_easy"]:
    data["other_scores"][task] = {}
    for run in ["world_models", "world_theory_model", "world_theory_model_aux"]:
        data["other_scores"][task][run] = old["scores"][task][run]["normal"][:2]
images = {}
for path in sorted(glob.glob("reports/assets/*.jpg")):
    images[os.path.basename(path)[:-4]] = "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()
page = open("reports/multi_task_template.html").read().replace("/*DATA*/null", json.dumps(data)).replace("/*IMAGES*/null", json.dumps(images))
open(os.environ.get("REPORT_FRAGMENT", "reports/multi_task_page.html"), "w").write(page)
head = '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>body{margin:0}[hidden]{display:none!important}</style></head><body>\n'
open("reports/multi_task_report.html", "w").write(head + page + "</body></html>\n")
print(len(page))
