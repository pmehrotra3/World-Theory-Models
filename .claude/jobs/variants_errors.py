# Compares the fair open-loop prediction errors of every cheetah model (originals and variants) on the held-out episodes
# of the normal world. Prints a table and writes runs/cheetah_run/variants_errors.csv.
import sys, os, importlib
sys.path.insert(0, os.getcwd())
import numpy as np, torch
from algorithms.world_models.data import load_series, make_sequence_batch, pick_device, load_config
dev = pick_device(load_config("configs/cheetah_run/experiment.yaml")["compute"])
MODULES = {"world_models": "algorithms.world_models.memory.mdn_rnn", "world_theory_model": "algorithms.world_theory_model.memory.wtm",
           "world_theory_model_aux": "algorithms.world_theory_model_aux.memory.wtm"}
S = "runs/cheetah_run/shared/0/"
train = load_series(S + "series.npz"); mu = train["mu"][~train["is_heldout"]]; ch = mu[:, 1:] - mu[:, :-1]
scale = torch.from_numpy((ch.reshape(-1, 32).std(0) + 1e-6).astype(np.float32)).to(dev)
s = load_series(S + "series_normal.npz"); torch.manual_seed(0); b = make_sequence_batch(s, np.where(s["is_heldout"])[0], dev)
rows = [("nothing changes", None)]
for algo in MODULES:
    for variant in ["", "_rollout", "_direct"]:
        path = "runs/cheetah_run/%s%s/0/memory.pt" % (algo, variant)
        log = "runs/logs/cheetah_run/04_train_memory_%s%s.log" % (algo, variant)
        if os.path.exists(path) and open(log).read().rstrip().endswith("DONE"):
            rows.append((algo + variant, importlib.import_module(MODULES[algo]).load_memory_model(path, dev).eval()))
with open("runs/cheetah_run/variants_errors.csv", "w") as f:
    f.write("model,step1,mean1to10,mean1to30,step30\n")
    for name, m in rows:
        curves = []
        with torch.no_grad():
            for st in range(50, b["mu"].shape[1] - 30, 50):
                z = b["mu"][:, st]; e = []
                state = m.sequence_final_state(b["z"][:, :st], b["action"][:, :st]) if m is not None else None
                for k in range(30):
                    if m is not None: z, state = m.step_mean(z, b["action"][:, st + k], state)
                    e.append((((z - b["mu"][:, st + k + 1]) / scale) ** 2).mean())
                curves.append(torch.stack(e))
        c = torch.stack(curves).mean(0).cpu().numpy()
        f.write("%s,%.4f,%.4f,%.4f,%.4f\n" % (name, c[0], c[:10].mean(), c.mean(), c[-1]))
        print("%-34s 1 step %.3f | 10 steps %.3f | 30 steps %.3f | step 30 %.2f" % (name, c[0], c[:10].mean(), c.mean(), c[-1]), flush=True)
