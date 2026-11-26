# Fair open-loop prediction errors of the cheetah search models on the held-out NORMAL-world episodes (never the
# altered worlds, so the choice cannot be tuned to the test). Writes runs/cheetah_run/sweep_errors.csv.
import sys, os, importlib
sys.path.insert(0, os.getcwd())
import numpy as np, torch
from algorithms.world_models.data import load_series, make_sequence_batch, pick_device, load_config
dev = pick_device(load_config("configs/cheetah_run/experiment.yaml")["compute"])
MODULES = {"world_models": "algorithms.world_models.memory.mdn_rnn", "world_theory_model": "algorithms.world_theory_model.memory.wtm"}
RUNS = [("world_models", "world_models"), ("world_models", "world_models_mix3"), ("world_models", "world_models_mix10"),
        ("world_theory_model", "world_theory_model"), ("world_theory_model", "world_theory_model_theta4"),
        ("world_theory_model", "world_theory_model_theta8")]
S = "runs/cheetah_run/shared/0/"
train = load_series(S + "series.npz"); mu = train["mu"][~train["is_heldout"]]; ch = mu[:, 1:] - mu[:, :-1]
scale = torch.from_numpy((ch.reshape(-1, 32).std(0) + 1e-6).astype(np.float32)).to(dev)
s = load_series(S + "series_normal.npz"); torch.manual_seed(0); b = make_sequence_batch(s, np.where(s["is_heldout"])[0], dev)
with open("runs/cheetah_run/sweep_errors.csv", "w") as f:
    f.write("model,step1,mean1to10,mean1to30\n")
    for algo, run in RUNS:
        path = "runs/cheetah_run/%s/0/memory.pt" % run
        if not os.path.exists(path):
            print("missing", run); continue
        m = importlib.import_module(MODULES[algo]).load_memory_model(path, dev).eval()
        curves = []
        with torch.no_grad():
            for st in range(50, b["mu"].shape[1] - 30, 50):
                z = b["mu"][:, st]; e = []
                state = m.sequence_final_state(b["z"][:, :st], b["action"][:, :st])
                for k in range(30):
                    z, state = m.step_mean(z, b["action"][:, st + k], state)
                    e.append((((z - b["mu"][:, st + k + 1]) / scale) ** 2).mean())
                curves.append(torch.stack(e))
        c = torch.stack(curves).mean(0).cpu().numpy()
        f.write("%s,%.4f,%.4f,%.4f\n" % (run, c[0], c[:10].mean(), c.mean()))
        print("%-30s 1 step %.3f | 10 steps %.3f | 30 steps %.3f" % (run, c[0], c[:10].mean(), c.mean()), flush=True)
