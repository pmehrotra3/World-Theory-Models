# Running the experiment on an HTCondor pool

The numbered scripts in `scripts/` run anywhere. The files here run them as HTCondor jobs (we used the UW-Madison
CHTC pool: about 2,100 core-hours and 7 GPU-hours for the whole study, two days of wall time). Nothing here is needed
to run the experiment on one machine with `scripts/run.sh`.

## Layout on the pool (under `~/wtm`)

| Folder | What it holds |
|---|---|
| `wtm-cpu.sif`, `wtm-car.sif` | the two container images (MuJoCo tasks; CarRacing adds Box2D), built from `wtm-cpu.def` and `wtm-car.def` in an interactive build job (`condor_submit -i build.sub`) |
| `inputs/code.tar.gz` | the code: `algorithms configs envs scripts tests` (built by `stage_inputs.sh`) |
| `inputs/shared_<task>.tar.gz` | `runs/<task>/shared/0`: the VAE, the encoded series and the held-out sets of every world |
| `inputs/run_<task>_<name>.tar.gz` | a trained memory (`memory.pt` and its configs) |
| `outputs/train/`, `outputs/adapt/<task>/<world>/`, `outputs/fair/`, `outputs/base/` | what the jobs send back |
| `jobs/` | the submit files below, `logs/`, and the watcher's markers |

## The jobs

| Submit file | Runs | Job script |
|---|---|---|
| `train.sub` | one GPU memory training per line of `train_jobs.txt` (task, algorithm, run name, series) | `run_train.sh` |
| `train_fix.sub` | the same with extra options of `04_train_memory.py` per line (`train_jobs_fix.txt`: the early-stopping retrains) | `run_train.sh` |
| `adapt.sub` | one adaptation (`07_adapt.py`) per task, run, world, repeat and repair config; `make_jobs.sh <task>` writes the per-task lists and submit files | `run_adapt.sh` |
| `fair.sub` | one fair test (`08_fair_test.py`) per world, over every adaptation result of that world | `run_fair.sh` |
| `base.sub` | the base-model check (`10_base_check.py`), one job per task | `run_base.sh` |

`chtc_watch.sh` (run with nohup on the access point) submits each task's adaptation jobs when its two memories are
trained, releases jobs held for memory with a larger request, and submits the fair tests when a task's worlds are all
adapted. `resubmit_missing.sh <task>` resubmits adaptation jobs whose result is missing. `collect_results.sh` (run on
the laptop) fetches the fair-test results and unpacks their CSVs into `runs/<task>/<folder>/`, where
`scripts/12_report_data.py` reads them.

Resources that worked: adaptation 2 cpus / 16 GB (a few worlds need more; the watcher raises it), fair test 8 cpus /
12 GB, training 1 GPU of capability 8.0 to 9.0 (the public PyTorch CUDA image lacks kernels for newer cards).
