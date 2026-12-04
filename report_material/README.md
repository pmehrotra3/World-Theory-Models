# Report material (final, 2 December 2026)

Everything here comes from the fair-test CSVs under `runs/<task>/matched_normal/` (the five MuJoCo tasks),
`runs/carracing/matched_official/` (CarRacing; the official data-collection controller drives the exploration and the test
episodes), `runs/<task>/base_check/` (the normal world itself), `runs/cheetah_run/matched_normal_faistos/` (the
independent cheetah replicate) and the sweep folders (`matched_sens`, `matched_n0`). Copies of every CSV are in `csv/`.
Nothing is typed in by hand.

| File | What it is |
|---|---|
| `findings.md` | the findings in words: the claim, where it holds, the five rivals, the hopper and walker fix, the car's drastic worlds and honest losses, the sweeps |
| `tables.md` | every table: summary over tasks (both held-out sets), per task the mean error of all 8 models at every n (hopper and walker also the multi-step and early-stopped memories), per world at n = 20 and 500 (car: n = 20), steps to recover, repeat spread, the cheetah replicate, the sensitivity and ablation variants, the base-model check, the hedged start |
| `report_data.json` | the same numbers as one data file (per task: `ns`, `worlds`, `main_worlds`, `sets.matched` / `sets.official` with `mean`, `per_world`, `recover`, `repeats`; plus `cheetah_faistos`, `variants`, `base`, `hedged`) |
| `csv/<task>/<folder>/` | the raw fair-test CSVs behind every number (one row per model, repeat, n and held-out set); `base_check_all/Normal.csv` is the normal-world check of every trained memory in one pass (lab server, `.claude/jobs/base_check_all.sh`) |
| `figures/rounds/` | **the filmstrips to use**: one per world for every task (57): `<task>_filmstrip_<world>_n0-20-500_push<motors>.png` (CarRacing `carracing_filmstrip_<world>_n0-20-100_push<pedals>.png`): row 1 the real world, then World Models after 0 / 20 / 500 transitions (car 0 / 20 / 100), then the WTM; the changed motor held at full command (all motors for massive and background changes) from frame 120 of held-out episode 0, 60 steps, every tenth frame, 4x size, no error rows |
| `hyperparameters.md` | every setting with its value and how it was chosen, including the car's bounds and guards and the five baselines |
| `probe_tables.md`, `probe_data.json` | the post-hoc probe scores (4 December): the same adapted memories scored in latent space, in pose space (a frozen read-out network from code to MuJoCo joint angles) and in pixels against the shared VAE's reconstruction; `figures/probe/<task>/` and `figures/probe_ms/<task>/` hold the filmstrips with the VAE reconstruction row (row 2) |
| `AI_USAGE_draft.md` | a draft of the AI-usage statement, for the author to edit |
| Results page | https://claude.ai/artifact/GYdZUsRk2vXThTf9wDP6UX (interactive charts of the same data for all 8 models and 6 tasks, the 57 strips, the shortfalls, the sweeps; private until shared) |

Everything is in: the main comparison on six tasks with 3 adaptation repeats (8 models: World Models, the WTM with and
without knobs, DreamerV3-style, TD-MPC2-style, RIM-style, official DreamerV3 RSSM, official TD-MPC2); the hopper and
walker multi-step and early-stopped memories; CarRacing with the 7 main worlds (4 drastic ones) and 5 subtle worlds; the
sensitivity sweep (held-out gate 0 / 2 / 5 / 10%); the ablations without re-link, without settings, without fine-tune
and without the motor knobs; the stricter-edit test; the hedged start at n = 0; the base-model check. The last fair tests
(walker, hopper and the car, all models) came in on 2 December at about 15:00 CST.

## How to regenerate

    # on the laptop, after copying new fair-test results into runs/<task>/<folder>/ (cluster/collect_results.sh)
    python3 scripts/12_report_data.py "<project root>" report_material/report_data.json
    python3 scripts/13_report_tables.py report_material/report_data.json report_material/tables.md
    # then copy runs/<task>/<folder>/*.csv to report_material/csv/<task>/<folder>/
    # filmstrips (on the server, needs the run folders): scripts/11_filmstrip.py --help;
    #   .claude/jobs/strips_rounds.sh makes the 50 MuJoCo strips, .claude/jobs/strips_car_official.sh the 7 car strips
    # probe scores (CHTC: cluster/make_jobs_probe.sh <task>, condor_submit probe_<task>.sub; then on the laptop):
    bash cluster/collect_probe.sh
    python3 scripts/15_probe_summary.py "<project root>" report_material/probe_data.json report_material/probe_tables.md
