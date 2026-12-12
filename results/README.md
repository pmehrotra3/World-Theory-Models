# Results (final, 2 December 2026)

Every number in the report comes from the fair-test CSVs in `csv/`. Nothing is typed in by hand.

| File | What it is |
|---|---|
| `csv/<task>/<folder>/` | the raw fair-test CSVs behind every number (one row per model, repeat, n and held-out set). Folders: `matched_normal` (the main comparison; CarRacing uses `matched_official`), `matched_sens` (sensitivity and ablation variants), `matched_n0` (the hedged start), `base_check` and `base_check_all` (the unchanged world), `matched_normal_faistos` (the independent cheetah replicate), `motion_normal` (the probe scores) |
| `report_data.json` | the same numbers as one data file (per task: `ns`, `worlds`, `main_worlds`, `sets.matched` / `sets.official` with `mean`, `per_world`, `recover`, `repeats`; plus `cheetah_faistos`, `variants`, `base`, `hedged`) |
| `tables.md` | every table: summary over tasks, per task the mean error of all 8 models at every n, per world at n = 20 and 500 (car: n = 20), steps to recover, repeat spread, the cheetah replicate, the sensitivity and ablation variants, the base-model check, the hedged start |
| `findings.md` | the findings in words: the claim, where it holds, the five rivals, the hopper and walker fix, the car's worlds and losses, the sweeps |
| `hyperparameters.md` | every setting with its value and how it was chosen, including the car's bounds and guards and the five baselines |
| `probe_data.json`, `probe_tables.md` | the post-hoc probe scores: the same adapted memories scored in latent space, in pose space and in pixels |

## How to regenerate

From the project root, with no training:

    bash scripts/run_all.sh report

This runs, in order:

    python scripts/12_report_data.py results/csv results/report_data.json
    python scripts/13_report_tables.py results/report_data.json results/tables.md
    python scripts/16_visualize.py        # -> report/figures/ and report/tables/

The probe files are rebuilt with:

    python scripts/15_probe_summary.py results/csv results/probe_data.json results/probe_tables.md
