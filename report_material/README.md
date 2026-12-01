# Report material (prepared 1 December 2026)

Everything here comes from the fair-test CSVs under `runs/<task>/matched_normal/` (CHTC, 3 adaptation repeats) and
`runs/cheetah_run/matched_normal_faistos/` (the independent cheetah replicate). Nothing is typed in by hand.

| File | What it is |
|---|---|
| `tables.md` | every table: summary over tasks (both held-out sets), per task the mean error at every n, per world at n = 20 and 500, steps to recover, repeat spread, the cheetah replicate |
| `report_data.json` | the same numbers as one data file (per task: `ns`, `worlds`, `sets.matched` / `sets.official` with `mean`, `per_world`, `recover`, `repeats`, `small_massive`) |
| `figures/rounds/` | **the filmstrips to use**: one per world for every task (58), `<task>_filmstrip_<world>_n0-20-500_push<motors>.png` (CarRacing `n0-20-100`): row 1 the real world, then World Models after 0 / 20 / 500 transitions, then the WTM after 0 / 20 / 500; the changed motor held at full command (all motors for massive and background changes) from frame 120 of held-out episode 0, 60 steps, every tenth frame, 4x size, no error rows |
| `figures/` (top level) | the earlier strips (two rounds per strip, some with error rows); kept for reference |
| `hyperparameters.md` | every setting with its value and how it was chosen; which ones the ablation and sensitivity runs vary |
| `AI_USAGE_draft.md` | a draft of the AI-usage statement, for the author to edit |
| `findings.md` | the findings in words: the claim, where it holds, where it does not, what the tests of the shortfalls showed |
| Results page | https://claude.ai/artifact/GYdZUsRk2vXThTf9wDP6UX (interactive charts of the same data, private until shared) |

Everything is in: the main comparison on six tasks, the sensitivity sweep (held-out gate 0 / 2 / 5 / 10%), the ablations
without re-link, without settings, without fine-tune and without the motor knobs, the stricter-edit test on hopper and
cheetah, and the hedged-start test at n = 0. Nothing is missing: the last sweep run (cheetah, 0% gate, HeavyGravity,
12 hours) came in on 1 December at 12:15 CST and its fair test is included.

## How to regenerate

    # on the laptop, after copying new fair-test results into runs/<task>/<folder>/ (cluster/collect_results.sh)
    python3 scripts/12_report_data.py "<project root>" report_material/report_data.json
    python3 scripts/13_report_tables.py report_material/report_data.json report_material/tables.md
    # the raw CSVs behind every number are copied to report_material/csv/<task>/<folder>/
    # filmstrips (on the server, needs the run folders): scripts/11_filmstrip.py --help; .claude/jobs/strips_rounds.sh makes all 58
