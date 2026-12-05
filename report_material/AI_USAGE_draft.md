# Documentation of AI usage (draft for the author to edit)

This project was built with Claude Code (Anthropic), run inside the author's editor and terminal, as a coding and
experiment-running assistant. The author directed the work; the assistant wrote and ran code under that direction.

## What the assistant did

- Wrote the code of the repository in the project's required style (plain Python, every file and function with a header
  comment, no comprehensions), including the port of the World Models baseline, the World Theory Model, its repair
  (search) procedure, the motor knobs, the data pipeline, the evaluation scripts and the tests.
- Wrote the job scripts for the two machines used (a lab server and the campus HTCondor pool), submitted and monitored
  the runs, diagnosed and fixed failures (rendering libraries in the container, GPU types, file-name clashes, missing
  configuration files), and kept a running log (`.claude/PROGRESS.md`) of every step.
- Produced the analysis: the fair-test aggregation, the steps-to-recover measure, the results page with its charts,
  the filmstrips, the tables in this folder and the hyper-parameter list.
- Drafted this file.

## What the author decided

- The research question and the claim to test; the choice of the strict setting (no randomised or changed worlds in
  training for either model) after the randomised-world phase; the requirement that massive changes be included; the
  requirement that comparisons be fair and shortfalls reported.
- Each gate of the plan: keeping or dropping each stage (the programmer and practice ideas were tried and set aside;
  the motor knobs were kept), moving the experiments to the campus pool, what to test when results fell short
  (hedged start, stricter edits, no fine-tune, held-out gate), and what belongs in the report.
- The report (`report/main.tex`), the longer paper-format write-up (`paper/main.tex`) and the lightning-talk slides
  (`report/slides.tex`) were drafted by the assistant from the report material at the author's request and are
  reviewed and edited by the author before submission; every number in them is read from the result files by
  `paper/make_figures.py`.

## What was checked, and how

- Every number in the report comes from CSV files written by the evaluation script, aggregated by a short script that
  the author can re-run (`report_data.json`, `tables.md`).
- The fair test scores every model on the same fixed held-out episodes, independent of each model's own loss.
- Unit tests cover the repair edits (swap, dead motor, reversed motor, weak motor) and the environments.

## Known limits of the assistance

- The assistant proposed experiments and interpretations; some were wrong on first try (for example a "too old GPU"
  diagnosis that was a "too new GPU"), and were corrected by re-running. The log records these.
- Generated prose was kept short and specific; where a sentence could not be tied to a number or a file, it was cut.
