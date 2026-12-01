# Every wake-up (every 30 minutes): a short status report

1. Read .claude/PROGRESS.md (RUNNING JOBS and the top of LOG) first. Do not rely on memory of earlier turns.

2. Check every job in RUNNING JOBS on faistos (ssh faistos; if the VPN is off, report that and stop):
   - Is the process alive? (ps -p <PID>)
   - The last lines of its log and of the step it is in (runs/logs/...).
   - Errors, NaN or inf losses, "FAILED", or no new log line for 30+ minutes (a stall).
   - Free disk (df -h ~) and our CPU use (ps -u $(whoami) -o pcpu= summed; the limit is 100 cores).

3. Report to the user in a few lines and one small table: job, step it is in, progress (step x/4000, worlds done, ...),
   expected finish, disk, cores. Plain words, no jargon.

4. If a job FINISHED ("ALL DONE" in its log): copy its results locally (rsync, never --delete), analyse them (mean of
   repeats, per world, both models, steps to recover), report the numbers honestly, record them in PROGRESS.md LOG and
   .claude/EXPERIMENT_PLAN.md, and remove the job from RUNNING JOBS.

5. If a job FAILED or STALLED: read the error, fix the bug in the project's simple commented style, sync and restart it
   in the background (kill only by exact PID). If the same step fails 3 times, write it under BLOCKERS and stop that job.

6. The user gave full autonomy (2026-11-30): when a phase finishes, judge its gate (.claude/EXPERIMENT_PLAN.md) and start
   the next phase at once; say in the report what was decided and why. Follow the plan's order: knobs -> 3 repeats and
   returns -> the other 4 environments -> the report.

7. Never delete collected data or checkpoints. Release a disk reserve file (~/disk_reserve/reserve_NN.bin, highest
   number first) only if free disk is below about 3 GB, and log it.

8. End every wake-up by adding a 2-4 line entry to the LOG section of PROGRESS.md (time, state, next step).
