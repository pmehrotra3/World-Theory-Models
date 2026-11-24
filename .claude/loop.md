# Every wake-up (about every 20 minutes)

1. Read PROGRESS.md first. Do not rely on memory of earlier turns.

2. Check every job in RUNNING JOBS:
   - Is the process still alive? (ps -p <PID>)
   - Read the last 30 lines of its log.
   - Look for errors, NaN or inf losses, or no new log line for 30+ minutes (a stall).

3. If a job FINISHED ("DONE" in its log):
   - Check its outputs exist and look sane (files present, sizes, loss went down).
   - Run the tests for that stage (pytest tests/ -q).
   - Record the result in PROGRESS.md and remove the job from RUNNING JOBS.

4. If a job FAILED or STALLED:
   - Read the error, fix the bug in the simple commented style, and restart it in the background.
   - If the same stage fails 3 times, write it under BLOCKERS with the error and what you tried,
     and do not start new work on that stage.

5. If nothing is running, start the next step of the pipeline in the background. Gates first:
   - Gate 1 (official weights in PyTorch, 100 episodes): mean return ≥ 800 → PASS, continue.
     Below 800 → WAITING FOR USER, with the number and your best guess why. Do not continue.
   - Gate 2 (our VAE + memory): reconstructions saved as PNGs, linear probe R² for car speed ≥ 0.8,
     held-out losses stable → PASS, continue. Otherwise WAITING FOR USER.
   - Gate 3 (PPO in the dream, WM and WTM, 100 real episodes each): record both returns → continue.
   - Gate 4 (pilot SwapPedals + WeakGas): CSVs and the two figures written → pilot finished.
   - Never advance past a gate marked WAITING FOR USER.

6. Keep total CPU use within 60 cores. Start a new job only if the cores are free.

7. Never delete collected data or checkpoints. Never change an official World Models number without an
   entry in DEVIATIONS.md.

8. End every wake-up by adding a 3–5 line entry to the LOG section of PROGRESS.md (time, what changed,
   next step) and printing the same lines.

9. When Gate 4 is done, or everything is WAITING FOR USER or BLOCKED with nothing left to run, print a final
   summary of all gate results and say "Pilot complete — cancel the loop" or "Waiting for user".
