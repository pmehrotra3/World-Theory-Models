# What this file is for:
#   Runs every test file in tests/ and prints one line per file: PASS or FAIL, with how many tests passed.
#   Ends with a summary, and exits with 1 if anything failed.
#
# How to run it (from the project root):
#   python run_tests.py
#
# Note: tests/test_port.py checks the port against the official World Models weights, so it needs the official code:
#   git submodule update --init   (it lives in .claude/references/WorldModelsExperiments)

# glob lists the test files; os builds paths; re reads pytest's summary line.
import glob
import os
import re
# subprocess runs pytest; sys gives the Python program that is running this file.
import subprocess
import sys

# The project folder (the folder of this file).
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


# What it does:
#   Runs one test file with pytest.
# Inputs:
#   path: string, the test file.
# Returns:
#   passed: bool.   summary: string, pytest's last line (for example "5 passed in 3.2s").
def run_file(path):
    # The tests never need a GPU, so they do not take one away from running jobs.
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run([sys.executable, "-m", "pytest", path, "-q", "-p", "no:warnings"], cwd=PROJECT_ROOT,
                            env=environment, capture_output=True, text=True)
    lines = result.stdout.strip().splitlines()
    summary = "no output"
    if len(lines) > 0:
        summary = lines[-1]
    summary = re.sub(r"=+", "", summary).strip()
    return result.returncode == 0, summary


# What it does:
#   Runs every test file and prints the results.
# Inputs: none.   Returns: nothing (exits with 1 if a file failed).
def main():
    files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "tests", "test_*.py")))
    failed = 0
    for path in files:
        name = os.path.basename(path)
        print("running " + name + " ...", flush=True)
        passed, summary = run_file(path)
        if passed:
            print("PASS  " + name + "   (" + summary + ")", flush=True)
        else:
            print("FAIL  " + name + "   (" + summary + ")", flush=True)
            failed = failed + 1
    print("")
    print(str(len(files) - failed) + " of " + str(len(files)) + " test files passed")
    if failed > 0:
        sys.exit(1)


# Run the main function when this file is run directly.
if __name__ == "__main__":
    main()
