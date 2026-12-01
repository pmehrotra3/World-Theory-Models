# Analysis of a fair-test folder: mean 10-step error per model (mean of the repeats) at every n, per world, and the
# "steps to recover": the first n at which a model's error is within 10% of what it reaches at the largest n, and the
# first n at which it beats "nothing changes". Usage: python3 agg2.py <folder> [model,model,...] [n,n,...]
import csv, glob, os, re, collections, sys
folder = sys.argv[1]
d = collections.defaultdict(list)
for f in sorted(glob.glob(folder + "/*.csv")):
    w = os.path.basename(f)[:-4]
    for r in csv.DictReader(open(f)):
        if r["test_set"] != "matched":
            continue
        base = re.sub(r"_r\d$", "", r["algo"])
        d[(base, w, int(r["n"]))].append(float(r["error_mean1to10"]))
def mean(v):
    return sum(v) / len(v)
bases = sorted(set(k[0] for k in d)); worlds = sorted(set(k[1] for k in d)); ns = sorted(set(k[2] for k in d))
if len(sys.argv) > 2 and sys.argv[2] != "all":
    bases = sys.argv[2].split(",")
show_ns = ns if len(sys.argv) <= 3 else [int(x) for x in sys.argv[3].split(",")]
print("MEAN over %d worlds (mean of repeats), 10-step error" % len(worlds))
print("model".ljust(36), " ".join(str(n).rjust(6) for n in show_ns))
for b in bases:
    row = []
    for n in show_ns:
        vals = [mean(d[(b, w, n)]) for w in worlds if (b, w, n) in d]
        row.append(mean(vals) if len(vals) == len(worlds) else float("nan"))
    print(b.ljust(36), " ".join(("%.2f" % v).rjust(6) for v in row))
# Per world at the chosen n.
for n in show_ns:
    if n == 0:
        continue
    print("\nper world n=%d" % n)
    print("world".ljust(14), " ".join(b[-16:].rjust(16) for b in bases))
    for w in worlds:
        print(w.ljust(14), " ".join(("%.2f" % mean(d[(b, w, n)])).rjust(16) if (b, w, n) in d else "-".rjust(16) for b in bases))
# Steps to recover: the error falls from e0 (n = 0) to e_final (largest n); the milestones are the first n at which half,
# and 90%, of that drop has happened (like "transitions to 90% of pre-change accuracy" in the state-based report).
print("\nSTEPS TO RECOVER: first n with 50%% / 90%% of the error drop from n=0 to n=%d" % ns[-1])
print("world".ljust(14), " ".join(b[-16:].rjust(16) for b in bases))
for w in worlds:
    cells = []
    for b in bases:
        if b == "nothing_changes" or (b, w, ns[-1]) not in d or (b, w, 0) not in d:
            cells.append("-".rjust(16)); continue
        e0 = mean(d[(b, w, 0)]); final = mean(d[(b, w, ns[-1])])
        marks = []
        for share in [0.5, 0.9]:
            target = e0 - share * (e0 - final)
            hit = "never"
            for n in ns:
                if (b, w, n) in d and mean(d[(b, w, n)]) <= target:
                    hit = str(n); break
            marks.append(hit)
        cells.append((marks[0] + " / " + marks[1]).rjust(16))
    print(w.ljust(14), " ".join(cells))
