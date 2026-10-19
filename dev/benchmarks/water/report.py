"""Markdown tables of the water benchmark results in a results.csv written by run.py.

    python report.py results/<run>/results.csv

Prints the tables used in README.md: the median time per evaluation for each code and
thread setting, the ratio of deepmd-kit's times to DeepMDMolly's, and how far
DeepMDMolly's results are from deepmd-kit's. Times taken from an earlier run (run.py's
--reuse) are marked with an asterisk.
"""

import csv
import math
import sys

SINGLE = "1 thread"


def bound(x):
    """x rounded up to one significant digit, e.g. 2.3e-10 -> "3e-10"."""
    if x == 0:
        return "0"
    e = math.floor(math.log10(x))
    m = math.ceil(round(x / 10**e, 6))
    return f"1e{e + 1}" if m == 10 else f"{m}e{e}"


def report(rows):
    ours = [r for r in rows if r["code"] == "DeepMDMolly"]
    theirs = [r for r in rows if r["code"] == "deepmd-kit"]
    ms = lambda r: float(r["median_ms"])
    pick = lambda rs, model, atoms: [r for r in rs if r["model"] == model and int(r["atoms"]) == atoms]
    threads = sorted({r["threads"] for r in ours}, key=lambda t: int(t.split()[0]))
    date = rows[0].get("date", "")
    mark = lambda *rs: "*" if any(r.get("date", date) != date for r in rs) else ""
    lines = [f"{rows[0].get('date', '')}, {rows[0].get('cpu', 'unknown CPU')}. DeepMDMolly {ours[0]['version']} "
             f"on {ours[0]['runtime']}; deepmd-kit {theirs[0]['version']} with {theirs[0]['runtime']}. "
             "Median time per evaluation, in ms."]
    ratios = []
    for model in sorted({r["model"] for r in rows}, key=lambda m: m.endswith("_compressed")):
        kind = "compressed" if model.endswith("_compressed") else "plain"
        lines += ["", f"{kind.capitalize()} model:", "",
                  "| Atoms | " + " | ".join(f"DeepMDMolly, {t}" for t in threads)
                  + " | deepmd-kit, 1 thread | deepmd-kit, best multithreaded |",
                  "|---" * (len(threads) + 3) + "|"]
        for atoms in sorted({int(r["atoms"]) for r in rows if r["model"] == model}):
            jl = {r["threads"]: ms(r) for r in pick(ours, model, atoms)}
            dp = pick(theirs, model, atoms)
            single = next(r for r in dp if r["threads"] == SINGLE)
            dp1 = ms(single)
            best = min((r for r in dp if r["threads"] != SINGLE), key=ms)
            lines.append(f"| {atoms} | " + " | ".join(f"{jl[t]:.0f}" for t in threads)
                         + f" | {dp1:.0f}{mark(single)} | {ms(best):.0f}{mark(best)} ({best['threads']}) |")
            multi = min((v for t, v in jl.items() if t != SINGLE), default=None)
            ratios.append(f"| {kind} | {atoms} | {dp1 / jl[SINGLE]:.2f}{mark(single)} | "
                          + (f"{ms(best) / multi:.2f}{mark(best)} |" if multi else "- |"))
    earlier = sorted({r["date"] for r in theirs if mark(r)})
    if earlier:
        lines += ["", f"\\* deepmd-kit's times from an earlier run ({', '.join(earlier)}), with the same models "
                  "and versions; see environment.txt."]
    lines += ["", "deepmd-kit's time divided by DeepMDMolly's (above 1, DeepMDMolly is faster), on one "
              "thread and with the fastest multithreaded setting of each:", "",
              "| Model | Atoms | 1 thread | Multithreaded |", "|---|---|---|---|", *ratios]
    worst = lambda k: bound(max(float(r[k]) for r in ours))
    gc = [float(r["gc_percent"]) for r in ours]
    lines += ["", f"DeepMDMolly's results match deepmd-kit's: |ΔE| ≤ {worst('max_abs_dE_eV')} eV, "
              f"|ΔF| ≤ {worst('max_abs_dF_eV_per_A')} eV/Å and |ΔW| ≤ {worst('max_abs_dW_eV')} eV. "
              f"Garbage collection takes {min(gc):.0f}-{max(gc):.0f}% of DeepMDMolly's time."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    with open(sys.argv[1], newline="") as f:
        print(report(list(csv.DictReader(f))), end="")
