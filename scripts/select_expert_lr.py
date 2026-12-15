"""Pick the expert-bank learning rate for each of Person A's banks (a1-a3).

Reads the curves written by scripts/tune_expert_lr.sh and uses validation MAE
only: for each bank, the learning rate with the lowest mean final validation
MAE over the tuning meshes and routers. A learning rate with any non-finite
final value is excluded. Writes the choice and the full table to JSON.
"""
import argparse
import json
import math
from pathlib import Path
import re

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tuning-dir", type=Path, default=Path("results/tuning"))
    parser.add_argument("--output", type=Path, default=Path("results/tuning/expert_lr_choice.json"))
    args = parser.parse_args()

    frames = []
    for path in sorted(args.tuning_dir.glob("expert_lr*_curves.csv")):
        match = re.match(r"expert_lr([0-9.e-]+)_(\d+)_curves\.csv", path.name)
        if not match:
            continue
        frame = pd.read_csv(path)
        frame["expert_lr"] = float(match.group(1))
        frames.append(frame)
    if not frames:
        raise SystemExit("no expert_lr*_curves.csv files found")
    curves = pd.concat(frames)
    last = curves.groupby(["expert_lr", "experts", "dataset", "method"])["step"].transform("max")
    final = curves[curves["step"] == last]
    table = final.groupby(["experts", "expert_lr"])["validation_mae"].agg(["mean", "count"])
    finite = final.groupby(["experts", "expert_lr"])["validation_mae"].apply(
        lambda v: all(math.isfinite(x) for x in v))

    choice, rows = {}, []
    for bank in sorted(final["experts"].unique()):
        candidates = table.loc[bank][finite.loc[bank]]
        best = float(candidates["mean"].idxmin())
        choice[bank] = best
        for lr, row in table.loc[bank].iterrows():
            rows.append({"experts": bank, "expert_lr": lr, "mean_final_validation_mae": row["mean"],
                         "runs": int(row["count"]), "all_finite": bool(finite.loc[(bank, lr)])})
    args.output.write_text(json.dumps({"rule": "lowest mean final validation MAE, finite runs only",
                                       "choice": choice, "table": rows}, indent=2))
    print(json.dumps(choice))
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
