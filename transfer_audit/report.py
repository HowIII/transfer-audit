"""Writing of result files."""
import csv

from .data import RESULTS

FIELDS = ["no_change", "mean", "G", "G_shuffled", "U", "U_low", "U_high", "I", "I_low", "I_high", "T"]


def flat(keys, parts):
    """One row of a summary table from the output of `audit`."""
    row = dict(keys)
    for name, value in parts.items():
        row[name] = value["value"]
        if name in ("U", "I") and "low" in value:
            row[f"{name}_low"], row[f"{name}_high"] = value["low"], value["high"]
    return row


def write(experiment, name, rows):
    path = RESULTS / experiment / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    keys = [k for k in keys if k not in FIELDS] + [k for k in FIELDS if k in keys]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})
    print("wrote", path)
