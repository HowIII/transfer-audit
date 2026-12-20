#!/usr/bin/env python3
"""Print the rows of the result tables in the paper from the files in results/.

  python paper/tables.py            all tables
  python paper/tables.py main       one table
"""
import argparse
import csv
from pathlib import Path
from statistics import mean

RESULTS = Path(__import__("os").environ.get("TRANSFER_AUDIT_RESULTS", Path(__file__).resolve().parents[1] / "results"))
LABEL = {"affine": "Affine", "rbf": "RBF", "expression": "Expression ridge", "state": "STATE ridge", "tahoe": "Tahoe ridge",
         "presage": "PRESAGE", "tabicl": "TabICL"}
LINE = {"k562": "K562", "rpe1": "RPE1", "hepg2": "HepG2", "jurkat": "Jurkat"}
DIRECTIONS = [("replogle", "k562_to_rpe1"), ("replogle", "rpe1_to_k562"), ("nadig", "hepg2_to_jurkat"), ("nadig", "jurkat_to_hepg2")]
BOTH = [("replogle", "both"), ("nadig", "both")]


def read(experiment):
    with (RESULTS / experiment / "summary.csv").open() as f:
        return list(csv.DictReader(f))


def pick(rows, **where):
    found = [r for r in rows if all(r[k] == str(v) for k, v in where.items())]
    assert len(found) == 1, (len(found), where)
    return found[0]


def crispri(model, dataset, direction, loss="weighted", shuffle="stratified"):
    """Results of one adapter with 32 anchors."""
    where = dict(dataset=dataset, direction=direction, loss=loss, shuffle=shuffle, model=model)
    if model in ("affine", "rbf"):
        return pick(read("crispri_affine_rbf"), **where)
    return pick(read("crispri_ridge"), experiment="anchors", anchors=32, **where)


def number(value, digits=1):
    text = f"{float(value):.{digits}f}"
    if float(text) == 0:
        return text.lstrip("-")
    return text.replace("-", "$-$")


def signed(value):
    text = number(value)
    return "$+$" + text if float(value) > 0 and float(text.replace("$-$", "-")) != 0 else text


def interval(row, name):
    return f"[{number(row[name + '_low'])}, {number(row[name + '_high'])}]"


def line(*cells):
    print("    " + " & ".join(cells) + r" \\")


def table_main():
    for group in (("affine", "rbf"), ("expression", "state", "tahoe")):
        first = [crispri(group[0], *c) for c in BOTH]
        if group[0] == "affine":
            line("No change", *[x for r in first for x in (number(r["no_change"]), "", "", "")])
        line("Mean", *[x for r in first for x in (number(r["mean"]), "", "", "")])
        for model in group:
            rows = [crispri(model, *c) for c in BOTH]
            line(LABEL[model], *[x for r in rows for x in (
                number(r["G"]), number(r["G_shuffled"]), f"{signed(r['U'])} {interval(r, 'U')}", f"{number(r['I'])} {interval(r, 'I')}")])


def table_direction():
    for group in (("affine", "rbf"), ("expression", "state", "tahoe")):
        first = [crispri(group[0], *c) for c in DIRECTIONS]
        if group[0] == "affine":
            line("No change", *[x for r in first for x in (number(r["no_change"]), "", "")])
        line("Mean", *[x for r in first for x in (number(r["mean"]), "", "")])
        for model in group:
            line(LABEL[model], *[x for c in DIRECTIONS for r in [crispri(model, *c)]
                                 for x in (number(r["G"]), signed(r["U"]), number(r["I"]))])


def table_sensitivity():
    for model in ("affine", "rbf", "expression", "state", "tahoe"):
        cells = []
        for dataset in ("replogle", "nadig"):
            for loss in ("weighted", "unweighted"):
                s, g = (crispri(model, dataset, "both", loss, kind) for kind in ("stratified", "global"))
                cells += [signed(s["U"]), number(s["I"]), number(g["I"])]
        line(LABEL[model], *cells)


def published(method, destination, anchors, genes="all"):
    """The five folds of one method. Anchors is 32 or 312; the larger number is 312 or 313, depending on the fold."""
    rows = [r for r in read("published_methods") if r["method"] == method and r["dataset"] == "nadig"
            and r["destination"] == destination and r["genes"] == genes and r["loss"] == "unweighted"
            and (int(r["anchors"]) == 32) == (anchors == 32)]
    assert sorted(r["fold"] for r in rows) == list("12345")
    return sorted(rows, key=lambda r: r["fold"])


def table_published():
    for method, anchors, genes in (("presage", 32, "all"), ("tabicl", 32, "all"), ("tabicl", 312, "all"),
                                   ("tabicl", 32, "20_de"), ("tabicl", 312, "20_de")):
        cells = []
        for destination in ("hepg2", "jurkat"):
            rows = published(method, destination, anchors, genes)
            value = {k: mean(float(r[k]) for r in rows) if rows[0][k] else None for k in ("no_change", "mean", "G", "U", "I")}
            cells += ["--" if value["no_change"] is None else number(value["no_change"]), number(value["mean"]),
                      number(value["G"]), signed(value["U"]), number(value["I"])]
        line(LABEL[method], str(anchors), "all" if genes == "all" else "20 DE", *cells)


def table_folds():
    for method, anchors in (("presage", 32), ("tabicl", 32), ("tabicl", 312)):
        for destination in ("hepg2", "jurkat"):
            line(LABEL[method], str(anchors), LINE[destination],
                 *[signed(-float(r["error_vs_mean"])) for r in published(method, destination, anchors)])


def table_state():
    for source, destination in (("k562", "rpe1"), ("rpe1", "k562")):
        r = pick(read("published_methods"), method="state_retrained", source=source, loss="weighted")
        line(f"{LINE[source]}$\\rightarrow${LINE[destination]}", number(r["no_change"]), number(r["mean"]), number(r["G"]),
             f"{signed(r['U'])} {interval(r, 'U')}", f"{number(r['I'])} {interval(r, 'I')}")


def table_datasets():
    for pair in ("A549-K562", "A549-MCF7", "K562-MCF7"):
        for model, draws in (("affine", 1), ("rbf", 3)):
            r = pick(read("sciplex3"), pair=pair, model=model, draws=draws, anchors=32, loss="weighted", shuffle="stratified")
            line("sci-Plex 3, " + pair.replace("-", "--"), LABEL[model], *[number(r[k]) for k in ("no_change", "mean", "G")],
                 signed(r["U"]), number(r["I"]))
    rows = [("DrugMatrix", m, pick(read("drugmatrix"), direction="both", model=m, loss="weighted", shuffle="global"))
            for m in ("affine", "rbf")]
    rows.append(("Frangieh et al.", "tabicl", pick(read("published_methods"), dataset="frangieh")))
    for name, model, r in rows:
        line(name, LABEL[model], *[number(r[k]) for k in ("no_change", "mean", "G")], signed(r["U"]), number(r["I"]))


def table_anchors():
    """Figure 5 as numbers: Mean minus No change, and U and I of the models, for 4 to 64 anchors."""
    anchors = (4, 8, 16, 32, 64)
    ridge = [r for r in read("crispri_ridge") if r["experiment"] == "anchors"]
    sciplex = read("sciplex3")
    blocks = [(name, [pick(ridge, dataset=d, direction="both", model="expression", anchors=k, penalty="1",
                           loss="weighted", shuffle="stratified") for k in anchors], {"expression": None})
              for d, name in (("replogle", "Replogle"), ("nadig", "Nadig"))]
    for pair in ("A549-K562", "A549-MCF7", "K562-MCF7"):
        rows = {m: [pick(sciplex, pair=pair, model=m, anchors=k, draws=1, loss="weighted", shuffle="stratified")
                    for k in anchors] for m in ("affine", "rbf")}
        blocks.append(("sci-Plex 3, " + pair.replace("-", "--"), rows["affine"], rows))
    for name, first, models in blocks:
        line(name, "Mean", *[c for r in first for c in (signed(float(r["mean"]) - float(r["no_change"])), "")])
        for model, rows in models.items():
            rows = rows or first
            line("", LABEL[model], *[c for r in rows for c in (signed(r["U"]), number(r["I"]))])


def table_simulation():
    """Scenarios with a known answer: gain of a predictor that knows the signal, and gain over the shift and I of the ridge adapters."""
    rows = read("simulation")
    for scenario, name in (("constant_shift", "Constant shift"), ("signal_half", r"Signal, $\gamma=0.5$"),
                           ("signal_one", r"Signal, $\gamma=1$")):
        print(r"    \multicolumn{7}{@{}l}{" + name + r"} \\")
        for dataset in ("replogle", "nadig"):
            for model in ("expression", "tahoe"):
                r = {p: pick(rows, scenario=scenario, model=model, penalty=p, scope=dataset, shuffle="stratified") for p in (1, 1000)}
                first = model == "expression"
                line(r"\quad " + dataset.capitalize() if first else "",
                     number(r[1]["oracle_gain_over_shift"]) if first else "", LABEL[model].replace(" ridge", ""),
                     *[number(r[p]["gain_over_shift"], 0) for p in (1, 1000)], *[number(r[p]["I"], 0) for p in (1, 1000)])


TABLES = {"main": table_main, "direction": table_direction, "published": table_published, "state": table_state,
          "datasets": table_datasets, "sensitivity": table_sensitivity, "folds": table_folds,
          "anchors": table_anchors, "simulation": table_simulation}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", nargs="*", help=", ".join(TABLES))
    for name in parser.parse_args().table or TABLES:
        print(f"% {name}")
        TABLES[name]()
