"""Cells of the four CRISPRi lines: annotations, expression, control halves and encoder cell sample.

All functions read replogle_concat.h5ad, in which the cells of one line are contiguous rows and X
holds log1p library-normalized expression. Row numbers are counted from the first cell of the line.
"""
import hashlib

import h5py
import numpy as np

LINES = {"k562": "replogle", "rpe1": "replogle", "hepg2": "nadig", "jurkat": "nadig"}
CONTROL_SEED, CELL_SEED = 20260710, 20260713
MIN_CONTROL_CELLS = 50
CELLS_PER_PERTURBATION = 24


def annotations(path, line):
    """Perturbation, guide construct, GEM group and barcode of every cell of one line."""
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        lines = [n.decode() for n in obs["cell_line/categories"][:]]
        rows = np.flatnonzero(obs["cell_line/codes"][:] == lines.index(line))
        start, stop = int(rows[0]), int(rows[-1]) + 1
        assert stop - start == len(rows)
        names = [n.decode() for n in obs["gene/categories"][:]]
        return {"start": start, "stop": stop, "names": names,
                "codes": obs["gene/codes"][start:stop].astype(int),
                "constructs": obs["sgID_AB/codes"][start:stop].astype(int),
                "gems": obs["gem_group"][start:stop].astype(int),
                "barcodes": np.array([b.decode() for b in obs["cell_barcode"][start:stop]]),
                "genes": [g.decode() for g in f["var/gene_name_index"][:]]}


def expression(path, cells):
    """Expression of all cells of the line (cells by genes)."""
    with h5py.File(path, "r") as f:
        return f["X"][cells["start"]:cells["stop"]]


def control_halves(cells):
    """Two halves of the control cells of every GEM group with at least 50 control cells.

    Within a GEM group the cells of each guide construct are dealt alternately to the two halves.
    """
    control = cells["codes"] == cells["names"].index("non-targeting")
    halves = {}
    for gem in np.unique(cells["gems"]):
        rows = np.flatnonzero(control & (cells["gems"] == gem))
        if len(rows) < MIN_CONTROL_CELLS:
            continue
        rng = np.random.default_rng(CONTROL_SEED + 7919 * int(gem))
        half = [[], []]
        for construct in rng.permutation(np.unique(cells["constructs"][rows])):
            members = rows[cells["constructs"][rows] == construct]
            for row in members[rng.permutation(len(members))]:
                half[0 if len(half[0]) <= len(half[1]) else 1].append(row)
        halves[int(gem)] = [np.array(h) for h in half]
    return halves


def encoder_cells(cells, line, perturbations):
    """Rows given to the encoders: (perturbations, 24) perturbed cells and both control halves.

    The 24 cells of a perturbation are drawn without replacement, in turn over its GEM groups.
    """
    halves = control_halves(cells)
    perturbed = np.empty((len(perturbations), CELLS_PER_PERTURBATION), dtype=int)
    for i, name in enumerate(perturbations):
        digest = hashlib.sha256(f"{CELL_SEED}:{line}:{name}:0".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        rows = np.flatnonzero(cells["codes"] == cells["names"].index(name))
        by_gem = [rows[cells["gems"][rows] == gem] for gem in sorted(halves)]
        pools = [r[rng.permutation(len(r))] for r in by_gem if len(r)]
        assert sum(len(p) for p in pools) >= CELLS_PER_PERTURBATION
        taken, depth = [], 0
        while len(taken) < CELLS_PER_PERTURBATION:
            active = np.array([p for p in range(len(pools)) if depth < len(pools[p])])
            taken += [pools[p][depth] for p in rng.permutation(active)]
            depth += 1
        perturbed[i] = taken[:CELLS_PER_PERTURBATION]
    return perturbed, [np.concatenate([halves[gem][h] for gem in sorted(halves)]) for h in (0, 1)]


def encoder_input(path, line, perturbations):
    """Expression and barcodes of the encoder cells, gene names and the number of cells per group.

    The order is the 24 cells of each perturbation, then control half a, then control half b.
    """
    cells = annotations(path, line)
    perturbed, controls = encoder_cells(cells, line, perturbations)
    rows = np.concatenate([perturbed.ravel(), *controls])
    return expression(path, cells)[rows], cells["barcodes"][rows], cells["genes"], len(controls[0])


def save_group_means(path, embeddings, perturbations, n_control_a):
    """Mean embedding of each perturbation and of each control half, for cells in encoder_input order."""
    embeddings = np.asarray(embeddings, dtype=float)
    n = len(perturbations)
    perturbed, controls = np.split(embeddings, [n * CELLS_PER_PERTURBATION])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, target_names=np.array(perturbations),
        target_mean_view0=perturbed.reshape(n, CELLS_PER_PERTURBATION, -1).mean(axis=1).astype(np.float32),
        control_mean_view0=np.stack([controls[:n_control_a].mean(axis=0),
                                     controls[n_control_a:].mean(axis=0)]).astype(np.float32))
