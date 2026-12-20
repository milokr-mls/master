#!/usr/bin/env python3
"""
so4_site_scan_gemmi.py -- gemmi + NumPy port of the ChimeraX script so4_site_scan.py

For every structure file under QUERY_DIR (recursive), one file per task, in parallel:
  1. read the file with gemmi (PDB or mmCIF, gzipped or not),
  2. superimpose each model on reference chain A following ChimeraX matchmaker's
     documented procedure for 'pairing bs' (minus its secondary-structure term):
     BLOSUM-62 global alignment of every protein chain against the reference chain,
     keep the best-scoring chain, least-squares fit of its CA pairs, then drop the
     farthest pairs (10 % of all pairs or half of the pairs beyond the cutoff,
     whichever is fewer) and refit until no pair lies more than 2.0 A apart,
  3. list query atoms from ANY chain or residue that occupy the space of the
     reference residue A:1002 (SO4),
  4. write the same CSV columns and atom labels as so4_site_scan.py.

Usage
    python so4_site_scan_gemmi.py ref.pdb /path/queries -j 8
    python so4_site_scan_gemmi.py ref.pdb /path/queries --qc --limit 50      # pilot run
    python so4_site_scan_gemmi.py ref.cif /path/queries --mode overlap --symmetry

Requires Python >= 3.8, numpy and gemmi >= 0.6   (pip install gemmi numpy)
"""

import argparse
import csv
import multiprocessing as mp
import os
import re
import sys
import time
from types import SimpleNamespace

import numpy as np

try:
    import gemmi
except ImportError:
    sys.exit("This script needs gemmi:  pip install gemmi")

EXTENSIONS = (".pdb", ".ent", ".cif", ".mmcif",
              ".pdb.gz", ".ent.gz", ".cif.gz", ".mmcif.gz")
EXTRA_WATER = {"TIP", "TIP3", "SOL"}      # Residue.is_water() covers HOH, WAT, H2O, DOD
QC_HEADER = ["paired_query_chain", "rmsd_pruned", "n_pruned_pairs", "rmsd_all_pairs"]
STD3 = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY",
            H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER",
            T="THR", W="TRP", Y="TYR", V="VAL")
# Bondi (1964) van der Waals radii in A; elements missing from Bondi's table get 1.80 A.
BONDI = dict(H=1.20, C=1.70, N=1.55, O=1.52, F=1.47, P=1.80, S=1.80, Cl=1.75, Br=1.85,
             I=1.98, Se=1.90, Na=2.27, Mg=1.73, K=2.75, Ni=1.63, Cu=1.40, Zn=1.39)
DEFAULT_RADIUS = 1.80
CIGAR_RE = re.compile(r"(\d+)([MID])")

CFG = REF = SCORING = None                # init_worker() sets these in every process
_RESNAME_CACHE = {}


# ----------------------------------------------------------------------------- helpers
def find_files(root):
    """All structure files under root (recursive), in a reproducible order."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        found += [os.path.join(dirpath, f) for f in sorted(filenames)
                  if f.lower().endswith(EXTENSIONS)]
    return found


def xyz(atom):
    p = atom.pos
    return (p.x, p.y, p.z)


def element(atom):
    """Element symbol ('H' also for deuterium)."""
    return "H" if atom.is_hydrogen() else atom.element.name.capitalize()


def vdw_radius(atom):
    return BONDI.get(element(atom), DEFAULT_RADIUS)


def best_site(residue, name):
    """Highest-occupancy atom site with this name in the residue (first one on ties)."""
    best = None
    for atom in residue:
        if atom.name == name and (best is None or atom.occ > best.occ):
            best = atom
    return best


def norm_resname(name):
    """Standard amino-acid name for BLOSUM-62 scoring (MSE -> MET); UNK when unknown."""
    if name not in _RESNAME_CACHE:
        info = gemmi.find_tabulated_residue(name)
        code = info.one_letter_code.upper() if info is not None else "X"
        _RESNAME_CACHE[name] = STD3.get(code, "UNK")
    return _RESNAME_CACHE[name]


def polymer_ca(chain):
    """Normalized residue names and CA coordinates (NaN rows where CA is missing)."""
    names, coords = [], []
    polymer = chain.get_polymer()
    for res in polymer.first_conformer():
        ca = best_site(res, "CA")
        names.append(norm_resname(res.name))
        coords.append(xyz(ca) if ca is not None and element(ca) == "C" else (np.nan,) * 3)
    return names, np.array(coords, float).reshape(-1, 3)


def aligned_pairs(cigar, n_ref, n_query):
    """(ref_index, query_index) pairs from a gemmi CIGAR string.

    gemmi.align_string_sequences(query, target, ...) reports M for aligned columns,
    I for residues present only in its first argument (here the reference) and D for
    residues present only in its second argument (here the query chain).
    """
    pairs, i, j = [], 0, 0
    for count, op in CIGAR_RE.findall(cigar):
        count = int(count)
        if op == "M":
            pairs.extend(zip(range(i, i + count), range(j, j + count)))
            i, j = i + count, j + count
        elif op == "I":
            i += count
        else:
            j += count
    if (i, j) != (n_ref, n_query):
        raise ValueError(f"sequence alignment failed (CIGAR '{cigar}')")
    return pairs


def kabsch(mobile, target):
    """Rotation R and shift t minimizing |R @ mobile_i + t - target_i| (no reflection)."""
    cm, ct = mobile.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - cm).T @ (target - ct))
    d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, ct - rot @ cm


def iterative_fit(mobile, target, cutoff):
    """matchmaker-style iterative fit; returns R, t, pruned RMSD, pruned count, RMSD of all."""
    idx = np.arange(len(mobile))
    while True:
        rot, shift = kabsch(mobile[idx], target[idx])
        dev = np.linalg.norm(mobile[idx] @ rot.T + shift - target[idx], axis=1)
        n_far = int((dev > cutoff).sum())
        if n_far == 0:
            break
        n_drop = max(1, min(len(idx) // 10, n_far // 2))
        if len(idx) - n_drop < 3:
            break
        idx = idx[np.sort(np.argsort(dev)[: len(idx) - n_drop])]
    dev_all = np.linalg.norm(mobile @ rot.T + shift - target, axis=1)
    return (rot, shift, float(np.sqrt(np.mean(dev ** 2))), len(idx),
            float(np.sqrt(np.mean(dev_all ** 2))))


# ------------------------------------------------------------------------- site check
def keep_atom(res, atom):
    """Apply the hydrogen, water and altloc filters."""
    if atom.is_hydrogen() and not CFG.hydrogens:
        return False
    if not CFG.water and (res.is_water() or res.name in EXTRA_WATER):
        return False
    if atom.has_altloc() and not CFG.all_altlocs:
        return best_site(res, atom.name).altloc == atom.altloc
    return True


def is_polar(res, atom):
    """N/O atoms, plus H atoms whose nearest heavy atom (<1.3 A, same residue) is N/O."""
    el = element(atom)
    if el in ("N", "O"):
        return True
    if el != "H":
        return False
    p = np.array(xyz(atom))
    best_d, best_el = 1.3, None
    for other in res:
        if not other.is_hydrogen():
            dist = float(np.linalg.norm(np.array(xyz(other)) - p))
            if dist < best_d:
                best_d, best_el = dist, element(other)
    return best_el in ("N", "O")


def occupies(dist, res, atom):
    """dist: distances from this atom to every SO4 atom."""
    if CFG.mode == "distance":
        return dist.min() <= CFG.cutoff
    overlap = vdw_radius(atom) + REF.site_radii - dist
    if is_polar(res, atom):                        # possible H-bond partner of an SO4 O
        overlap = overlap - CFG.hbond * REF.site_is_o
    return overlap.max() >= CFG.overlap


def atom_label(chain, res, atom):
    icode = res.seqid.icode.replace("\x00", "").strip()
    alt = f".{atom.altloc}" if CFG.all_altlocs and atom.has_altloc() else ""
    return f"/{chain.name} {res.name} {res.seqid.num}{icode} {atom.name}{alt}"


def symmetry_hits(st, model, site_q):
    """Hits from crystal-symmetry mates; skips the deposited copy (symmetry code 1_555)."""
    if not st.cell.is_crystal():
        return []
    radius = CFG.cutoff if CFG.mode == "distance" else 4.5
    ns = gemmi.NeighborSearch(model, st.cell, max(radius, 5.0)).populate(
        include_h=CFG.hydrogens)
    found = {}
    for k, p in enumerate(site_q):
        pos = gemmi.Position(float(p[0]), float(p[1]), float(p[2]))
        for mark in ns.find_atoms(pos, "\0", radius=radius):
            cra = mark.to_cra(model)
            image = st.cell.find_nearest_pbc_image(pos, cra.atom.pos, mark.image_idx)
            code = image.symmetry_code()
            if code == "1_555":
                continue
            key = (atom_label(cra.chain, cra.residue, cra.atom), code)
            if key not in found:
                found[key] = ([cra, np.full(len(site_q), np.inf)]
                              if keep_atom(cra.residue, cra.atom) else None)
            if found[key] is not None:
                found[key][1][k] = min(found[key][1][k], image.dist())
    return [(float(d.min()), label, f" [sym {code}]")
            for (label, code), entry in found.items() if entry is not None
            for cra, d in [entry] if occupies(d, cra.residue, cra.atom)]


def scan_site(st, model, positions, keys, site_q):
    """Labels of query atoms (any chain) that occupy the site, nearest first."""
    center = site_q.mean(axis=0)
    reach = np.linalg.norm(site_q - center, axis=1).max() + max(CFG.cutoff, 5.0)
    hits = []
    for n in np.flatnonzero(np.linalg.norm(positions - center, axis=1) <= reach):
        ci, ri, ai = keys[n]
        chain = model[ci]
        res = chain[ri]
        atom = res[ai]
        if keep_atom(res, atom):
            dist = np.linalg.norm(site_q - positions[n], axis=1)
            if occupies(dist, res, atom):
                hits.append((float(dist.min()), atom_label(chain, res, atom), ""))
    if CFG.symmetry:
        hits += symmetry_hits(st, model, site_q)
    hits.sort(key=lambda h: (round(h[0], 2), h[1]))      # nearest first, ties by label
    return [f"{label} ({d:.2f}){suffix}" for d, label, suffix in hits]


# ------------------------------------------------------------------------ per-process
def init_worker(cfg, ref):
    global CFG, REF, SCORING
    CFG, REF = cfg, ref
    try:
        SCORING = gemmi.AlignmentScoring("b")            # gemmi >= 0.6: BLOSUM-62
    except TypeError:
        SCORING = gemmi.prepare_blosum62_scoring()       # gemmi 0.5
    SCORING.gapo = -cfg.gap_open                         # gemmi charges gapo + k*gape
    SCORING.gape = -cfg.gap_extend                       # for a gap of k residues


def align_chain(names, ca):
    result = gemmi.align_string_sequences(REF.names, names, [], SCORING)
    pairs = aligned_pairs(result.cigar_str(), len(REF.names), len(names))
    ok = np.isfinite(ca).all(axis=1)
    return result.score, [(i, j) for i, j in pairs if REF.ca_ok[i] and ok[j]]


def scan_model(st, model, label):
    chains = []
    for chain in model:
        names, ca = polymer_ca(chain)
        if np.isfinite(ca).all(axis=1).sum() >= 3:
            chains.append((chain.name, names, ca))
    if not chains:
        raise ValueError("no protein chain with >= 3 CA atoms")

    positions, keys = [], []
    for ci, chain in enumerate(model):
        for ri, res in enumerate(chain):
            for ai, atom in enumerate(res):
                positions.append(xyz(atom))
                keys.append((ci, ri, ai))
    positions = np.array(positions, float).reshape(-1, 3)

    aligned = []
    for name, names, ca in chains:
        try:
            aligned.append((name, ca) + align_chain(names, ca))
        except ValueError as err:
            aligned.append((name, ca, None, err))
    if not CFG.perchain:                   # pairing bs: best-scoring chain only
        ok = [a for a in aligned if a[2] is not None]
        aligned = [max(ok, key=lambda a: a[2])] if ok else aligned[:1]

    rows = []
    for name, ca, score, pairs in aligned:
        row_label = f"{label} /{name}" if CFG.perchain else label
        try:
            if score is None:
                raise pairs
            if len(pairs) < 3:
                raise ValueError(f"only {len(pairs)} aligned CA pairs")
            ref_i, q_j = np.array(pairs).T
            rot, shift, rmsd_pruned, n_pruned, rmsd_all = iterative_fit(
                ca[q_j], REF.ca[ref_i], CFG.fit_cutoff)
            site_q = (REF.site_xyz - shift) @ rot     # reference frame -> query frame
            row = [row_label, "; ".join(scan_site(st, model, positions, keys, site_q))]
            qc = [name, f"{rmsd_pruned:.2f}", str(n_pruned), f"{rmsd_all:.2f}"]
        except Exception as err:                       # record the failure, keep going
            row, qc = [row_label, f"ERROR: {err}"], [""] * len(QC_HEADER)
        rows.append(row + qc if CFG.qc else row)
    return rows


def scan_file(task):
    path, rel = task
    try:
        st = gemmi.read_structure(path)
        st.setup_entities()
    except Exception as err:
        return [[rel, f"ERROR: {err}"]]
    n_models = len(st)
    if n_models == 0:
        return [[rel, "ERROR: no models"]]
    rows = []
    for k in range(n_models):
        label = rel if n_models == 1 else f"{rel} [{k + 1}]"
        try:
            rows += scan_model(st, st[k], label)
        except Exception as err:
            rows.append([label, f"ERROR: {err}"])
    return rows


# ---------------------------------------------------------------------------- driver
def load_reference(cfg):
    st = gemmi.read_structure(cfg.ref)
    st.setup_entities()
    chains = [ch for ch in st[0] if ch.name == cfg.chain]
    if not chains:
        sys.exit(f"The reference has no chain {cfg.chain}.")
    names, ca = polymer_ca(chains[0])
    if np.isfinite(ca).all(axis=1).sum() < 3:
        sys.exit(f"Reference chain {cfg.chain} has fewer than 3 CA atoms.")
    site = [res for ch in chains for res in ch if res.seqid.num == cfg.resnum]
    if not site:
        sys.exit(f"The reference has no residue {cfg.chain}:{cfg.resnum}.")
    if site[0].name != "SO4":
        print(f"warning: {cfg.chain}:{cfg.resnum} is {site[0].name}, not SO4",
              file=sys.stderr)
    atoms = {}
    for atom in site[0]:                    # one site per atom name, highest occupancy
        if atom.name not in atoms or atom.occ > atoms[atom.name].occ:
            atoms[atom.name] = atom
    atoms = list(atoms.values())
    return SimpleNamespace(
        names=names, ca=ca, ca_ok=np.isfinite(ca).all(axis=1),
        site_xyz=np.array([xyz(a) for a in atoms], float),
        site_radii=np.array([vdw_radius(a) for a in atoms], float),
        site_is_o=np.array([element(a) == "O" for a in atoms]))


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Scan structures for atoms that occupy a reference SO4 site.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("ref", help="reference structure (model #1 in the ChimeraX version)")
    p.add_argument("query_dir", help="directory to search recursively for structures")
    p.add_argument("-o", "--out", help="CSV path [default: <query_dir>/so4_site_hits_gemmi.csv]")
    p.add_argument("--chain", default="A", help="reference chain for superposition and site")
    p.add_argument("--resnum", type=int, default=1002, help="reference site residue number")
    p.add_argument("--mode", choices=("distance", "overlap"), default="distance")
    p.add_argument("--cutoff", type=float, default=2.0,
                   help="distance mode: max center-center distance to any SO4 atom (A)")
    p.add_argument("--overlap", type=float, default=0.6,
                   help="overlap mode: min vdW overlap (A); ChimeraX Clashes default")
    p.add_argument("--hbond", type=float, default=0.4,
                   help="overlap mode: allowance for N/O/polar-H vs SO4 oxygen (A)")
    p.add_argument("--hydrogens", action="store_true", help="count H atoms")
    p.add_argument("--no-water", dest="water", action="store_false", help="ignore waters")
    p.add_argument("--perchain", action="store_true",
                   help="superimpose every protein chain separately (one row per chain)")
    p.add_argument("--qc", action="store_true", help="append alignment QC columns")
    p.add_argument("--symmetry", action="store_true",
                   help="also report crystal-symmetry mates in the site (crystal files only)")
    p.add_argument("--all-altlocs", action="store_true",
                   help="check every altloc (default: highest-occupancy altloc only)")
    p.add_argument("--fit-cutoff", type=float, default=2.0, help="pruning cutoff of the fit (A)")
    p.add_argument("--gap-open", type=int, default=12, help="alignment gap opening penalty")
    p.add_argument("--gap-extend", type=int, default=1, help="alignment gap extension penalty")
    p.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1,
                   help="worker processes")
    p.add_argument("--limit", type=int, default=0,
                   help="process only the first N files (0 = all), e.g. for a pilot run")
    args = p.parse_args(argv)
    if not os.path.isdir(args.query_dir):
        p.error(f"not a directory: {args.query_dir}")
    args.query_dir = os.path.abspath(args.query_dir)
    args.out = os.path.abspath(args.out or os.path.join(args.query_dir,
                                                        "so4_site_hits_gemmi.csv"))
    return args


def write_rows(results, writer, fh, header, n_files, start):
    n_rows = n_hits = 0
    for n, rows in enumerate(results, 1):
        for row in rows:
            writer.writerow(row + [""] * (len(header) - len(row)))
            n_rows += 1
            if row[1] and not row[1].startswith("ERROR"):
                n_hits += 1
        if n % 200 == 0 or n == n_files:
            fh.flush()                      # partial results survive an interrupted run
            rate = n / max(time.time() - start, 1e-9)
            print(f"{n}/{n_files} files ({rate:.1f} files/s)", file=sys.stderr)
    return n_rows, n_hits


def main(argv=None):
    cfg = parse_args(argv)
    ref = load_reference(cfg)
    files = find_files(cfg.query_dir)
    if cfg.limit > 0:
        files = files[: cfg.limit]
    if not files:
        sys.exit(f"No files ending in {', '.join(EXTENSIONS)} under {cfg.query_dir}")
    tasks = [(path, os.path.relpath(path, cfg.query_dir)) for path in files]
    header = ["query", f"atoms_near_#1/{cfg.chain}:{cfg.resnum}"]
    if cfg.qc:
        header += QC_HEADER
    start = time.time()
    with open(cfg.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        if cfg.jobs > 1:
            with mp.Pool(cfg.jobs, initializer=init_worker, initargs=(cfg, ref)) as pool:
                n_rows, n_hits = write_rows(pool.imap(scan_file, tasks, chunksize=4),
                                            writer, fh, header, len(tasks), start)
        else:
            init_worker(cfg, ref)
            n_rows, n_hits = write_rows(map(scan_file, tasks), writer, fh, header,
                                        len(tasks), start)
    print(f"done: {len(tasks)} files, {n_rows} rows, {n_hits} with atoms in the site, "
          f"{time.time() - start:.1f} s -> {cfg.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
