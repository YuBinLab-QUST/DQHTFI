#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
preprocess.py (BioAFM-DTA, BRICS + PFAM + fragment-to-atom mapping)

Outputs (datasets/<data>/):
- protein_to_pfam_domains.pkl
- smiles_to_brics.pkl
- smiles_to_brics_atom_map.pkl

Run:
python preprocess.py --data bindingdb --hmm-db pfam/Pfam-A.hmm --threads 32 --evalue 1e-5
python preprocess.py --data kiba  --hmm-db pfam/Pfam-A.hmm --threads 32 --evalue 1e-5
"""

from __future__ import annotations

import os
import argparse
import pickle
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Any, Tuple
from collections import deque

import pandas as pd
from tqdm import tqdm


def _save_pickle(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _load_csv(dataset: str) -> pd.DataFrame:
    path = os.path.join("datasets", dataset, f"{dataset}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path)
    for c in ["SMILES", "Protein", "Y"]:
        if c not in df.columns:
            raise ValueError(f"{path} must contain columns: SMILES, Protein, Y")
    return df


# -----------------------------
# PFAM mapping
# -----------------------------
@dataclass(frozen=True)
class PfamDomain:
    pfam_id: str
    start: int
    end: int
    evalue: float


def write_fasta(proteins: List[str], fasta_path: str) -> Dict[str, str]:
    seq2id = {}
    with open(fasta_path, "w", encoding="utf-8") as f:
        for i, seq in enumerate(proteins):
            sid = f"seq{i}"
            seq2id[seq] = sid
            f.write(f">{sid}\n{seq}\n")
    return seq2id


def run_hmmscan(hmm_db: str, fasta_path: str, domtblout_path: str, threads: int) -> None:
    cmd = ["hmmscan", "--cpu", str(threads), "--domtblout", domtblout_path, hmm_db, fasta_path]
    subprocess.run(cmd, check=True)


def parse_domtblout(domtblout_path: str, id2seq: Dict[str, str], evalue_thr: float) -> Dict[str, List[PfamDomain]]:
    seq2domains: Dict[str, List[PfamDomain]] = {seq: [] for seq in id2seq.values()}
    with open(domtblout_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.strip().split()
            if len(parts) < 23:
                continue
            target_name = parts[0]
            query_name = parts[3]
            dom_evalue = float(parts[12])
            ali_from = int(parts[17])
            ali_to = int(parts[18])
            if dom_evalue > evalue_thr:
                continue
            seq = id2seq.get(query_name, None)
            if seq is None:
                continue
            seq2domains[seq].append(PfamDomain(pfam_id=target_name, start=ali_from, end=ali_to, evalue=dom_evalue))

    out: Dict[str, List[PfamDomain]] = {}
    for seq, doms in seq2domains.items():
        out[seq] = doms if doms else []
    return out


# -----------------------------
# BRICS + atom mapping worker
# -----------------------------
def _canonicalize_fragment_mol(frag_mol) -> Tuple[str, List[int]]:
    """Return canonical fragment SMILES and original atom indices.

    Original atoms are tracked by temporary atom-map numbers. Dummy atoms inserted
    by BRICS have no positive map number and are ignored for pooling.
    """
    from rdkit import Chem

    atom_indices: List[int] = []
    for atom in frag_mol.GetAtoms():
        amap = int(atom.GetAtomMapNum())
        if amap > 0 and atom.GetAtomicNum() > 0:
            atom_indices.append(amap - 1)
        atom.SetAtomMapNum(0)
    frag_smi = Chem.MolToSmiles(frag_mol, canonical=True)
    atom_indices = sorted(set(atom_indices))
    return frag_smi, atom_indices


def _brics_worker(smiles: str) -> Dict[str, Any]:
    from rdkit import Chem
    from rdkit import RDLogger
    from rdkit.Chem import BRICS

    RDLogger.DisableLog("rdApp.*")

    result = {
        "frags": [],
        "frag_atom_map": {},
        "num_atoms": 0,
    }

    if not smiles:
        return result

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return result

    result["num_atoms"] = int(mol.GetNumAtoms())

    try:
        text_frags = []
        for s in BRICS.BRICSDecompose(mol, returnMols=False):
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            text_frags.append(Chem.MolToSmiles(m, canonical=True))
        text_frags = sorted(set(text_frags))

        # Atom-map numbers allow every BRICS fragment to be mapped back to the
        # original full molecular graph. BreakBRICSBonds is used only to recover
        # original atom indices; the saved fragment order still follows text_frags.
        mol_mapped = Chem.Mol(mol)
        for atom in mol_mapped.GetAtoms():
            atom.SetAtomMapNum(atom.GetIdx() + 1)

        broken = BRICS.BreakBRICSBonds(mol_mapped)
        frag_mols = Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=True)

        frag_to_atoms: Dict[str, List[int]] = {}
        for fm in frag_mols:
            frag_smi, atom_indices = _canonicalize_fragment_mol(fm)
            if not frag_smi or not atom_indices:
                continue
            if frag_smi not in frag_to_atoms:
                frag_to_atoms[frag_smi] = []
            # If the same canonical BRICS fragment appears more than once in the
            # same molecule, keep the current unique-fragment behavior and merge
            # the corresponding original atom indices.
            frag_to_atoms[frag_smi].extend(atom_indices)

        frag_to_atoms = {
            frag: sorted(set(atom_ids))
            for frag, atom_ids in frag_to_atoms.items()
            if atom_ids
        }

        result["frags"] = text_frags
        result["frag_atom_map"] = {f: frag_to_atoms.get(f, []) for f in text_frags}
        return result
    except Exception:
        return result


def brics_decompose_with_timeout(
    smiles_list: List[str],
    workers: int,
    timeout_sec: float,
    max_pending: int,
    failed_log_path: str,
) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, List[int]]], Dict[str, int]]:
    import multiprocessing as mp
    ctx = mp.get_context("spawn")

    def start_pool():
        return ctx.Pool(processes=workers, maxtasksperchild=200)

    pool = start_pool()

    smiles_to_frags: Dict[str, List[str]] = {}
    smiles_to_atom_map_raw: Dict[str, Dict[str, List[int]]] = {}
    brics_counter: Dict[str, int] = {}

    todo = deque(smiles_list)
    pending = []
    failed = 0

    os.makedirs(os.path.dirname(failed_log_path) or ".", exist_ok=True)
    flog = open(failed_log_path, "a", encoding="utf-8")

    try:
        pbar = tqdm(total=len(smiles_list), desc="BRICS decompose + atom map", dynamic_ncols=True)
        while todo or pending:
            while todo and len(pending) < max_pending:
                smi = todo.popleft()
                ar = pool.apply_async(_brics_worker, (smi,))
                pending.append((smi, ar))

            smi, ar = pending.pop(0)
            try:
                info = ar.get(timeout=timeout_sec)
                frags = list(info.get("frags", []))
                frag_atom_map = dict(info.get("frag_atom_map", {}))
            except Exception as e:
                failed += 1
                flog.write(f"{smi}\t{type(e).__name__}\n")
                flog.flush()

                # Restart the pool to kill a potential hung worker.
                still = [x[0] for x in pending]
                pending.clear()
                try:
                    pool.terminate()
                    pool.join()
                except Exception:
                    pass
                pool = start_pool()

                for s in reversed(still):
                    todo.appendleft(s)

                frags = []
                frag_atom_map = {}

            smiles_to_frags[smi] = frags
            smiles_to_atom_map_raw[smi] = frag_atom_map
            for f in frags:
                brics_counter[f] = brics_counter.get(f, 0) + 1

            pbar.update(1)
            if failed and failed % 20 == 0:
                pbar.set_postfix({"failed": failed})
        pbar.close()
    finally:
        try:
            pool.close()
            pool.join()
        except Exception:
            pass
        flog.close()

    return smiles_to_frags, smiles_to_atom_map_raw, brics_counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--hmm-db", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--evalue", type=float, default=1e-5)

    ap.add_argument("--max-domains", type=int, default=None)
    ap.add_argument("--m-max", type=int, default=None)

    ap.add_argument("--brics-workers", type=int, default=None)
    ap.add_argument("--brics-timeout", type=float, default=5.0)
    ap.add_argument("--brics-max-pending", type=int, default=256)
    args = ap.parse_args()

    df = _load_csv(args.data)
    data_dir = os.path.join("datasets", args.data)
    os.makedirs(data_dir, exist_ok=True)

    proteins = sorted(set(df["Protein"].astype(str).tolist()))
    fasta_path = os.path.join(data_dir, "proteins.fasta")
    domtblout_path = os.path.join(data_dir, "hmmscan.domtblout")
    seq2id = write_fasta(proteins, fasta_path)
    id2seq = {sid: seq for seq, sid in seq2id.items()}

    print(f"[PFAM] hmmscan proteins={len(proteins)} -> {domtblout_path}")
    run_hmmscan(args.hmm_db, fasta_path, domtblout_path, args.threads)

    seq2domains = parse_domtblout(domtblout_path, id2seq=id2seq, evalue_thr=args.evalue)

    if args.max_domains is not None:
        print("[PFAM] warning: --max-domains is deprecated and ignored; all PFAM domains are saved.")

    out_map: Dict[str, List[Dict[str, Any]]] = {}
    for seq, doms in seq2domains.items():
        doms_sorted = sorted(doms, key=lambda d: (d.evalue, -(d.end - d.start + 1)))
        out_map[seq] = [
            {"pfam_id": d.pfam_id, "start": d.start, "end": d.end, "evalue": d.evalue}
            for d in doms_sorted
        ]

    pfam_map_path = os.path.join(data_dir, "protein_to_pfam_domains.pkl")
    _save_pickle(out_map, pfam_map_path)
    print(f"[PFAM] saved: {pfam_map_path}")

    for tmp_path in (fasta_path, domtblout_path):
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
                print(f"[PFAM] removed temp file: {tmp_path}")
        except OSError as e:
            print(f"[PFAM] warning: failed to remove temp file {tmp_path}: {e}")

    smiles_unique = sorted(set(df["SMILES"].astype(str).tolist()))
    print(f"[BRICS] unique_smiles={len(smiles_unique)}")

    import multiprocessing as mp
    cpu = mp.cpu_count()
    workers = args.brics_workers if args.brics_workers is not None else min(16, max(1, cpu))
    workers = max(1, int(workers))

    failed_log_path = os.path.join(data_dir, "brics_failed_smiles.txt")
    smiles_to_frags, smiles_to_atom_map_raw, brics_counter = brics_decompose_with_timeout(
        smiles_list=smiles_unique,
        workers=workers,
        timeout_sec=float(args.brics_timeout),
        max_pending=int(args.brics_max_pending),
        failed_log_path=failed_log_path,
    )

    try:
        if os.path.exists(failed_log_path):
            os.remove(failed_log_path)
            print(f"[BRICS] removed temp file: {failed_log_path}")
    except OSError as e:
        print(f"[BRICS] warning: failed to remove temp file {failed_log_path}: {e}")

    if args.m_max is not None:
        print("[BRICS] warning: --m-max is deprecated and ignored; all BRICS fragments are saved.")

    smiles_to_topm: Dict[str, List[str]] = {}
    smiles_to_brics_atom_map: Dict[str, List[List[int]]] = {}
    for smi, frags in smiles_to_frags.items():
        frags_sorted = sorted(frags, key=lambda f: (-brics_counter.get(f, 0), f))
        smiles_to_topm[smi] = frags_sorted
        raw_map = smiles_to_atom_map_raw.get(smi, {})
        smiles_to_brics_atom_map[smi] = [list(raw_map.get(f, [])) for f in frags_sorted]

    topm_path = os.path.join(data_dir, "smiles_to_brics.pkl")
    atom_map_path = os.path.join(data_dir, "smiles_to_brics_atom_map.pkl")
    _save_pickle(smiles_to_topm, topm_path)
    _save_pickle(smiles_to_brics_atom_map, atom_map_path)

    print(f"[BRICS] saved: {topm_path}")
    print(f"[BRICS] saved atom map: {atom_map_path}")
    print("[Done] Preprocess complete.")


if __name__ == "__main__":
    main()
