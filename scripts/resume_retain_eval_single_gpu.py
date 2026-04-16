#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch_fidelity
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clip_score_cal import CLIP_Score, Generate_Dataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Resume retain evaluation on a single GPU and append results incrementally."
    )
    parser.add_argument("--step-root", type=Path, required=True)
    parser.add_argument("--csv-path", type=Path, default=Path("data/instance.csv"))
    parser.add_argument("--start-id", type=int, default=221)
    parser.add_argument("--end-id", type=int, default=600)
    parser.add_argument("--expected-pngs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--edit-subdir", type=str, default="edit")
    parser.add_argument("--ref-subdir", type=str, default="original")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--record-path", type=Path, required=True)
    parser.add_argument("--error-log", type=Path, required=True)
    return parser.parse_args()


def count_pngs(path: Path) -> int:
    if not path.is_dir():
        return 0
    return len(list(path.glob("*.png")))


def normalize_name(name: str) -> str:
    return str(name).strip()


def load_target_concepts(csv_path: Path, start_id: int, end_id: int):
    df = pd.read_csv(csv_path).sort_values("id")
    return [
        normalize_name(x)
        for x in df[(df["id"] >= start_id) & (df["id"] <= end_id)]["concept"]
        .dropna()
        .tolist()
    ]


def load_existing_rows(paths):
    merged = {}
    for path in paths:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "concept" not in df.columns:
            continue
        for _, row in df.iterrows():
            concept = normalize_name(row["concept"])
            merged[concept] = {
                "concept": concept,
                "cs": float(row["cs"]),
                "fid": float(row["fid"]),
            }
    return merged


def load_existing_record_concepts(record_path: Path):
    concepts = set()
    if not record_path.exists():
        return concepts

    for line in record_path.read_text(encoding="utf-8").splitlines():
        if " | FID=" not in line or "CS is " not in line or "FID is " not in line:
            continue
        concept = normalize_name(line.split(" | FID=", 1)[0])
        if concept:
            concepts.add(concept)
    return concepts


def append_record_line(record_path: Path, concept: str, cs: float, fid: float):
    line = f"{concept} | FID={concept} | CS={concept}: CS is {cs}, FID is {fid} \n"
    with record_path.open("a", encoding="utf-8") as handle:
        handle.write(line)


def append_error(error_log: Path, message: str):
    error_log.parent.mkdir(parents=True, exist_ok=True)
    with error_log.open("a", encoding="utf-8") as handle:
        handle.write(message.rstrip() + "\n")


def main():
    args = parse_args()

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.record_path.parent.mkdir(parents=True, exist_ok=True)
    args.error_log.parent.mkdir(parents=True, exist_ok=True)

    concepts = load_target_concepts(args.csv_path, args.start_id, args.end_id)
    existing_rows = load_existing_rows([args.output_csv])
    recorded_concepts = load_existing_record_concepts(args.record_path)

    complete = []
    missing = []
    partial = []
    for concept in concepts:
        edit_dir = args.step_root / concept / args.edit_subdir
        ref_dir = args.step_root / concept / args.ref_subdir
        n_edit = count_pngs(edit_dir)
        n_ref = count_pngs(ref_dir)
        if n_edit == args.expected_pngs and n_ref == args.expected_pngs:
            complete.append(concept)
        elif n_edit > 0 or n_ref > 0:
            partial.append((concept, n_edit, n_ref))
        else:
            missing.append(concept)

    pending = [concept for concept in complete if concept not in existing_rows]

    print(f"complete_concepts = {len(complete)}", flush=True)
    print(f"already_scored    = {len(complete) - len(pending)}", flush=True)
    print(f"pending_scoring   = {len(pending)}", flush=True)
    print(f"partial_concepts  = {len(partial)}", flush=True)
    print(f"missing_concepts  = {len(missing)}", flush=True)
    if partial:
        print(f"partial_examples  = {partial[:10]}", flush=True)
    if missing:
        print(f"missing_examples  = {missing[:10]}", flush=True)

    if not pending:
        final_df = pd.DataFrame(existing_rows.values()).sort_values("concept").reset_index(drop=True)
        final_df.to_csv(args.output_csv, index=False)
        print("No pending concepts.", flush=True)
        print(f"saved_csv  = {args.output_csv}", flush=True)
        print(f"num_scored = {len(final_df)}", flush=True)
        if not final_df.empty:
            print(f"avg_cs     = {final_df['cs'].mean():.6f}", flush=True)
            print(f"avg_fid    = {final_df['fid'].mean():.6f}", flush=True)
        return

    cs_calculator = CLIP_Score()
    for idx, concept in enumerate(pending, 1):
        edit_dir = args.step_root / concept / args.edit_subdir
        ref_dir = args.step_root / concept / args.ref_subdir
        try:
            dataset = Generate_Dataset(str(args.step_root), concept, args.edit_subdir)
            dataloader = DataLoader(dataset, batch_size=args.batch_size)
            cs = cs_calculator(dataloader) * 100.0
            fid = torch_fidelity.calculate_metrics(
                input1=str(edit_dir),
                input2=str(ref_dir),
                cuda=True,
                fid=True,
                verbose=False,
            )["frechet_inception_distance"]
            existing_rows[concept] = {"concept": concept, "cs": float(cs), "fid": float(fid)}

            current_df = (
                pd.DataFrame(existing_rows.values())
                .sort_values("concept")
                .reset_index(drop=True)
            )
            current_df.to_csv(args.output_csv, index=False)

            if concept not in recorded_concepts:
                append_record_line(args.record_path, concept, cs, fid)
                recorded_concepts.add(concept)

            print(
                f"[{idx:03d}/{len(pending):03d}] {concept} | CS={cs:.6f} | "
                f"FID({args.edit_subdir}_vs_{args.ref_subdir})={fid:.6f} | "
                f"running_avg_cs={current_df['cs'].mean():.6f} | "
                f"running_avg_fid={current_df['fid'].mean():.6f}",
                flush=True,
            )
        except Exception as exc:
            message = f"[ERROR] {concept}: {exc}"
            append_error(args.error_log, message)
            print(message, file=sys.stderr, flush=True)

    final_df = pd.DataFrame(existing_rows.values()).sort_values("concept").reset_index(drop=True)
    final_df.to_csv(args.output_csv, index=False)
    print()
    print(f"saved_csv  = {args.output_csv}", flush=True)
    print(f"num_scored = {len(final_df)}", flush=True)
    if not final_df.empty:
        print(f"avg_cs     = {final_df['cs'].mean():.6f}", flush=True)
        print(f"avg_fid    = {final_df['fid'].mean():.6f}", flush=True)


if __name__ == "__main__":
    main()
