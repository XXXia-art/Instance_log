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
        description="Incrementally evaluate completed retain concepts and append metrics."
    )
    parser.add_argument(
        "--step-root",
        type=Path,
        required=True,
        help="Path like logs/Alpha_delta/instance/step_100",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("data/instance.csv"),
        help="CSV containing concept ids and names.",
    )
    parser.add_argument("--start-id", type=int, default=221)
    parser.add_argument("--end-id", type=int, default=600)
    parser.add_argument(
        "--edit-subdir",
        type=str,
        default="edit",
        help="Subdir to score and use as input1 for FID.",
    )
    parser.add_argument(
        "--ref-subdir",
        type=str,
        default="original",
        help="Subdir to use as input2 for FID.",
    )
    parser.add_argument(
        "--expected-pngs",
        type=int,
        default=50,
        help="Only concepts with this many PNGs in both dirs are considered complete.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="CLIP score dataloader batch size.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional output csv path. Defaults under step-root.",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Recompute concepts already present in the output CSV.",
    )
    return parser.parse_args()


def count_pngs(path: Path) -> int:
    if not path.is_dir():
        return 0
    return len(list(path.glob("*.png")))


def load_target_concepts(csv_path: Path, start_id: int, end_id: int):
    df = pd.read_csv(csv_path).sort_values("id")
    return (
        df[(df["id"] >= start_id) & (df["id"] <= end_id)]["concept"]
        .dropna()
        .astype(str)
        .tolist()
    )


def main():
    args = parse_args()

    output_csv = args.output_csv
    if output_csv is None:
        output_csv = (
            args.step_root
            / f"retain_partial_metrics_{args.edit_subdir}_vs_{args.ref_subdir}_{args.start_id}_{args.end_id}.csv"
        )

    concepts = load_target_concepts(args.csv_path, args.start_id, args.end_id)

    existing_df = pd.DataFrame(columns=["concept", "cs", "fid"])
    scored = set()
    if output_csv.exists():
        existing_df = pd.read_csv(output_csv)
        if "concept" in existing_df.columns:
            scored = set(existing_df["concept"].astype(str).tolist())

    complete = []
    partial = []
    missing = []
    pending = []

    for concept in concepts:
        edit_dir = args.step_root / concept / args.edit_subdir
        ref_dir = args.step_root / concept / args.ref_subdir
        n_edit = count_pngs(edit_dir)
        n_ref = count_pngs(ref_dir)

        if n_edit == args.expected_pngs and n_ref == args.expected_pngs:
            complete.append(concept)
            if args.force_recompute or concept not in scored:
                pending.append(concept)
        elif n_edit > 0 or n_ref > 0:
            partial.append((concept, n_edit, n_ref))
        else:
            missing.append(concept)

    print(f"complete_concepts = {len(complete)}")
    print(f"already_scored    = {len(complete) - len(pending)}")
    print(f"pending_scoring   = {len(pending)}")
    print(f"partial_concepts  = {len(partial)}")
    print(f"missing_concepts  = {len(missing)}")
    if partial:
        print(f"partial_examples  = {partial[:10]}")

    new_rows = []
    if pending:
        cs_calculator = CLIP_Score()
        for idx, concept in enumerate(pending, 1):
            edit_dir = args.step_root / concept / args.edit_subdir
            ref_dir = args.step_root / concept / args.ref_subdir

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

            row = {"concept": concept, "cs": cs, "fid": fid}
            new_rows.append(row)
            print(
                f"[{idx:03d}/{len(pending):03d}] {concept} | CS={cs:.6f} | "
                f"FID({args.edit_subdir}_vs_{args.ref_subdir})={fid:.6f}"
            )

    if args.force_recompute:
        merged_df = pd.DataFrame(new_rows, columns=["concept", "cs", "fid"])
    else:
        if new_rows:
            new_df = pd.DataFrame(new_rows, columns=["concept", "cs", "fid"])
            merged_df = pd.concat([existing_df, new_df], ignore_index=True)
        else:
            merged_df = existing_df.copy()

    if not merged_df.empty:
        merged_df = (
            merged_df.drop_duplicates(subset=["concept"], keep="last")
            .sort_values("concept")
            .reset_index(drop=True)
        )
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        merged_df.to_csv(output_csv, index=False)

    print()
    print(f"saved_csv  = {output_csv}")
    print(f"num_scored = {len(merged_df)}")
    if not merged_df.empty:
        print(f"avg_cs     = {merged_df['cs'].mean():.6f}")
        print(f"avg_fid    = {merged_df['fid'].mean():.6f}")


if __name__ == "__main__":
    main()
