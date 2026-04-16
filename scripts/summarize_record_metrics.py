#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize CS/FID from record_metrics.txt files.")
    parser.add_argument("--root-path", type=Path, required=True)
    parser.add_argument("--contents", type=str, default=None, help="Semicolon-separated contents to keep.")
    parser.add_argument("--sub-root", type=str, default="edit")
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser.parse_args()


def find_root_paths(root_dir: Path, sub_root: str):
    out = set()
    for dirpath, dirnames, _ in __import__("os").walk(root_dir):
        if sub_root in dirnames:
            out.add(str(Path(dirpath).parent.resolve()))
    return sorted(Path(x) for x in out)


def parse_metrics_file(path: Path):
    metrics = {}
    if not path.exists():
      return metrics

    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if ": CS is " not in line or ", FID is " not in line:
            continue
        prefix, suffix = line.split(": CS is ", 1)
        cs_str, fid_str = suffix.split(", FID is ", 1)
        if " | FID=" not in prefix:
            continue
        content = prefix.split(" | FID=", 1)[0].replace("[NULL] ", "").strip()
        try:
            metrics[content] = {
                "cs": float(cs_str.strip()),
                "fid": float(fid_str.strip()),
            }
        except ValueError:
            continue
    return metrics


def split_contents_arg(raw_text: str):
    return [item.strip() for item in raw_text.split(";") if item.strip()]


def main():
    args = parse_args()

    contents = None
    if args.contents:
        contents = split_contents_arg(args.contents)

    root_paths = find_root_paths(args.root_path, args.sub_root)
    rows = []

    for root_path in root_paths:
        metrics_path = root_path / "record_metrics.txt"
        metrics = parse_metrics_file(metrics_path)
        if contents is not None:
            selected = {k: v for k, v in metrics.items() if k in contents}
        else:
            selected = metrics

        if not selected:
            continue

        df = pd.DataFrame(
            [{"content": k, "cs": v["cs"], "fid": v["fid"]} for k, v in selected.items()]
        ).sort_values("content")
        step_name = root_path.name
        method_name = root_path.parents[1].name if len(root_path.parents) > 1 else ""

        rows.append(
            {
                "method": method_name,
                "step": step_name,
                "root_path": str(root_path),
                "num_metrics": len(df),
                "avg_cs": df["cs"].mean(),
                "avg_fid": df["fid"].mean(),
            }
        )

    out_df = pd.DataFrame(rows).sort_values(["method", "step"]) if rows else pd.DataFrame(
        columns=["method", "step", "root_path", "num_metrics", "avg_cs", "avg_fid"]
    )

    if args.output_csv is None:
        output_csv = args.root_path / "summary_metrics.csv"
    else:
        output_csv = args.output_csv
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    if out_df.empty:
        print(f"[INFO] no metrics found under {args.root_path}")
        print(f"[INFO] saved empty summary to {output_csv}")
        return

    print(out_df.to_string(index=False))
    print()
    print(f"[INFO] saved summary to {output_csv}")


if __name__ == "__main__":
    main()
