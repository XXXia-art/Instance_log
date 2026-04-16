import pandas as pd
from pathlib import Path

# ========= 1. 改这里 =========
csv_path = "data/instance.csv"

# 你要检查的输出目录
target_dir = "logs/Alpha_delta/instance/step_100"

# 扫描方式：
# "dirs"  = target_dir 下每个一级子目录是一个 concept
# "files" = target_dir 下文件名里包含 concept
scan_mode = "dirs"

# retain 集范围
start_id = 201
end_id = 600

# 输出缺失名单
save_missing_path = "missing_retain_201_600.txt"
# ============================


def normalize_name(name: str) -> str:
    return str(name).strip()


def load_expected_concepts(csv_path: str, start_id: int, end_id: int):
    df = pd.read_csv(csv_path)

    if "id" not in df.columns or "concept" not in df.columns:
        raise ValueError(f"{csv_path} 必须包含 'id' 和 'concept' 两列")

    df = df.sort_values("id")
    df = df[(df["id"] >= start_id) & (df["id"] <= end_id)]

    concepts = [normalize_name(x) for x in df["concept"].dropna().tolist()]
    return concepts


def scan_existing_concepts_from_dirs(root_dir: str):
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"目录不存在: {root_dir}")

    concepts = []
    for p in root.iterdir():
        if p.is_dir():
            concepts.append(normalize_name(p.name))
    return concepts


def scan_existing_concepts_from_files(root_dir: str):
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"目录不存在: {root_dir}")

    valid_suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".txt", ".json"}
    concepts = set()

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in valid_suffixes:
            continue

        stem = p.stem.strip()

        parts = stem.split("_")
        if len(parts) >= 2 and parts[-1].isdigit():
            stem = "_".join(parts[:-1]).strip()

        concepts.add(normalize_name(stem))

    return sorted(concepts)


def main():
    expected = load_expected_concepts(csv_path, start_id, end_id)
    expected_set = set(expected)

    if scan_mode == "dirs":
        existing = scan_existing_concepts_from_dirs(target_dir)
    elif scan_mode == "files":
        existing = scan_existing_concepts_from_files(target_dir)
    else:
        raise ValueError("scan_mode 只能是 'dirs' 或 'files'")

    existing_set = set(existing)

    missing = sorted(expected_set - existing_set)
    extra = sorted(existing_set - expected_set)

    print("=" * 80)
    print(f"[INFO] csv_path      : {csv_path}")
    print(f"[INFO] target_dir    : {target_dir}")
    print(f"[INFO] id range      : {start_id} ~ {end_id}")
    print(f"[INFO] expected num  : {len(expected_set)}")
    print(f"[INFO] existing num  : {len(existing_set)}")
    print(f"[INFO] missing num   : {len(missing)}")
    print(f"[INFO] extra num     : {len(extra)}")
    print("=" * 80)

    print("\n[Missing concepts]")
    if missing:
        for x in missing:
            print(x)
    else:
        print("None")

    print("\n[Extra concepts]")
    if extra:
        for x in extra:
            print(x)
    else:
        print("None")

    with open(save_missing_path, "w", encoding="utf-8") as f:
        for x in missing:
            f.write(x + "\n")

    print(f"\n[Saved] missing list -> {save_missing_path}")


if __name__ == "__main__":
    main()