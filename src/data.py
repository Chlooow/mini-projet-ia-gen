import argparse
import csv
import hashlib
import random
from collections import Counter
from pathlib import Path

SEED = 42
# (train, val) ; le reste va dans test. Peu de défauts en train : c'est le cas industriel visé.
RATIOS = {"good": (0.6, 0.2), "defect": (0.3, 0.2)}
FIELDS = ["path", "label", "defect", "split", "source", "mask"]

def list_images(root: Path) -> dict[str, list[Path]]:
    """Regroupe les images par type ('good', 'broken_large'...), dossiers officiels confondus."""
    groups: dict[str, list[Path]] = {}
    for path in sorted(root.glob("t*/*/*.png"), key=lambda p: p.as_posix()):
        if path.parts[-3] in ("train", "test"):
            groups.setdefault(path.parent.name, []).append(path)
    if "good" not in groups or len(groups) < 2:
        raise FileNotFoundError(f"Images conformes ou défauts introuvables dans {root}")
    return groups

def build_split(root: Path, seed: int = SEED) -> list[dict]:
    rows, seen = [], {}
    for defect, paths in sorted(list_images(root).items()):
        kind = "good" if defect == "good" else "defect"
        # Les copies exactes sont écartées : réparties sur deux splits, elles fuiraient.
        unique = []
        for path in paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                print(f"Doublon ignoré : {path} = {seen[digest]}")
            else:
                seen[digest] = path
                unique.append(path)
        random.Random(f"{seed}-{defect}").shuffle(unique)
        n_train, n_val = (round(r * len(unique)) for r in RATIOS[kind])
        for i, path in enumerate(unique):
            mask = root / "ground_truth" / defect / f"{path.stem}_mask.png"
            rows.append({
                "path": path.as_posix(),
                "label": int(kind == "defect"),
                "defect": defect,
                "split": "train" if i < n_train else "val" if i < n_train + n_val else "test",
                "source": "real",
                "mask": mask.as_posix() if kind == "defect" and mask.is_file() else "",
            })
    return rows

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force", action="store_true", help="écraser un découpage existant")
    args = parser.parse_args()

    out = Path("results") / f"split_{args.category}.csv"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} existe déjà : découpage figé (--force pour le refaire).")
    rows = build_split(Path("data") / args.category, args.seed)
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for (split, defect), n in sorted(Counter((r["split"], r["defect"]) for r in rows).items()):
        print(f"{split:6}{defect:20}{n}")
    print(f"-> {out}")

if __name__ == "__main__":
    main()
