"""Evaluarea contorului pe setul de clipuri adnotate manual (O3, O4, O6).

    python evaluate.py [videos/adnotari.csv]

Fisierul de adnotari are coloanele:  clip,exercitiu,repetari,persoana
  clip       calea clipului, relativa la fisierul de adnotari
  exercitiu  squat, pushup sau curl
  repetari   numarul real de repetari, numarat manual
  persoana   (optional) cine apare in clip, pentru O4
Rezultatul pe fiecare clip se scrie in results/evaluare.csv.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from app import RESULTS


def metrics(rows):
    """rows: [(real, numarat)]. Intoarce (MAE, acuratete %, % clipuri cu eroare <= 1)."""
    errors = [abs(counted - real) for real, counted in rows]
    mae = sum(errors) / len(errors)
    accuracy = 100 * max(0.0, 1 - sum(errors) / max(1, sum(real for real, _ in rows)))
    within_one = 100 * sum(e <= 1 for e in errors) / len(errors)
    return mae, accuracy, within_one


def read_annotations(path):
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        return [{"clip": str(path.parent / row["clip"]), "exercitiu": row["exercitiu"].strip(),
                 "repetari": int(row["repetari"]), "persoana": (row.get("persoana") or "").strip()}
                for row in csv.DictReader(f)]


def evaluate(annotations, count=None):
    """count(clip, exercitiu) -> repetari numarate; implicit ruleaza app.run fara fereastra."""
    if count is None:
        from app import run
        def count(clip, exercise):
            return run(clip, exercise, show=False, save=False, verbose=False)
    results = []
    for a in annotations:
        counted = count(a["clip"], a["exercitiu"])
        results.append({**a, "numarate": counted, "eroare": counted - a["repetari"]})
        print(f"{Path(a['clip']).name:<30}{a['exercitiu']:<8} real {a['repetari']:>3}  numarate {counted:>3}")
    return results


def report(results):
    lines = []
    groups = [("TOTAL", results)]
    for key in ("exercitiu", "persoana"):
        by = defaultdict(list)
        for r in results:
            if r[key]:
                by[r[key]].append(r)
        groups += [(f"{key} = {name}", rows) for name, rows in sorted(by.items())]
    for name, rows in groups:
        mae, accuracy, within_one = metrics([(r["repetari"], r["numarate"]) for r in rows])
        lines.append(f"{name:<28} clipuri {len(rows):>3}  MAE {mae:5.2f}  acuratete {accuracy:5.1f}%  "
                     f"eroare <= 1: {within_one:5.1f}%")
    return lines


def main(path):
    results = evaluate(read_annotations(path))
    if not results:
        raise SystemExit("Fisierul de adnotari este gol.")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "evaluare.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip", "exercitiu", "persoana", "repetari", "numarate", "eroare"])
        writer.writeheader()
        writer.writerows(results)
    print()
    for line in report(results):
        print(line)
    print(f"Detalii in {RESULTS / 'evaluare.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluarea contorului pe clipuri adnotate")
    parser.add_argument("annotations", nargs="?", default="videos/adnotari.csv")
    main(parser.parse_args().annotations)
