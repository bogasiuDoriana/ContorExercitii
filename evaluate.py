"""Evaluarea contorului pe clipurile adnotate (obiectivele O3, O4 si O6).

    python evaluate.py --template          creeaza videos/adnotari.csv cu toate clipurile din videos/
    python evaluate.py                     ruleaza contorul pe fiecare clip adnotat si calculeaza metricile
    python evaluate.py -e flotari          doar clipurile cu flotari

Fisierul de adnotari are coloanele clip, exercitiu, repetari si persoana:

    clip,exercitiu,repetari,persoana
    squat_web.mp4,genuflexiuni,2,A
    flotari_01.mp4,flotari,10,B
    flexii_01.mp4,flexii,12,B

clip = numele fisierului din videos/, repetari = numarul real, numarat manual,
exercitiu = genuflexiuni / flotari / flexii (gol = genuflexiuni), persoana = optional.
Se poate edita si din Excel; separatorul poate fi "," sau ";".
"""
import argparse
import csv
from pathlib import Path

from app import SMOOTH_WINDOW, add_threshold_arguments, check_thresholds, run
from exercises import DEFAULT, EXERCISES

ROOT = Path(__file__).parent
VIDEOS = ROOT / "videos"
ANNOTATIONS = VIDEOS / "adnotari.csv"
OUTPUT = ROOT / "results" / "evaluare.csv"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
HEADER = ["clip", "exercitiu", "repetari", "persoana"]

# Tintele din documentatie
TARGET_MAE = 1.0  # O3: eroare absoluta medie <= 1 repetare
TARGET_ACCURACY = 90.0  # O3: acuratete >= 90%
TARGET_CLIPS = 30  # O6: minimum 30 de clipuri adnotate


def _read_rows(path):
    """Citeste CSV-ul cu separator "," sau ";" (Excel).

    Intoarce (separator, capul de tabel original, randuri cu chei normalizate).
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        lines = f.read().splitlines()
    if not lines or not lines[0].strip():
        return ",", [], []
    delimiter = ";" if lines[0].count(";") > lines[0].count(",") else ","
    header = next(csv.reader(lines[:1], delimiter=delimiter))
    rows = [{(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            for row in csv.DictReader(lines, delimiter=delimiter)]
    return delimiter, header, rows


def read_annotations(path):
    """Intoarce lista de dictionare {clip, exercitiu, repetari, persoana}; randurile fara repetari se sar."""
    rows = []
    for line, row in enumerate(_read_rows(path)[2], start=2):
        if not row.get("clip") or not row.get("repetari"):
            continue
        try:
            reps = int(row["repetari"])
        except ValueError:
            raise SystemExit(f"{path}, randul {line}: 'repetari' trebuie sa fie un numar intreg, nu {row['repetari']!r}")
        if reps < 0:
            raise SystemExit(f"{path}, randul {line}: 'repetari' nu poate fi negativ")
        exercise = row.get("exercitiu", "").lower() or DEFAULT
        if exercise not in EXERCISES:
            raise SystemExit(f"{path}, randul {line}: exercitiul {exercise!r} nu exista; "
                             f"variante: {', '.join(EXERCISES)}")
        rows.append({"clip": row["clip"], "exercitiu": exercise, "repetari": reps,
                     "persoana": row.get("persoana", "")})
    return rows


def metrics(pairs):
    """Metrici pentru perechi (real, numarat).

    mae         eroarea absoluta medie, in repetari per clip
    accuracy    1 - suma erorilor absolute / suma repetarilor reale, in procente
    exact       procentul clipurilor numarate exact
    within_one  procentul clipurilor cu cel mult 1 repetare diferenta (criteriul O4)
    """
    if not pairs:
        raise ValueError("nu exista clipuri de evaluat")
    errors = [abs(counted - real) for real, counted in pairs]
    total_real = sum(real for real, _ in pairs)
    accuracy = 100.0 * (1 - sum(errors) / total_real) if total_real else (100.0 if sum(errors) == 0 else 0.0)
    return {
        "clips": len(pairs),
        "mae": sum(errors) / len(pairs),
        "accuracy": max(accuracy, 0.0),
        "exact": 100.0 * sum(e == 0 for e in errors) / len(pairs),
        "within_one": 100.0 * sum(e <= 1 for e in errors) / len(pairs),
    }


def write_template(path, videos):
    """Adauga in fisierul de adnotari clipurile din videos/ care lipsesc, cu celelalte coloane necompletate."""
    delimiter, header, rows = _read_rows(path) if path.exists() else (",", [], [])
    known = {row.get("clip", "") for row in rows}
    new = sorted(p.name for p in videos.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS and p.name not in known)
    write_header = not header
    if write_header:
        header = HEADER
    clip_column = next((h for h in header if h.strip().lower() == "clip"), None)
    if clip_column is None:
        raise SystemExit(f"{path} nu are coloana 'clip'.")
    needs_newline = False
    if not write_header:
        with open(path, "rb") as f:  # ca randurile noi sa nu se lipeasca de ultimul rand existent
            f.seek(-1, 2)
            needs_newline = f.read(1) not in b"\r\n"
    with open(path, "w" if write_header else "a", newline="", encoding="utf-8") as f:
        if needs_newline:
            f.write("\r\n")
        writer = csv.DictWriter(f, fieldnames=header, delimiter=delimiter, restval="")
        if write_header:
            writer.writeheader()
        for name in new:
            writer.writerow({clip_column: name})
    return new


def evaluate(rows, videos, down=None, up=None, smooth=SMOOTH_WINDOW):
    """Ruleaza contorul pe fiecare clip; intoarce randurile cu 'numarat' si 'eroare' completate."""
    results = []
    for i, row in enumerate(rows, start=1):
        row = {"exercitiu": DEFAULT, **row}
        path = videos / row["clip"]
        print(f"[{i}/{len(rows)}] {row['clip']} ({row['exercitiu']}) ... ", end="", flush=True)
        try:
            counted = run(path, show=False, exercise=row["exercitiu"], down=down, up=up, smooth=smooth, verbose=False)
        except SystemExit as error:  # clip lipsa sau care nu se poate citi
            print(f"EROARE: {error}")
            results.append({**row, "numarat": None, "eroare": None, "problema": str(error)})
            continue
        diff = counted - row["repetari"]
        print(f"real {row['repetari']}, numarat {counted}" + ("" if diff == 0 else f"  ({diff:+d})"))
        results.append({**row, "numarat": counted, "eroare": diff, "problema": ""})
    return results


def _summary(done, ok):
    m = metrics([(r["repetari"], r["numarat"]) for r in done])
    print(f"  Clipuri evaluate:        {m['clips']}")
    print(f"  Eroare absoluta medie:   {m['mae']:.2f} repetari   [{ok(m['mae'] <= TARGET_MAE)}: tinta <= {TARGET_MAE:g}]")
    print(f"  Acuratete:               {m['accuracy']:.1f}%   [{ok(m['accuracy'] >= TARGET_ACCURACY)}: tinta >= {TARGET_ACCURACY:g}%]")
    print(f"  Clipuri exacte:          {m['exact']:.1f}%")
    print(f"  Clipuri cu eroare <= 1:  {m['within_one']:.1f}%")
    return m


def report(results, down=None, up=None, smooth=SMOOTH_WINDOW):
    done = [r for r in results if r["numarat"] is not None]
    print()
    if len(done) < len(results):
        print(f"{len(results) - len(done)} din {len(results)} clipuri nu au putut fi citite (vezi EROARE mai sus).")
    if not done:
        print("Niciun clip nu a putut fi evaluat.")
        return
    ok = lambda passed: "OK" if passed else "NU"

    used = [key for key in EXERCISES if any(r["exercitiu"] == key for r in done)]
    for key in used:
        exercise = EXERCISES[key]
        low = exercise.down if down is None else down
        high = exercise.up if up is None else up
        print(f"{exercise.name} (praguri: jos <= {low:g}, sus >= {high:g} grade; netezire pe {smooth} cadre)")
        _summary([r for r in done if r["exercitiu"] == key], ok)
    if len(used) > 1:
        print("Toate exercitiile")
        m = _summary(done, ok)
    else:
        m = metrics([(r["repetari"], r["numarat"]) for r in done])
    if m["clips"] < TARGET_CLIPS:
        print(f"Atentie: O6 cere cel putin {TARGET_CLIPS} de clipuri adnotate, acum sunt {m['clips']}.")

    people = sorted({r["persoana"] for r in done if r["persoana"]})
    if people:
        print("\nPe persoane (O4: cel mult 1 repetare diferenta pe fiecare clip):")
        for person in people:
            pm = metrics([(r["repetari"], r["numarat"]) for r in done if r["persoana"] == person])
            print(f"  {person}: {pm['clips']} clipuri, MAE {pm['mae']:.2f}, "
                  f"eroare <= 1 pe {pm['within_one']:.0f}% din clipuri [{ok(pm['within_one'] == 100)}]")


def save(results, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "exercitiu", "persoana", "real", "numarat", "eroare", "problema"])
        for r in results:
            writer.writerow([r["clip"], r.get("exercitiu", DEFAULT), r["persoana"], r["repetari"],
                             "" if r["numarat"] is None else r["numarat"],
                             "" if r["eroare"] is None else r["eroare"], r["problema"]])


def main():
    parser = argparse.ArgumentParser(description="Evaluarea contorului pe clipurile adnotate")
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS, help=f"fisierul de adnotari (implicit {ANNOTATIONS.relative_to(ROOT)})")
    parser.add_argument("--template", action="store_true", help="adauga in fisierul de adnotari clipurile noi din videos/ si iese")
    parser.add_argument("-e", "--exercise", choices=EXERCISES, help="evalueaza doar clipurile acestui exercitiu")
    add_threshold_arguments(parser)
    args = parser.parse_args()
    if (args.down is not None or args.up is not None) and args.exercise is None:
        parser.error("--down/--up schimba pragurile unui singur exercitiu; alege-l cu --exercise")
    check_thresholds(parser, args, args.exercise or DEFAULT)
    videos = args.annotations.parent

    if args.template:
        if not videos.is_dir():
            raise SystemExit(f"Folderul {videos} nu exista; pune clipurile in el si ruleaza din nou.")
        new = write_template(args.annotations, videos)
        print(f"Am adaugat {len(new)} clipuri in {args.annotations}" + (": " + ", ".join(new) if new else "."))
        print("Completeaza coloanele 'exercitiu' si 'repetari' (si optional 'persoana'), apoi ruleaza: python evaluate.py")
        return

    if not args.annotations.is_file():
        raise SystemExit(f"Nu exista {args.annotations}. Pune clipurile in {videos} si ruleaza: python evaluate.py --template")
    rows = read_annotations(args.annotations)
    if args.exercise:
        rows = [r for r in rows if r["exercitiu"] == args.exercise]
    if not rows:
        raise SystemExit(f"Niciun clip cu 'repetari' completat in {args.annotations}"
                         + (f" pentru {args.exercise}." if args.exercise else "."))
    results = evaluate(rows, videos, args.down, args.up, args.smooth)
    report(results, args.down, args.up, args.smooth)
    save(results, OUTPUT)
    print(f"\nRezultatele pe fiecare clip: {OUTPUT}")


if __name__ == "__main__":
    main()
