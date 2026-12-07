"""Stage 3: numararea repetarilor pentru genuflexiuni, flotari si flexii de biceps, din camera sau dintr-un clip.

    python app.py                                   camera, genuflexiuni
    python app.py --exercise flotari                camera, flotari
    python app.py videos/clip.mp4 -e flexii         clip, flexii de biceps
    python app.py --down 90 --up 160                alte praguri pentru starile "jos" si "sus"

In fereastra: 1 = genuflexiuni, 2 = flotari, 3 = flexii de biceps, q = iesire.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # graficul se salveaza, nu se afiseaza
import matplotlib.pyplot as plt

from counter import RepCounter, Smoother
from drawing import draw_joint_angle, draw_points, draw_skeleton, draw_text
from exercises import DEFAULT, EXERCISES, by_hotkey
from geometry import angle
from pose_detector import KNEE, PoseDetector

MIN_VISIBILITY = 0.5
MAX_SIZE = 960  # latura maxima a cadrului procesat, in pixeli
WINDOW = "Contor exercitii - " + ", ".join(f"{e.hotkey} = {e.name.lower()}" for e in EXERCISES.values()) + ", q = iesire"
SMOOTH_WINDOW = 5  # cadre in media mobila (~0,17 s la 30 FPS)


def resize(frame):
    h, w = frame.shape[:2]
    scale = MAX_SIZE / max(h, w)
    if scale >= 1:
        return frame
    return cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def joint_angle(points, indices):
    """Unghiul din varful celor 3 puncte sau None, daca un punct nu se vede destul de bine."""
    joint = points[list(indices)]
    if joint[:, 2].min() < MIN_VISIBILITY:
        return None
    value = angle(*joint[:, :2])
    return None if math.isnan(value) else value


def knee_angle(points, side):
    """Unghiul genunchiului sau None, daca un punct nu se vede destul de bine."""
    return joint_angle(points, KNEE[side])


class Recorder:
    """Retine masuratorile unei articulatii si cadrele cu unghiul minim si maxim, pe fiecare parte."""

    def __init__(self, joint=KNEE, joint_name="genunchiului"):
        self.joint, self.joint_name = joint, joint_name
        self.times = []
        self.angles = {side: [] for side in joint}
        self.visibility = {side: 0.0 for side in joint}
        self.lowest = {side: None for side in joint}
        self.highest = {side: None for side in joint}

    @property
    def side(self):
        """Partea vazuta cel mai bine pana acum (din lateral, cealalta e acoperita)."""
        return max(self.visibility, key=self.visibility.get)

    def add(self, seconds, frame, points):
        self.times.append(seconds)
        for side, indices in self.joint.items():
            value = None if points is None else joint_angle(points, indices)
            self.angles[side].append(value)
            if points is not None:
                self.visibility[side] += points[list(indices), 2].mean()
            if value is None:
                continue
            if self.lowest[side] is None or value < self.lowest[side][0]:
                self.lowest[side] = (value, frame.copy(), points)
            if self.highest[side] is None or value > self.highest[side][0]:
                self.highest[side] = (value, frame.copy(), points)

    def save(self, folder):
        """Salveaza figurile pentru documentatie. Intoarce False daca nu exista unghiuri."""
        side = self.side
        if self.lowest[side] is None:
            return False
        folder.mkdir(parents=True, exist_ok=True)
        _, frame, points = self.lowest[side]
        write(folder / "1_sursa.png", frame)
        with_points = frame.copy()
        draw_points(with_points, points)
        write(folder / "2_puncte.png", with_points)
        for name, (value, frame, points) in (("3a_jos", self.lowest[side]), ("3b_sus", self.highest[side])):
            image = frame.copy()
            draw_skeleton(image, points)
            draw_joint_angle(image, points, self.joint[side], value)
            write(folder / f"{name}.png", image)
        self._save_plot(folder / "4_grafic_unghi.png", side)
        with open(folder / "unghiuri.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["secunde", "unghi_grade"])
            for t, value in zip(self.times, self.angles[side]):
                writer.writerow([f"{t:.3f}", "" if value is None else f"{value:.2f}"])
        return True

    def _save_plot(self, path, side):
        # None devine NaN: graficul se intrerupe unde articulatia nu se vede
        values = [math.nan if v is None else v for v in self.angles[side]]
        name = "stâng" if side == "left" else "drept"
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(self.times, values)
        ax.set_xlabel("Timp [s]")
        ax.set_ylabel(f"Unghiul {self.joint_name} [°]")
        ax.set_title(f"Unghiul {self.joint_name} {name} în timp")
        ax.set_ylim(0, 190)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


class Session:
    """Masuratorile si contorul unui exercitiu; fiecare exercitiu selectat isi pastreaza contorul."""

    def __init__(self, exercise, down=None, up=None, smooth=SMOOTH_WINDOW):
        self.exercise = exercise
        self.down = exercise.down if down is None else down
        self.up = exercise.up if up is None else up
        self.recorder = Recorder(exercise.joint, exercise.joint_name)
        self.smoother = Smoother(smooth)
        self.counter = RepCounter(self.down, self.up)

    def add(self, seconds, frame, points):
        """Adauga cadrul si intoarce unghiul netezit al partii vazute cel mai bine (sau None)."""
        self.recorder.add(seconds, frame, points)
        value = self.smoother.add(self.recorder.angles[self.recorder.side][-1])
        self.counter.update(value)
        return value

    @property
    def state_label(self):
        return self.exercise.labels.get(self.counter.state, "-")


def write(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Nu pot salva {path}")


def run(source, show=True, exercise=DEFAULT, down=None, up=None, smooth=SMOOTH_WINDOW, verbose=True):
    """Proceseaza camera sau clipul si intoarce numarul de repetari ale exercitiului activ la final.

    down/up inlocuiesc pragurile exercitiului de pornire (None = pragurile lui implicite).
    Cu verbose=False nu afiseaza statisticile si nu salveaza figurile (folosit de evaluate.py).
    """
    source = str(source)
    is_camera = source.isdigit()
    if not is_camera and not Path(source).is_file():
        raise SystemExit(f"Clipul nu exista: {source}")
    capture = cv2.VideoCapture(int(source), cv2.CAP_DSHOW) if is_camera else cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Nu pot deschide sursa: {source}")
    video_fps = capture.get(cv2.CAP_PROP_FPS) or 30

    session = Session(EXERCISES[exercise], down, up, smooth)
    sessions = {exercise: session}  # in ordinea in care au fost folosite
    frames = detected = 0
    processing = 0.0  # secunde petrecute in detectie si desenare, fara citire si afisare
    timestamp = -1
    start = time.perf_counter()
    try:
        with PoseDetector() as detector:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                seconds = time.perf_counter() - start if is_camera else frames / video_fps
                timestamp = max(timestamp + 1, int(seconds * 1000))

                begin = time.perf_counter()
                frame = resize(frame)
                points = detector.detect(frame, timestamp)
                output = frame.copy()
                if points is not None:
                    detected += 1
                    draw_skeleton(output, points)
                processing += time.perf_counter() - begin
                frames += 1

                value = session.add(seconds, frame, points)
                if value is not None:
                    draw_joint_angle(output, points, session.exercise.joint[session.recorder.side], value)
                draw_text(output, f"FPS: {frames / processing:.0f}", (10, 30))
                draw_text(output, f"Exercitiu: {session.exercise.name}", (10, 65))
                draw_text(output, f"Repetari: {session.counter.count}", (10, 100))
                draw_text(output, f"Stare: {session.state_label}", (10, 135))
                if show:
                    cv2.imshow(WINDOW, output)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    chosen = by_hotkey(key)
                    if chosen is not None and chosen.key != session.exercise.key:
                        if chosen.key not in sessions:
                            sessions[chosen.key] = Session(chosen, smooth=smooth)
                        session = sessions[chosen.key]
    finally:
        capture.release()
        if show:
            cv2.destroyAllWindows()

    if frames == 0:
        raise SystemExit("Nu am citit niciun cadru.")
    if not verbose:
        return session.counter.count
    print(f"Cadre: {frames}, cu persoana detectata: {detected} ({100 * detected / frames:.0f}%)")
    print(f"Viteza de procesare: {frames / processing:.1f} FPS ({1000 * processing / frames:.1f} ms/cadru)")
    base = Path(__file__).parent / "results" / ("camera" if is_camera else Path(source).stem)
    for s in sessions.values():
        recorder = s.recorder
        values = [v for v in recorder.angles[recorder.side] if v is not None]
        print(f"\n{s.exercise.name}: {s.counter.count} repetari "
              f"(praguri: jos <= {s.down:g}, sus >= {s.up:g} grade; cadre cu unghi masurat: {len(values)})")
        folder = base / s.exercise.key
        if recorder.save(folder):
            side = "stanga" if recorder.side == "left" else "dreapta"
            print(f"  Unghi minim {min(values):.1f}, maxim {max(values):.1f} grade (partea {side})")
            print(f"  Figuri salvate in {folder}")
        else:
            print("  Articulatia nu s-a vazut destul de bine, nu am ce figuri sa salvez.")
    return session.counter.count


def add_threshold_arguments(parser):
    """Optiunile comune pentru app.py si evaluate.py."""
    parser.add_argument("--down", type=float, help="pragul starii 'jos' (implicit: al exercitiului)")
    parser.add_argument("--up", type=float, help="pragul starii 'sus' (implicit: al exercitiului)")
    parser.add_argument("--smooth", type=int, default=SMOOTH_WINDOW, help=f"cadre in media mobila (implicit {SMOOTH_WINDOW})")


def check_thresholds(parser, args, exercise):
    down = EXERCISES[exercise].down if args.down is None else args.down
    up = EXERCISES[exercise].up if args.up is None else args.up
    if down >= up:
        parser.error(f"pragul de jos ({down:g}) trebuie sa fie mai mic decat cel de sus ({up:g})")
    if args.smooth < 1:
        parser.error("--smooth trebuie sa fie cel putin 1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Numararea repetarilor: genuflexiuni, flotari, flexii de biceps")
    parser.add_argument("source", nargs="?", default="0", help="numarul camerei (implicit 0) sau calea clipului")
    parser.add_argument("-e", "--exercise", choices=EXERCISES, default=DEFAULT, help=f"exercitiul de pornire (implicit {DEFAULT})")
    parser.add_argument("--no-display", action="store_true", help="proceseaza fara fereastra")
    add_threshold_arguments(parser)
    args = parser.parse_args()
    check_thresholds(parser, args, args.exercise)
    run(args.source, show=not args.no_display, exercise=args.exercise, down=args.down, up=args.up, smooth=args.smooth)
