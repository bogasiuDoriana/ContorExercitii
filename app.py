"""Contor de exercitii: schelet, unghi articular si numararea repetarilor.

    python app.py                                    camera, genuflexiuni
    python app.py videos/clip.mp4 -e pushup          clip, flotari
    python app.py videos/clip.mp4 --praguri 85 125   praguri calculate de partea OpenCV (MBSAS)
In fereastra: 1 = genuflexiuni, 2 = flotari, 3 = flexii biceps, r = reset, q = iesire.
Partea OpenCV (C++), din folderul opencv/, prelucreaza aceleasi clipuri si fisierul unghiuri.csv.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # graficele se salveaza, nu se afiseaza
import matplotlib.pyplot as plt

from counter import EXERCISES, BothSidesCounter, make_counter
from drawing import STATE_COLORS, draw_joint_angle, draw_panel, draw_person, draw_points, draw_skeleton, person_box
from geometry import angle

MIN_VISIBILITY = 0.5
MAX_SIZE = 960  # latura maxima a cadrului procesat, in pixeli
WINDOW = "Contor exercitii (1/2/3 = exercitiu, r = reset, q = iesire)"
KEYS = {ord("1"): "squat", ord("2"): "pushup", ord("3"): "curl"}
RESULTS = Path(__file__).parent / "results"
FLASH_SECONDS = 0.7  # cat timp se afiseaza "+1" dupa o repetare numarata


def resize(frame):
    h, w = frame.shape[:2]
    scale = MAX_SIZE / max(h, w)
    if scale >= 1:
        return frame
    return cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def progress(counter, value):
    """Cat de departe a ajuns miscarea: 0 la pragul de sus, 1 la pragul de jos."""
    if value is None:
        return None
    return min(max((counter.up - value) / (counter.up - counter.down), 0.0), 1.0)


def update_counter(counter, recorder, seconds):
    """Da contorului unghiurile ultimului cadru; intoarce (unghiul netezit al partii urmarite,
    unghiul cel mai indoit dintre parti, pentru bara de progres)."""
    side = recorder.side
    if isinstance(counter, BothSidesCounter):
        smoothed = counter.update({s: recorder.angles[s][-1] for s in counter.sides}, seconds)
        values = [v for v in smoothed.values() if v is not None]
        return smoothed[side], (min(values) if values else None)
    value = counter.update(recorder.angles[side][-1])
    return value, value


def panel_lines(counter, fps):
    lines = [counter.exercise.name, f"Repetari: {counter.count}"]
    if isinstance(counter, BothSidesCounter):
        counts = counter.counts()
        lines.append(f"Stanga: {counts['left']}  Dreapta: {counts['right']}")
    lines += [
        f"Stare: {counter.state}",
        f"Praguri: {counter.down:.0f} / {counter.up:.0f} deg",
        f"FPS: {fps:.0f}",
    ]
    return lines


def joint_angle(points, landmarks):
    """Unghiul articulatiei (a, b, c) sau None, daca un punct nu se vede destul de bine."""
    joint = points[list(landmarks)]
    if joint[:, 2].min() < MIN_VISIBILITY:
        return None
    value = angle(*joint[:, :2])
    return None if math.isnan(value) else value


class Recorder:
    """Retine masuratorile si cadrele cu unghiul minim si maxim, pe fiecare parte a corpului."""

    def __init__(self, exercise=EXERCISES["squat"]):
        self.exercise = exercise
        self.times = []
        self.angles = {side: [] for side in exercise.joint}
        self.smoothed = []
        self.counts = []
        self.visibility = {side: 0.0 for side in exercise.joint}
        self.lowest = {side: None for side in exercise.joint}
        self.highest = {side: None for side in exercise.joint}

    @property
    def side(self):
        """Partea vazuta cel mai bine pana acum (din lateral, cealalta e acoperita)."""
        return max(self.visibility, key=self.visibility.get)

    def add(self, seconds, frame, points):
        self.times.append(seconds)
        for side, landmarks in self.exercise.joint.items():
            value = None if points is None else joint_angle(points, landmarks)
            self.angles[side].append(value)
            if points is not None:
                self.visibility[side] += points[list(landmarks), 2].mean()
            if value is None:
                continue
            if self.lowest[side] is None or value < self.lowest[side][0]:
                self.lowest[side] = (value, frame.copy(), points)
            if self.highest[side] is None or value > self.highest[side][0]:
                self.highest[side] = (value, frame.copy(), points)

    def add_counter(self, smoothed, count):
        self.smoothed.append(smoothed)
        self.counts.append(count)

    def save(self, folder):
        """Salveaza figurile pentru documentatie. Intoarce False daca nu exista unghiuri."""
        side = self.side
        if self.lowest[side] is None:
            return False
        folder.mkdir(parents=True, exist_ok=True)
        landmarks = self.exercise.joint[side]
        _, frame, points = self.lowest[side]
        write(folder / "1_sursa.png", frame)
        with_points = frame.copy()
        draw_points(with_points, points)
        write(folder / "2_puncte.png", with_points)
        for name, (value, frame, points) in (("3a_jos", self.lowest[side]), ("3b_sus", self.highest[side])):
            image = frame.copy()
            draw_skeleton(image, points)
            draw_joint_angle(image, points, landmarks, value)
            write(folder / f"{name}.png", image)
        self._save_plot(folder / "4_grafic_unghi.png", side)
        with open(folder / "unghiuri.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["secunde", "unghi_grade", "unghi_netezit", "repetari"])
            for i, (t, value) in enumerate(zip(self.times, self.angles[side])):
                smoothed = self.smoothed[i] if i < len(self.smoothed) else None
                row = [f"{t:.3f}", "" if value is None else f"{value:.2f}",
                       "" if smoothed is None else f"{smoothed:.2f}",
                       self.counts[i] if i < len(self.counts) else ""]
                writer.writerow(row)
        return True

    def _save_plot(self, path, side):
        # None devine NaN: graficul se intrerupe unde articulatia nu se vede
        values = [math.nan if v is None else v for v in self.angles[side]]
        name = "stâng" if side == "left" else "drept"
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(self.times, values, alpha=0.4, label="măsurat")
        if self.smoothed:
            smoothed = [math.nan if v is None else v for v in self.smoothed]
            ax.plot(self.times[:len(smoothed)], smoothed, label="netezit (medie mobilă)")
            ax.legend(loc="lower right")
        ax.set_ylabel("Unghi [°]")
        ax.set_title(f"Unghiul {self.exercise.joint_name} {name} în timp")
        ax.set_ylim(0, 190)
        ax.grid(alpha=0.3)
        ax.set_xlabel("Timp [s]")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


def write(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Nu pot salva {path}")


def run(source, exercise="squat", show=True, save=True, thresholds=None, verbose=True):
    """Proceseaza camera sau clipul si intoarce numarul de repetari numarate."""
    from pose_detector import PoseDetector  # importul MediaPipe e lent; nu e necesar in teste

    is_camera = source.isdigit()
    if not is_camera and not Path(source).is_file():
        raise SystemExit(f"Clipul nu exista: {source}")
    capture = cv2.VideoCapture(int(source), cv2.CAP_DSHOW) if is_camera else cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Nu pot deschide sursa: {source}")
    video_fps = capture.get(cv2.CAP_PROP_FPS) or 30

    counter = make_counter(EXERCISES[exercise], thresholds)
    recorder = Recorder(EXERCISES[exercise])
    frames = detected = 0
    processing = 0.0  # secunde petrecute in procesare, fara citire si afisare
    timestamp = -1
    flash_until = -1.0  # pana cand se afiseaza "+1"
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
                recorder.add(seconds, frame, points)
                side = recorder.side
                previous_count = counter.count
                smoothed, deepest = update_counter(counter, recorder, seconds)
                if counter.count > previous_count:
                    flash_until = seconds + FLASH_SECONDS
                output = frame.copy()
                if points is not None:
                    detected += 1
                    color = STATE_COLORS[counter.state]
                    box = person_box(output, points)
                    if box is not None:
                        draw_person(output, box, color, progress(counter, deepest), seconds < flash_until)
                    draw_skeleton(output, points, color)
                    # pe ambele parti, daca se numara separat; altfel doar pe partea urmarita
                    shown = counter.sides if isinstance(counter, BothSidesCounter) else [side]
                    for s in shown:
                        raw = recorder.angles[s][-1]
                        if raw is not None:
                            draw_joint_angle(output, points, counter.exercise.joint[s], raw)
                processing += time.perf_counter() - begin
                frames += 1
                recorder.add_counter(smoothed, counter.count)

                draw_panel(output, panel_lines(counter, frames / processing))
                if show:
                    cv2.imshow(WINDOW, output)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key in KEYS or key == ord("r"):
                        exercise = KEYS.get(key, exercise)
                        # pragurile din linia de comanda sunt doar pentru exercitiul initial
                        counter = make_counter(EXERCISES[exercise])
                        recorder = Recorder(EXERCISES[exercise])
    finally:
        capture.release()
        if show:
            cv2.destroyAllWindows()

    if frames == 0:
        raise SystemExit("Nu am citit niciun cadru.")
    if verbose:
        print(f"Cadre: {frames}, cu persoana detectata: {detected} ({100 * detected / frames:.0f}%)")
        print(f"Viteza de procesare: {frames / processing:.1f} FPS ({1000 * processing / frames:.1f} ms/cadru)")
        print(f"Exercitiu: {counter.exercise.name}, repetari: {counter.count} "
              f"(praguri {counter.down:.0f} / {counter.up:.0f} grade)")
        if isinstance(counter, BothSidesCounter):
            counts = counter.counts()
            print(f"Pe parti: stanga {counts['left']}, dreapta {counts['right']} "
                  f"(repetarile simultane ale celor doua parti se numara o data)")
    if save:
        folder = RESULTS / ("camera" if is_camera else Path(source).stem)
        if recorder.save(folder):
            values = [v for v in recorder.angles[recorder.side] if v is not None]
            if verbose:
                print(f"Unghi minim {min(values):.1f}, maxim {max(values):.1f} grade (partea: {recorder.side})")
                print(f"Figuri salvate in {folder}")
        elif verbose:
            print("Articulatia nu s-a vazut destul de bine, nu am ce figuri sa salvez.")
    return counter.count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Contor de exercitii fizice")
    parser.add_argument("source", nargs="?", default="0", help="numarul camerei (implicit 0) sau calea clipului")
    parser.add_argument("-e", "--exercise", choices=EXERCISES, default="squat", help="exercitiul (implicit squat)")
    parser.add_argument("--no-display", action="store_true", help="proceseaza fara fereastra")
    parser.add_argument("--praguri", nargs=2, type=float, metavar=("JOS", "SUS"),
                        help="pragurile in grade, de ex. cele calculate de: ContorOpenCV.exe praguri unghiuri.csv")
    args = parser.parse_args()
    run(args.source, args.exercise, show=not args.no_display, thresholds=args.praguri)
