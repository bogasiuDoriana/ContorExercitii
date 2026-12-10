import cv2
import numpy as np

from pose_detector import CONNECTIONS

GREEN, RED, YELLOW, WHITE, BLACK = (0, 200, 0), (0, 0, 255), (0, 255, 255), (255, 255, 255), (0, 0, 0)
ORANGE = (0, 140, 255)
STATE_COLORS = {"sus": GREEN, "jos": ORANGE}  # culoarea scheletului si a chenarului dupa stare


def _pixel(point):
    return int(round(point[0])), int(round(point[1]))


def draw_points(frame, points):
    for point in points:
        cv2.circle(frame, _pixel(point), 4, RED, -1, cv2.LINE_AA)


def draw_skeleton(frame, points, color=GREEN):
    for i, j in CONNECTIONS:
        cv2.line(frame, _pixel(points[i]), _pixel(points[j]), color, 2, cv2.LINE_AA)
    draw_points(frame, points)


def draw_joint_angle(frame, points, landmarks, value):
    """Evidentiaza cele 3 puncte ale articulatiei (ex. sold, genunchi, glezna) si scrie unghiul."""
    a, b, c = (_pixel(points[i]) for i in landmarks)
    cv2.line(frame, a, b, YELLOW, 4, cv2.LINE_AA)
    cv2.line(frame, b, c, YELLOW, 4, cv2.LINE_AA)
    draw_text(frame, f"{value:.0f} deg", (b[0] + 12, b[1]))


def person_box(frame, points, min_visibility=0.5, margin=20):
    """Chenarul (x0, y0, x1, y1) in jurul punctelor vizibile, limitat la cadru, sau None."""
    visible = points[points[:, 2] >= min_visibility, :2]
    if len(visible) == 0:
        return None
    h, w = frame.shape[:2]
    x0, y0 = np.maximum(visible.min(axis=0) - margin, 0).astype(int)
    x1, y1 = np.minimum(visible.max(axis=0) + margin, (w - 1, h - 1)).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def draw_person(frame, box, color, progress=None, new_rep=False):
    """Chenarul persoanei; langa el bara de progres a repetarii (0 = sus, 1 = jos) si "+1"."""
    x0, y0, x1, y1 = box
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    if progress is not None:
        h, w = frame.shape[:2]
        bx = x1 + 12 if x1 + 32 < w else max(0, x0 - 32)  # in dreapta chenarului, altfel in stanga
        top, bottom = y0, y1
        fill = int(round(bottom - (bottom - top) * min(max(progress, 0.0), 1.0)))
        cv2.rectangle(frame, (bx, top), (bx + 20, bottom), BLACK, -1)
        cv2.rectangle(frame, (bx, fill), (bx + 20, bottom), color, -1)
        cv2.rectangle(frame, (bx, top), (bx + 20, bottom), WHITE, 1)
    if new_rep:
        draw_text(frame, "+1", (x0, max(40, y0 - 12)), scale=1.6)


def draw_panel(frame, lines):
    """Panou semi-transparent in coltul stanga-sus, cu cate un rand de text."""
    height = 12 + 30 * len(lines)
    text_width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 4)[0][0] for line in lines)
    width = max(330, text_width + 20)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, height), BLACK, -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    for i, line in enumerate(lines):
        draw_text(frame, line, (10, 30 + 30 * i))


def draw_text(frame, text, position, scale=0.8):
    # contur negru, ca textul sa se vada pe orice fundal
    thickness = max(2, round(2.5 * scale))
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, thickness, cv2.LINE_AA)
