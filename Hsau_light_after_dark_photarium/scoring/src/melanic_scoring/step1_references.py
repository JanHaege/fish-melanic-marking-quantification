import cv2 as cv
import numpy as np

CARDS = ["black_up", "white_up", "grey_up", "black_left", "white_left", "grey_left", "black_right", "white_right",
         "grey_right"]
BETWEEN_TAGS = {"aquarium": (1, 1, 4, 3), "black_left": (1, 3, 9, 1), "white_left": (9, 3, 2, 1),
                "black_up": (7, 1, 8, 3), "white_up": (5, 1, 6, 3), "grey_up": (6, 1, 7, 3),
                "black_right": (3, 3, 10, 1), "white_right": (10, 3, 4, 1)}
TAGS = set(range(1, 11))


def halve(box):
    x0, y0, x1, y1 = box
    w, h = round((x1 - x0) * 0.5), round((y1 - y0) * 0.5)
    ratio = (x1 - x0) / (y1 - y0)
    if w / h > ratio:
        w = round(h * ratio)
    else:
        h = round(w / ratio)
    xc, yc = int((x0 + x1) / 2), int((y0 + y1) / 2)
    x0, x1, y0, y1 = int(xc - w / 2), int(xc + w / 2), int(yc - h / 2), int(yc + h / 2)
    return [x0, y0, x1 + (x1 - x0) % 2, y1 + (y1 - y0) % 2]


def boxes_from_tags(corners):
    out, whole = {}, {}
    for name, (t0, c0, t1, c1) in BETWEEN_TAGS.items():
        if t0 in corners and t1 in corners:
            whole[name] = [int(v) for v in (*corners[t0][c0], *corners[t1][c1])]
            out[name] = whole[name] if name == "aquarium" else halve(whole[name])
    for side in ("left", "right"):
        if f"black_{side}" in out and f"white_{side}" in whole:
            (bx0, by0, bx1, by1), (wx0, wy0, wx1, wy1) = whole[f"black_{side}"], whole[f"white_{side}"]
            up = int(np.hypot(int((wx0 + wx1) / 2) - int((bx0 + bx1) / 2), int((wy0 + wy1) / 2) - int((by0 + by1) / 2)))
            x0, y0, x1, y1 = out[f"black_{side}"]
            out[f"grey_{side}"] = [x0, y0 - up, x1, y1 - up]
    return out


def find(video, manual, n_scanned=200):
    """Boxes from the first scanned frame with every tag; else each tag from the first frame that shows it. manual:
    hand-drawn boxes {name: [x0, y0, x1, y1]} for hidden tags."""
    detector = cv.aruco.ArucoDetector(cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50),
                                      cv.aruco.DetectorParameters())
    cap = cv.VideoCapture(str(video))
    step = max(1, int(cap.get(cv.CAP_PROP_FRAME_COUNT)) // n_scanned)
    seen, f = {}, 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        if f % step == 0:
            corners, ids, _ = detector.detectMarkers(image)
            tags = {} if ids is None else {int(i): c[0] for i, c in reversed(list(zip(ids.ravel(), corners)))}
            if TAGS <= set(tags):
                seen = tags
                break
            seen = {**tags, **seen}
        f += 1
    cap.release()
    boxes = {**boxes_from_tags(seen), **manual}
    if "aquarium" not in boxes:
        raise RuntimeError("aquarium not found: tags 1 or 4 hidden and no hand-drawn box")
    return boxes


def card_means(image, boxes):
    out = {}
    for name in CARDS:
        x0, y0, x1, y1 = boxes.get(name, [0, 0, 0, 0])
        out[name] = float(cv.cvtColor(image[y0:y1, x0:x1], cv.COLOR_BGR2GRAY).mean()) if name in boxes else np.nan
    return out
