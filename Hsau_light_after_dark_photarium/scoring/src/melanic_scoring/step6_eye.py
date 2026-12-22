import cv2 as cv
import numpy as np

from .step2_keypoints import EYE, OPERCULUM, PEDUNCLE, SUBOPERCULUM, UPPER_LIP

# The lengths in px in this file might need to be adjusted for another setup.
PARTS = [np.linspace(0, 2 * np.pi, n, endpoint=False) for n in (48, 72)]


def rim_share(img, dark, e, c):
    x, y, a, b, t = np.asarray(e, float).T[:, :, None]
    cos, sin = np.cos(PARTS[0]), np.sin(PARTS[0])
    dx, dy = a * cos * np.cos(t) - b * sin * np.sin(t), a * cos * np.sin(t) + b * sin * np.cos(t)
    n = np.hypot(dx, dy)
    inside, outside = (sample(img, x + dx * (1 + k / n), y + dy * (1 + k / n)) for k in (-2, 1))
    return (np.clip(outside - inside, 0, c["step"]) / c["step"] * (inside <= dark)).mean(1)


def sample(img, x, y):
    return cv.remap(img, x.astype(np.float32), y.astype(np.float32), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def climb(value, allowed, e, steps, rounds):
    best = value(e[None])[0]
    for d, turn in steps:
        for _ in range(rounds):
            k = np.array([-1, 0, 1])
            near = e + np.array(np.meshgrid(d * k, d * k, d * k, d * k, turn * k, indexing="ij")).reshape(5, -1).T
            near = near[allowed(near)]
            v = value(near)
            if v.max() <= best + 1e-4:
                break
            best, e = v.max(), near[v.argmax()]
    return best, e


def places(eye, reach, step=2):
    g = np.arange(-int(reach), int(reach) + 1, step)
    x, y = (v.ravel() for v in np.meshgrid(g, g))
    near = np.hypot(x, y) <= reach
    return np.stack([x[near] + eye[0], y[near] + eye[1]], 1).astype(float)


def edge_ellipse(img, dark, e, nearest):
    """Ellipse through the steepest step of each of 72 directions: the step nearest to the ellipse e or the first one
    from inside. Returns it and the share of directions with a step."""
    x, y, a, b, t = e
    k = np.arange(0.8, 1.35, 0.025)
    dx = a * np.cos(PARTS[1]) * np.cos(t) - b * np.sin(PARTS[1]) * np.sin(t)
    dy = a * np.cos(PARTS[1]) * np.sin(t) + b * np.sin(PARTS[1]) * np.cos(t)
    v = sample(img, x + np.outer(dx, k), y + np.outer(dy, k))
    k, rise = k[1:-1], np.where(v[:, :-2] <= dark, v[:, 2:] - v[:, :-2], 0)
    peak = (rise >= np.roll(rise, 1, 1)) & (rise >= np.roll(rise, -1, 1)) & (rise >= 2)
    if nearest:
        peak &= np.abs(k - 1.04) < 0.2
    at = np.where(peak, np.abs(k - 1.04) if nearest else k, 9).argmin(1)
    found = peak.any(1)
    if found.sum() < 24:
        return None
    k = k[at[found]]
    x, y, a, b, t = fit_ellipse(np.stack([x + dx[found] * k, y + dy[found] * k], 1).astype(np.float32), 5, 18)
    return np.array([x, y, a, b, t] if a >= b else [x, y, b, a, t + np.pi / 2]), found.mean()


def around_eye(img, eye):
    x, y = max(0, eye[0] - 70), max(0, eye[1] - 70)
    img = img[y:eye[1] + 70, x:eye[0] + 70]
    ex, ey = eye[0] - x, eye[1] - y
    if not (5 < ex < img.shape[1] - 5 and 5 < ey < img.shape[0] - 5):      # eye keypoint at or outside the crop's edge
        return None
    img = cv.GaussianBlur(img, (0, 0), 1).astype(np.float32)
    return img, np.array([x, y]), np.percentile(img[max(0, ey - 10):ey + 11, max(0, ex - 10):ex + 11], 25) + 18


def free_pupil(img, eye, reach, c):
    """Long half-axis of the pupil in one frame, its size not known yet; None if its rim is incomplete."""
    part = around_eye(img, eye)
    if part is None:
        return None
    img, corner, dark = part
    at = places(eye - corner, reach)
    if not len(at):      # misplaced keypoints: a fish of almost no length
        return None
    e = np.concatenate([np.c_[at, np.tile([r, r, 0], (len(at), 1))] for r in range(13, 33)])

    def value(e):
        return rim_share(img, dark, e, c)

    def allowed(e):
        small, large = np.sort(e[:, 2:4], 1).T
        return (small > 10) & (large < 36) & (large <= 1.54 * small)
    _, e = max((climb(value, allowed, e[k], ((2, 0.35), (1, 0.35), (0.5, 0.35)), 3) for k in np.argsort(-value(e))[:6]),
               key=lambda z: z[0])
    for _ in range(3):
        fit = edge_ellipse(img, dark, e, nearest=False)
        if fit is None or not allowed(fit[0][None])[0]:
            return None
        e, share = fit
    return e[2] if share > 0.8 else None


def find_pupil(img, eye, reach, size, c):
    """The pupil as an ellipse with the fish's usual long half-axis (a pupil seen at an angle gets narrower, not
    shorter): most directions with a step from dark to pale and, among similar ones, the widest, so that a fin ray across
    the pupil does not pass for its edge. Without a pupil, the reason: the rim shows in fewer than
    c["complete"] of the directions, or the eye keypoint is at the crop's edge, misplaced or far from the pupil found."""
    part = around_eye(img, eye)
    if part is None:
        return "eye_at_crop_edge"
    img, corner, dark = part
    at = places(eye - corner, reach)
    if not len(at):      # misplaced keypoints: a fish of almost no length
        return "no_pupil_place"
    shapes = [(size * m, size * m * r, t) for m in (0.94, 1, 1.06) for r in (1, 0.85, 0.7, 0.56)
              for t in np.arange(1 if r == 1 else 4) * np.pi / 4]
    e = np.concatenate([np.c_[at, np.tile(s, (len(at), 1))] for s in shapes])

    def value(e):
        return rim_share(img, dark, e, c) + 0.5 * e[:, 3] / size

    def allowed(e):
        return (np.abs(e[:, 2] / size - 1.01) <= 0.11) & (e[:, 3] <= e[:, 2]) & (e[:, 3] >= 0.5 * e[:, 2])
    _, e = max((climb(value, allowed, e[k], ((1.5, 0.3), (0.75, 0.15), (0.4, 0.08)), 4) for k in np.argsort(-value(e))[:4]),
               key=lambda z: z[0])
    if rim_share(img, dark, e[None], c)[0] < c["complete"]:
        return "pupil_rim_incomplete"
    for _ in range(2):
        fit = edge_ellipse(img, dark, e, nearest=True)
        if fit is None or not (0.86 <= fit[0][2] / size <= 1.16 and fit[0][3] >= 0.47 * fit[0][2]):
            break
        e = fit[0]
    e[:2] += corner
    return e if np.hypot(*(e[:2] - eye)) <= reach else "pupil_far_from_eye"


def fit_ellipse(p, rounds, least):
    keep = np.ones(len(p), bool)
    for _ in range(rounds):
        (x, y), (a, b), angle = cv.fitEllipse(p[keep])
        t = np.deg2rad(angle)
        dx, dy = p[:, 0] - x, p[:, 1] - y
        u, v = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
        th = np.arctan2(v, u)
        off = np.abs(np.hypot(u, v) - 1 / np.sqrt((np.cos(th) / (a / 2)) ** 2 + (np.sin(th) / (b / 2)) ** 2))
        new = off < max(1.5, 2.5 * np.median(off[keep]))
        if new.sum() < least or (new == keep).all():
            break
        keep = new
    (x, y), (a, b), angle = cv.fitEllipse(p[keep])
    return float(x), float(y), float(a / 2), float(b / 2), float(np.deg2rad(angle))


def ellipse_distance(e, x, y):
    dx, dy, (cos, sin) = x - e[0], y - e[1], (np.cos(e[4]), np.sin(e[4]))
    return np.hypot((dx * cos + dy * sin) / e[2], (-dx * sin + dy * cos) / e[3])


def eye_of(kp):
    return kp[EYE].astype(int)


def disc_mean(img, center, r):
    mask = np.zeros_like(img)
    cv.circle(mask, center, r, 255, -1)
    return float(img[mask > 0].mean()) if mask.any() else np.nan


def body_mean(v):
    v = v[v > 0]
    return float(v.mean()) if v.size else np.nan


def iris_means(img, ellipse, c):
    r = c["ring"][1] * float(np.sqrt(ellipse[2] * ellipse[3]))
    y, x = np.mgrid[:img.shape[0], :img.shape[1]]
    dx, dy = x - ellipse[0], y - ellipse[1]
    ring = (np.hypot(dx, dy) <= r) & (ellipse_distance(ellipse, x, y) >= c["ring"][0])
    angle = np.degrees(np.arctan2(dy, dx)) % 360
    internal = ((angle > 60) & (angle < 150)) | ((angle > 240) & (angle < 330))
    other = (angle > 330) | (angle < 60) | ((angle > 150) & (angle < 240))
    return dict(iris=body_mean(img[ring]), iris_outside_eyebar=body_mean(img[ring & other]),
                internal_eyebar=body_mean(img[ring & internal]))


def eyebar_angle(frames, pupils, c):
    """Direction of the lachrymal stripe from the pupil's center, in degrees from the eye-operculum line. It lies at a
    fixed angle in front of the suboperculum keypoint. One direction per recording, the median over its frames."""
    angles = []
    for f, pupil in pupils.items():
        kp = frames[f][1]
        (x0, y0), (x1, y1) = kp[OPERCULUM] - kp[EYE], kp[SUBOPERCULUM] - pupil[:2]
        angles.append(np.degrees(np.arctan2(y1, x1) - np.arctan2(y0, x0)) % 360)
    if not np.isfinite(angles).any():
        return float(np.mean(c["angle"]))
    return float(np.clip(np.nanmedian(angles) + c["before_suboperculum"], *c["angle"]))


def eyebar_region(shape, kp, pupil, size, angle, c):
    """Quarter circle on the lachrymal stripe, as a mask. The line from the pupil's center at this angle to the
    eye-operculum line meets the middle of the straight upper edge at a right angle. The corner is at the back, the
    arc faces forward and down. Distance and radius are shares of size, the fish's eye-operculum distance."""
    along = (kp[OPERCULUM] - kp[EYE]) / np.hypot(*(kp[OPERCULUM] - kp[EYE]))
    t = np.radians(angle)
    down = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ along
    front = np.array([-down[1], down[0]])
    radius = c["radius"] * size
    corner = pupil[:2] + c["distance"] * size * down - radius / 2 * front
    y, x = np.mgrid[:shape[0], :shape[1]]
    below = (x - corner[0]) * down[0] + (y - corner[1]) * down[1]
    ahead = (x - corner[0]) * front[0] + (y - corner[1]) * front[1]
    return (below >= 0) & (ahead >= 0) & (np.hypot(below, ahead) <= radius)


def score(frames, c):
    reach = {f: c["pupil"]["max_distance"] * np.hypot(*(kp[PEDUNCLE] - kp[UPPER_LIP])) for f, (_, kp) in frames.items()}
    sizes = [free_pupil(img, eye_of(kp), reach[f], c["pupil"]) for f, (img, kp) in list(frames.items())[::5]]
    sizes = [s for s in sizes if s]
    eye_operculum = np.nanmedian([np.hypot(*(kp[OPERCULUM] - kp[EYE])) for _, kp in frames.values()])
    found = {f: find_pupil(img, eye_of(kp), reach[f], np.median(sizes), c["pupil"]) if sizes else "no_pupil_size"
             for f, (img, kp) in frames.items()}
    angle = eyebar_angle(frames, {f: e for f, e in found.items() if not isinstance(e, str)}, c["eyebar"])
    rows = []
    for f, (img, kp) in frames.items():
        e = found[f]
        row = dict(frame=f, status=e if isinstance(e, str) else "ok")
        if not isinstance(e, str):
            r, center = int(round(np.sqrt(e[2] * e[3]))), tuple(int(round(v)) for v in e[:2])
            e[2:4] += c["pupil"]["edge"]
            stripe = eyebar_region(img.shape, kp, e, eye_operculum, angle, c["eyebar"])
            row.update(iris_means(img, e, c), eyebar=body_mean(img[stripe]), eyebar_angle=angle,
                       pupil=disc_mean(img, center, r), pupil_x=center[0], pupil_y=center[1], pupil_r=r,
                       **dict(zip(("ell_x", "ell_y", "ell_a", "ell_b", "ell_theta"), e)))
        rows.append(row)
    return rows
