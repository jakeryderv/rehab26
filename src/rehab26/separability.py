"""Separability of a person's mistakes from their own correct repetitions, after the REHAB26-ViewAngles paper.

The method trains nothing. For one *sequence* (one person, one exercise, one orientation: about five correct
and five incorrect repetitions) seen by one camera:

1. compute joint-angle features, each tied to one type of mistake;
2. build a template from the correct repetitions: align them in time with dynamic time warping, then take the
   mean and a 95% confidence band of each feature at every frame;
3. give every repetition an error between 0 and 1: how far, on average over the movement, it lies outside the band;
4. report separability for each incorrect repetition: its error on the feature for its type of mistake, minus
   the average error of the correct repetitions.

The paper publishes no code, so this is an independent implementation of its description.
"""
import numpy as np
import pandas as pd
from scipy import stats

from rehab26.clips import EXERCISE_NAME
from rehab26.poses import load_pose33

NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LANK, RANK, LHEEL, RHEEL, LTOE, RTOE = \
    0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32

CAM_ANGLE = {1: 0, 2: 45, 3: 90}     # where each camera stands around the person, in degrees
# Type of mistake -> the feature(s) that should reveal it, per exercise.
RELEVANT = {
    1: {"ERR_ARM_FORWARD": ["F1"], "ERR_ELEVATED_SHOULDER": ["F2"], "ERR_HEAD_TO_SIDE": ["F3"],
        "ERR_BENT_ARM": ["F4"], "ERR_LOW_ABDUCTION": ["F5"]},
    7: {"ERR_ELEVATED_SHOULDER": ["F2"], "ERR_ARM_TO_SIDE": ["F5"], "ERR_TORSO_FORWARD": ["F6"],
        "ERR_TORSO_ROTATION": ["F7"], "ERR_BENT_ARM": ["F8"]},
    6: {"ERR_TORSO_TO_SIDE": ["F6"], "ERR_KNEES_INSIDE": ["F9", "F10"], "ERR_KNEES_FORWARD": ["F11", "F12"],
        "ERR_LIFTED_HEELS": ["F13", "F14"], "ERR_SHALLOW_SQUAT": ["F15"]},
}
ALIGN = {1: "F5", 7: "ARM", 6: "F15"}                  # the feature that follows the full range of motion
PLANES = {"xy": [0, 1], "zy": [2, 1], "xz": [0, 2]}    # x: across the body, y: down, z: depth
SOURCES = {"MediaPipe 2D": ("mediapipe", 2), "MediaPipe 3D": ("mediapipe", 3),
           "InstantHMR 2D": ("instanthmr", 2), "InstantHMR 3D": ("instanthmr", 3)}


def angle(u, v):
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def tilt(u):
    """Signed angle of a (horizontal, vertical) vector from the upward vertical."""
    return np.degrees(np.arctan2(u[..., 0], -u[..., 1]))


def align_hips(P):
    """Centre each 3D pose on the hips and turn it about the vertical so the hip line lies along x."""
    d = P[:, LHIP] - P[:, RHIP]
    th = np.arctan2(d[:, 2], d[:, 0])
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    out = P - ((P[:, LHIP] + P[:, RHIP]) / 2)[:, None]
    x, z = out[..., 0].copy(), out[..., 2].copy()
    out[..., 0], out[..., 2] = c * x + s * z, -s * x + c * z
    return out


def features(P, ex, dims):
    """P: (T,33,2) image points, or (T,33,3) points from align_hips. Returns {feature name: (T,)}."""
    plane = (lambda name: P) if dims == 2 else (lambda name: P[..., PLANES[name]])
    mid = lambda Q, a, b: (Q[:, a] + Q[:, b]) / 2
    at = lambda Q, a, b, c: angle(Q[:, a] - Q[:, b], Q[:, c] - Q[:, b])        # angle at joint b
    xy, zy, xz = plane("xy"), plane("zy"), plane("xz")
    trunk = lambda Q: angle(mid(Q, LSH, RSH) - mid(Q, LHIP, RHIP), mid(Q, LKN, RKN) - mid(Q, LHIP, RHIP))
    f = {"ARM": at(zy if ex == 7 else xy, RWR, RSH, RHIP)}                     # arm against torso, alignment only
    if ex == 1:
        f["F1"] = at(zy, RWR, RSH, RHIP)                                       # arm too far forward
        f["F2"] = at(xy, LSH, RSH, RHIP)                                       # shoulder elevation
        f["F3"] = tilt(xy[:, NOSE] - mid(xy, LSH, RSH))                        # head tilt
        f["F4"] = at(xy, RSH, REL, RWR)                                        # elbow flexion, frontal
        f["F5"] = at(xy, RWR, RSH, LSH)                                        # arm against shoulder line
    elif ex == 7:
        f["F2"] = at(xy, LSH, RSH, RHIP)
        f["F5"] = at(xy, RWR, RSH, LSH)
        f["F6"] = trunk(zy)                                                    # torso against legs (bent forward)
        f["F7"] = angle(xz[:, LSH] - xz[:, RSH], xz[:, LHIP] - xz[:, RHIP])    # shoulder line against hip line
        f["F8"] = at(zy, RSH, REL, RWR)                                        # elbow flexion, lateral
    else:
        f["F6"] = trunk(xy)                                                    # torso against legs (to the side)
        f["F9"], f["F10"] = at(xy, LHIP, LKN, LTOE), at(xy, RHIP, RKN, RTOE)   # knees inward
        f["F11"], f["F12"] = tilt(zy[:, LKN] - zy[:, LTOE]), tilt(zy[:, RKN] - zy[:, RTOE])   # knees past toes
        f["F13"], f["F14"] = at(zy, LHIP, LHEEL, LTOE), at(zy, RHIP, RHEEL, RTOE)             # lifted heels
        f["F15"] = (at(zy, LHIP, LKN, LANK) + at(zy, RHIP, RKN, RANK)) / 2                    # squat depth
    return f


def dtw_path(a, b):
    """Dynamic time warping between 1D series a (the reference) and b. Returns matched index pairs (i, j)."""
    n, m = len(a), len(b)
    cost = np.abs(a[:, None] - b[None, :])
    D = np.empty((n, m))
    D[0] = np.cumsum(cost[0])
    for i in range(1, n):
        v = np.minimum(D[i - 1], np.concatenate(([np.inf], D[i - 1, :-1]))) + cost[i]
        cs = np.cumsum(cost[i])
        D[i] = cs + np.minimum.accumulate(v - cs)          # same as D[i, j] = min(v[j], D[i, j-1] + cost[i, j])
    i, j, path = n - 1, m - 1, []
    while True:
        path.append((i, j))
        if i == 0 and j == 0:
            break
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            k = np.argmin((D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]))
            i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return np.array(path[::-1])


def warp_to(ref_len, path, series):
    """Average the values of `series` that were matched to each reference frame."""
    total, count = np.zeros(ref_len), np.zeros(ref_len)
    np.add.at(total, path[:, 0], series[path[:, 1]])
    np.add.at(count, path[:, 0], 1)
    return total / count


def warp_all(feats, ref, align_key, keys):
    """Align every repetition to repetition `ref`. Returns (n_keys, n_reps, reference length)."""
    T = len(feats[ref][align_key])
    paths = [dtw_path(feats[ref][align_key], f[align_key]) for f in feats]
    return np.stack([[warp_to(T, p, f[key]) for p, f in zip(paths, feats)] for key in keys])


def band_error(A, template):
    """A: (n_keys, n_reps, T). The mean and band come from the repetitions listed in `template`.

    The error at a frame is 0 inside the band and grows linearly to 1 at twice the band's width. The band is
    the 95% margin of error of the mean under Student's t, floored at its first quartile over the movement.
    Returns each repetition's error on each feature, shape (n_keys, n_reps).
    """
    n = len(template)
    mu = A[:, template].mean(1, keepdims=True)
    tau = stats.t.ppf(0.975, n - 1) * A[:, template].std(1, ddof=1, keepdims=True) / np.sqrt(n)
    tau = np.maximum(tau, np.quantile(tau, 0.25, axis=-1, keepdims=True)) + 1e-9
    dev = np.abs(A - mu)
    return np.where(dev <= tau, 0.0, np.minimum(1.0, (dev - tau) / tau)).mean(-1)


def sequence_scores(feats, is_ok, align_key, keys):
    """Score one sequence. Both results are (n_reps, n_keys), averaged over every choice of reference repetition.

    psi:  separability, with the template built from all correct repetitions; rows of correct ones are NaN.
    held: error of each repetition against templates built without it (one correct repetition left out), which
          is what a detector judging an unseen repetition would see.
    """
    ok = [i for i, o in enumerate(is_ok) if o]
    bad = [i for i, o in enumerate(is_ok) if not o]
    n = len(ok)
    psi, held = np.zeros((len(feats), len(keys))), np.zeros((len(feats), len(keys)))
    for r in ok:
        A = warp_all(feats, r, align_key, keys)
        E = band_error(A, ok)
        psi += (E - E[:, ok].mean(1, keepdims=True)).T / n
        for h in ok:
            if h != r:
                E = band_error(A, [i for i in ok if i != h])
                held[h] += E[:, h] / (n - 1)
                held[bad] += E[:, bad].T / (n * (n - 1))
    psi[ok] = np.nan
    return psi, held


def score_all(poses_root, clips, seg, sources=tuple(SOURCES)):
    """Score every sequence from every camera and pose source.

    `clips` is the REHAB26 clip index and `seg` its segmentation table. Returns two tables: separability (one
    row per incorrect repetition and relevant feature) and held-out errors (one row per repetition).
    """
    seg = seg.assign(ok=seg.correctness_score == 1, error=seg.error_description.fillna("correct"),
                     row=np.arange(len(seg)))
    clip_of = {(c["row"], c["cam"]): c for c in clips}
    rows, det = [], []
    for (vid, ex, o), g in seg.groupby(["video_id", "exercise_id", "person_orientation"]):
        keys = sorted({k for v in RELEVANT[ex].values() for k in v}, key=lambda s: int(s[1:]))
        for cam in (1, 2, 3):
            pose = {(r, m): load_pose33(poses_root, clip_of[r, cam], m) for r in g.row for m in {SOURCES[s][0] for s in sources}}
            for src in sources:
                model, dims = SOURCES[src]
                feats = [features(pose[r, model]["xy"] if dims == 2 else align_hips(pose[r, model]["xyz"]), ex, dims)
                         for r in g.row]
                psi, held = sequence_scores(feats, g.ok.values, ALIGN[ex], keys)
                for i, r in enumerate(g.itertuples()):
                    info = dict(source=src, exercise_id=ex, exercise=EXERCISE_NAME[ex], person=r.person, orientation=o,
                                cam=cam, view=CAM_ANGLE[cam] - o, row=r.row, error=r.error)
                    top = keys[int(held[i].argmax())]
                    det.append(dict(info, ok=r.ok, score=held[i].max(), top_feature=top,
                                    named=(not r.ok) and top in RELEVANT[ex][r.error]))
                    if not r.ok:
                        rows += [dict(info, feature=k, psi=psi[i, keys.index(k)]) for k in RELEVANT[ex][r.error]]
    return pd.DataFrame(rows), pd.DataFrame(det)


def detect(d):
    """Call a repetition incorrect when its held-out score is above a threshold.

    d: held-out scores of one pose source and exercise. The threshold used for a person is the one that works
    best on the other people, so nothing is fitted on the person being judged. Returns a boolean array.
    """
    pred = np.zeros(len(d), bool)
    for p in d.person.unique():
        train, test = d[d.person != p], (d.person == p).values
        cuts = np.unique(train.score)
        cuts = np.concatenate(([cuts[0] - 1], (cuts[1:] + cuts[:-1]) / 2))
        best = cuts[np.argmax([((train.score.values > t) == ~train.ok.values).mean() for t in cuts])]
        pred[test] = d.score.values[test] > best
    return pred
