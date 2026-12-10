"""Part C: train every condition and write one predictions file. Resumable: finished conditions are skipped.

    python scripts/run_part_c.py --poses data/poses --data data/datasets --out data/results/part_c
    python scripts/run_part_c.py ... --models mlp --seeds 0 --epochs 3     # a quick check

Conditions (each for every classifier and seed):
  seen/<dataset>/<source>        repetitions split into five folds; every person is in training and in test
  unseen/<dataset>/<source>      leave one person out
  pose/<source>[@cam]            REHAB24-6, leave one person out, one sequence per repetition: motion capture,
                                 or one pose model seen by one camera
  cross/<train>-><test>/<source> train on one dataset, test on the other, on the two shared exercises
  pooled/<source>                REHAB24-6, leave one person out, with all of REHAB26's shared exercises added
                                 to training; compared with shared/<source>, the same without REHAB26
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rehab26 import experiments as ex
from rehab26.train import TrainConfig

REPO = Path(__file__).resolve().parents[1]
SHARED = [1, 6]      # arm abduction and squat are in both datasets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", type=Path, default=REPO / "data/poses")
    ap.add_argument("--data", type=Path, default=REPO / "data/datasets")
    ap.add_argument("--out", type=Path, default=REPO / "data/results/part_c")
    ap.add_argument("--cache", type=Path, default=REPO / "data/results/part_c_sequences")
    ap.add_argument("--models", default="mlp,cnn,bigru")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--only", help="run only conditions whose name starts with this")
    args = ap.parse_args()
    if args.models == "none":      # only prepare the cached sequences
        args.only = "nothing"
    kinds, seeds = args.models.split(","), tuple(int(s) for s in args.seeds.split(","))
    config = TrainConfig(epochs=args.epochs)
    args.out.mkdir(parents=True, exist_ok=True)

    keys = [(ds, src) for ds in ("rehab24", "rehab26") for src in ("mediapipe", "instanthmr")] + [("rehab24", "mocap")]
    data = {}
    for ds, src in keys:      # the prepared sequences are cached, so parallel runs do not each re-read every pose file
        npy, csv_ = args.cache / f"{ds}_{src}.npy", args.cache / f"{ds}_{src}.csv"
        if not npy.exists():
            X, meta = ex.load_sequences(args.poses, ds, src, args.data)
            args.cache.mkdir(parents=True, exist_ok=True)
            np.save(npy, X)
            meta.to_csv(csv_, index=False)
        data[ds, src] = np.load(npy), pd.read_csv(csv_)

    def subset(key, mask_fn):
        X, meta = data[key]
        keep = mask_fn(meta).values
        return X[keep], meta[keep].reset_index(drop=True)

    jobs = []     # (name, function taking a classifier kind and returning predictions)
    def add(name, fn):
        if not args.only or name.startswith(args.only):
            jobs.append((name, fn))

    for (ds, src), (X, meta) in data.items():
        if src == "mocap":
            continue
        add(f"seen/{ds}/{src}", lambda k, X=X, m=meta: ex.run("", k, X, m, ex.repetition_folds(m), seeds, config))
        add(f"unseen/{ds}/{src}", lambda k, X=X, m=meta: ex.run("", k, X, m, ex.person_folds(m), seeds, config))
    X, meta = data["rehab24", "mocap"]
    add("pose/mocap", lambda k, X=X, m=meta: ex.run("", k, X, m, ex.person_folds(m), seeds, config))
    for src in ("mediapipe", "instanthmr"):
        for cam in (17, 18):
            Xc, mc = subset(("rehab24", src), lambda m, cam=cam: m.cam == cam)
            add(f"pose/{src}@cam{cam}", lambda k, X=Xc, m=mc: ex.run("", k, X, m, ex.person_folds(m), seeds, config))
        shared = {ds: subset((ds, src), lambda m: m.exercise_id.isin(SHARED)) for ds in ("rehab24", "rehab26")}
        for a, b in (("rehab26", "rehab24"), ("rehab24", "rehab26")):
            add(f"cross/{a}->{b}/{src}", lambda k, a=a, b=b, sh=shared: ex.run_transfer("", k, *sh[a], *sh[b], seeds, config))
        X24, m24 = shared["rehab24"]
        X26, m26 = shared["rehab26"]
        add(f"shared/{src}", lambda k, X=X24, m=m24: ex.run("", k, X, m, ex.person_folds(m), seeds, config))

        def pooled(k, X24=X24, m24=m24, X26=X26, m26=m26):
            X = np.concatenate([X24, X26])
            m = pd.concat([m24, m26], ignore_index=True)
            extra = np.arange(len(X24), len(X))
            folds = [(np.concatenate([tr, extra]), te, p) for tr, te, p in ex.person_folds(m24)]
            return ex.run("", k, X, m, folds, seeds, config)
        add(f"pooled/{src}", pooled)

    for name, fn in jobs:
        for kind in kinds:
            path = args.out / f"{name.replace('/', '__').replace('->', '_to_')}__{kind}.csv"
            if path.exists():
                continue
            t0 = time.time()
            preds = fn(kind).assign(condition=name)
            preds.to_csv(path, index=False)
            print(f"{name:40s} {kind:6s} balanced accuracy {ex.score(preds).balanced_accuracy.iloc[0]:.3f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print("PART_C_DONE", flush=True)


if __name__ == "__main__":
    main()
