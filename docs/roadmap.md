# Roadmap

Written 2026-11-19. Deadlines: final presentation Dec 1 and 3, final report Dec 10.

## Where the project is going

The dataset paper (Jánošová et al., 2026) shows that camera placement and a second camera change how well
exercise errors can be separated, using MediaPipe poses and a model personalized to each participant. This
project asks the follow-up questions:

1. **Better poses instead of better placement.** Does a stronger single-camera pose model (SAM 3D Body)
   shrink the gap between camera viewpoints, and how does it compare with combining two views?
2. **Unseen people.** How well can correctness be judged for someone the model has never seen, and how much
   does knowing a little about them (per-recording normalization) help?
3. **More data, if time allows.** Does it carry over to other people and exercises in a second dataset?

## For the capstone (by Dec 10)

- [x] Finish SAM 3D Body pose extraction for all exercises and participants.
- [x] Run `notebooks/06_sam3d_all_exercises.ipynb`: MediaPipe vs SAM 3D Body on all three exercises, with
      accuracy by exercise, viewing angle and error type, and one camera against two (averaged
      predictions). Write its findings.
- [x] `capstone.ipynb` scope, data and Part A (separability). The notebook is scoped to the end-user
      setting: one uncalibrated phone camera, viewpoint not controlled
      (see `docs/pose_estimation_taxonomy.md`).
- [x] Pose extraction for three more models (RTMPose, MotionBERT, InstantHMR), giving five models and eight
      pose sources.
- [x] `capstone.ipynb` Part A (agreement across cameras, models and time) and Part B (separability on all
      eight pose sources, ending in a template-based detector scored as accuracy).
- [x] `capstone.ipynb` Part C (generalization): seen person, unseen person with and without per-session
      normalization, model and pose source chosen from the development participants, one evaluation on the
      held-out participant, viewpoint and error analysis, conclusions.
- [ ] Applied demonstration on a new phone recording (placeholder in C9).
- [ ] Related Work section, at least three papers.
- [ ] Presentation and final report.

## Follow-up work (after the capstone)

- **Separability analysis.** Done as Part A of `capstone.ipynb`: the dataset paper's method rebuilt,
  checked against its published MediaPipe table, and rerun with SAM 3D Body. Triangulation, RUMPL and
  YOLO26 were left out.
- **Personalized to stranger.** Put the paper's personalized setting, per-recording normalization and the
  fully unseen setting on one scale.
- **Second dataset.** The Zenodo record says this dataset continues record 13305825, believed to be
  REHAB24-6 from the same group (to be confirmed). If it has motion-capture ground truth, it also allows
  checking SAM 3D Body's joint angles against a reference, which this dataset cannot.

## Decided against

- **Replacing the labels with angle thresholds from the clinical literature.** The labels already come from
  a physiotherapist, and thresholds computed from estimated poses would be circular. The clinical criteria
  are better used as a rule-based baseline to compare the learned models against.
- **A classifier on raw video.** Five participants are too few; a pixel model would most likely memorize
  people and backgrounds. Future work.

## Caveats to carry into the report

- Per-recording normalization needs several unlabeled repetitions from the new person and benefits from the
  dataset's even mix of correct and incorrect repetitions.
- SAM 3D Body runs at about 0.17 s per frame on a laptop GPU; MediaPipe runs live on a phone.
- The person box for SAM 3D Body comes from MediaPipe's landmarks.
- Five participants in total, one of them held out.
