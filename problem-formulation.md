# Problem Formulation

*Draft. Section 2 reflects a first literature search; "we found no study" means none turned up, not that none exists.*

## 1. Context and motivation

Demand for physiotherapy is rising while trained therapists are in short supply, so more rehabilitation happens at home with little supervision. The benefit of an exercise depends on how it is performed, not only on whether it is performed: small deviations and compensating movements reduce its effect. A patient exercising alone gets no feedback on this.

The one sensor nearly every patient already owns is a phone camera. Pose estimation can turn its video into a moving skeleton, and that skeleton can in principle be judged for correctness.

## 2. Current state and gap

**What is established**

- Pose estimation from a single ordinary camera runs in real time on consumer phones and gives joint positions in 2D or estimated 3D [1].
- Automated assessment of rehabilitation exercises from skeletons is an established field, reviewed in [2, 3]. Most deep learning methods have been tested on a small number of datasets recorded with depth sensors or motion capture, chiefly KIMORE and UI-PRMD [4, 5, 6].
- REHAB24-6 [7] provides rehabilitation exercises recorded by two cameras together with marker-based motion capture, so pose estimates can be checked against a measured reference. Its authors compare existing 2D and 3D pose estimators on it and name depth estimation as the main weakness [7, 8].
- On REHAB24-6, MediaPipe joint angles have been compared with motion capture by view and lighting, and incorrect repetitions were detected for unseen people with a balanced accuracy of only 0.58, against 0.60 when motion capture replaced the camera [9]. That work is a preprint and has not been peer reviewed.
- REHAB26-ViewAngles [10] provides correct and incorrect repetitions recorded from many patient orientations. Using MediaPipe, its authors show that camera placement changes how well correct and incorrect repetitions can be told apart, and that a well-placed 2D view often beats single-camera 3D estimation.
- The REHAB26 authors judge exercises by similarity to a few reference repetitions from the same patient [10, 11]. They argue that a universal model trained on other people does not suit rehabilitation, because each patient's safe range differs.

**What remains open**

- **Whether newer pose models change the picture.** The accuracy and viewpoint findings above were obtained with landmark-based estimators, mainly MediaPipe. Methods that fit a full body model have recently become fast enough for phones [12, 13]. We found no study that tests them on rehabilitation exercises, against motion capture or across viewpoints.
- **Where the difficulty lies.** Detection of incorrect repetitions for unseen people is weak in the one study that reports it, and barely improves with motion capture [9]. An audit of REHAB24-6 found that apparent gains from feature choices shrink or vanish under stricter evaluation [14]. This suggests the limit may be differences between people rather than pose quality, but the evidence comes from one dataset and from hand-built features, not learned sequence models.
- **Generalization across datasets.** A recent benchmark gathers many rehabilitation datasets but evaluates each one separately, and states that how well methods carry over to other populations and settings remains unclear [4]. The one cross-dataset test we found covers a single squat exercise scored on depth-sensor skeletons [15]. We found no test of a correctness classifier across two datasets of ordinary video.

## 3. Problem statement

Within camera-based monitoring of home rehabilitation, existing work has established that a single camera can yield usable skeletons, that the patient's orientation to the camera affects how well correct and incorrect repetitions can be separated, and that detecting incorrect repetitions for people the system has not seen is weak. However, it is not known what limits that judgement: the quality of the pose, the viewpoint, or differences between people. The one direct comparison suggests that even motion capture barely helps, which would place the limit outside the camera altogether, but it rests on one dataset and one simple detector. This matters because the three causes call for different remedies: a better pose model, guidance on where to put the phone, or a system fitted to each patient. This project therefore measures how much each of the three costs, using two public datasets, two pose models and motion capture as a ceiling, to show where effort on single-camera rehabilitation monitoring is best spent.

## 4. Research questions

**Headline question.** What limits single-camera judgement of exercise correctness: the pose, the viewpoint, or the person?

Each sub-question measures one candidate limit.

| | Question | Type | Expectation |
|:--|:--|:--|:--|
| **RQ1 Pose** | How close are single-camera poses to motion capture for a landmark model and a body-model method, and how much does correctness classification improve when the pose improves, up to motion capture itself? | Evaluative | The body-model method is closer to motion capture. Classification improves with pose quality, but by less than it loses to the other two limits. |
| **RQ2 Viewpoint** | How much does the patient's orientation change the poses, and how well do correct and incorrect repetitions remain separable across orientations? | Comparative | Separability varies strongly with orientation, in line with the dataset authors' finding, and less so for the body-model method. |
| **RQ3 Person** | How much does classification lose when moving from people seen in training to unseen people, and then to a different dataset, on the exercises both datasets share? | Predictive | This is the largest of the three losses. |

**Bringing them together.** The three losses are put side by side in the same unit, so the answer to the headline question is a ranking with its uncertainty.

Each outcome is informative. If the person effect dominates, that supports per-patient systems, as the REHAB26 authors argue. If pose quality dominates once a learned model is used, that contradicts the published comparison and supports investing in pose models.

## 5. Scope and assumptions

**In scope**

- Two datasets: REHAB24-6 and REHAB26-ViewAngles.
- One camera at a time.
- Three sources of pose: MediaPipe Pose as the baseline, InstantHMR as a body-model method, and motion capture as the ceiling where it exists (REHAB24-6 only).
- A binary judgement per repetition: correct or incorrect.
- For the cross-dataset step of RQ3, only the two exercises present in both datasets (arm abduction and squat).

**Out of scope**

- Multi-camera fusion.
- Clinical populations. All participants are healthy volunteers.
- Building a per-patient system. The project measures the loss that motivates one, but does not build it.
- Real-time feedback, detection of where a repetition starts and ends, and naming the specific mistake.
- Heavier pose models, left as future work.

**Assumptions**

- Motion capture is treated as the reference for pose accuracy and as the best available input, although it has errors of its own.
- The provided labels are treated as correct. If the labels themselves are inconsistent, that would look like a person effect in the results and cannot be separated from one here.
- Mistakes acted out by healthy volunteers are assumed to resemble real patients' mistakes. This is the weakest assumption and limits any clinical claim.
- "Correct" is assumed to mean the same thing in both datasets. They define it differently (a graded score with mistake types in one, a yes or no in the other), which limits how a cross-dataset result can be read.
- The three limits are measured on different data: pose against motion capture only in REHAB24-6, viewpoint only in REHAB26. The ranking therefore combines evidence from two datasets and is not a single controlled experiment.

## 6. Computational formulation

- **Input:** the sequence of joint positions for one repetition, from a pose model or from motion capture, plus which exercise it is.
- **Output:** the probability that the repetition is correct.
- **Objective:** binary classification of repetitions. The same classifiers are trained under different conditions (pose source, viewpoint, who is held out), and the quantity of interest is the change in performance between conditions, not the performance itself.
- **Constraints:** few participants (5 and 10), a few thousand repetitions in total, unequal numbers of correct and incorrect repetitions, and different skeleton layouts between pose models and motion capture.

A model that scores well on this classification task has not thereby solved the domain problem. Good accuracy on healthy volunteers acting out mistakes shows feasibility, not clinical usefulness.

## 7. Evaluation and success criteria

| Question | Measure | Compared against |
|:--|:--|:--|
| RQ1 Pose | Distance between estimated and motion-capture joints, in 2D and 3D, split by camera, lighting and exercise. Balanced accuracy of the same classifier on MediaPipe, InstantHMR and motion-capture input | The two pose models against each other; motion capture as the ceiling; the published 0.58 and 0.60 [9] |
| RQ2 Viewpoint | Change in pose with orientation; separability and balanced accuracy per orientation | The frontal view; the best orientation; the dataset authors' reported results [10] |
| RQ3 Person | Balanced accuracy when test people were seen in training, when they were not, and when they come from the other dataset | A majority-class guess; each step against the one before |
| Headline | The three losses in balanced-accuracy points, with intervals | Each other |

**Rules that apply throughout**

- Except in the one condition that deliberately tests on seen people, test people never appear in training.
- Results are reported with their spread across people and random seeds, since the number of people is small.
- Balanced accuracy is the main measure, because correct and incorrect repetitions are unequal in number.

**The project succeeds if** the three losses are measured well enough to rank them, or to say honestly that they cannot be ranked. It does not depend on reaching a particular accuracy.

## 8. Expected contribution

- A ranking of what limits single-camera correctness judgement (pose, viewpoint or person), with learned sequence models in place of the hand-set joint-angle ranges used in the one earlier comparison.
- A like-for-like comparison of a landmark model and a body-model method on rehabilitation movements, measured against motion capture.
- A check of whether the published viewpoint effect holds for a different class of pose model.
- A first estimate of how much of a correctness classifier's performance survives a change of dataset.

This is an evaluation study, not a new method. Its value is in showing where effort on single-camera rehabilitation monitoring is best spent.

## References

Files are in `docs/papers/` unless marked otherwise.

1. Bazarevsky et al. *BlazePose: On-device Real-time Body Pose Tracking.* arXiv:2006.10204, 2020.
2. Liao, Vakanski, Xian, Paul, Baker. *A Review of Computational Approaches for Evaluation of Rehabilitation Exercises.* arXiv:2003.08767, 2020.
3. Hakim. *A Comprehensive Review of Skeleton-based Movement Assessment Methods.* arXiv:2007.10737, 2020.
4. Ismail-Fawaz, Devanne, Berretti, Weber, Forestier. *A Standardized Benchmark for Skeleton-Based Rehabilitation Assessment Using Deep Learning.* arXiv:2507.21018, 2025.
5. Capecci et al. *The KIMORE Dataset.* IEEE Trans. Neural Systems and Rehabilitation Engineering 27(7), 2019. Not downloaded: paywalled.
6. Vakanski, Jun, Paul, Baker. *A Data Set of Human Body Movements for Physical Rehabilitation Exercises.* Data 3(1), 2018.
7. Černek, Sedmidubsky, Budikova. *REHAB24-6: Physical Therapy Dataset for Analyzing Pose Estimation Methods.* SISAP 2024, doi:10.1007/978-3-031-75823-2_2. Not downloaded: paywalled.
8. Černek, Sedmidubsky, Budikova. *Pose Estimation Analysis and Fine-Tuning on the REHAB24-6 Rehabilitation Dataset.* Information Systems, 2025, doi:10.1016/j.is.2025.102579. Not downloaded: paywalled.
9. Katikar, Bhand, Khanuja, Rana. *Arogya: Interpretable Joint-Angle Templates for Camera-Based Assessment of Home Rehabilitation Exercises.* Research Square preprint rs-11822923, 2026.
10. Jánošová, Lang, Budikova, Sedmidubsky. *Impact of Patient Orientation in Single- and Multi-View Camera Environments for AI-based Rehabilitation Monitoring.* arXiv:2609.35726, 2026.
11. Jánošová, Budikova, Sedmidubsky. *Personalized Similarity Models for Evaluating Rehabilitation Exercises from Monocular Videos.* SISAP 2024, doi:10.1007/978-3-031-75823-2_7. Not downloaded: paywalled.
12. Adjel, Chalabi, Bonnet. *InstantHMR: Real-Time Human Mesh Recovery on Your Phone.* arXiv:2611.09195, 2026.
13. *SAM 3D Body: Robust Full-Body Human Mesh Recovery.* arXiv:2602.15989, 2026. The body model both use is described in *MHR: Momentum Human Rig*, arXiv:2511.15586.
14. Chen, Yu, Zhang, Ye. *When Does Exercise-Specific Joint Selection Help? An Audit of Evaluation and Control Design.* arXiv:2610.01188, 2026.
15. Zheng et al. *PhaseAware: Interpretable Human-in-the-Loop Rehabilitation Scoring with Boundary Monitoring.* arXiv:2607.20237, 2026.
