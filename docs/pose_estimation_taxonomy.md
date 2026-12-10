# Markerless motion capture: taxonomy

**Markerless motion capture** is the clinical and biomechanics term for measuring human movement from
video without markers. The computer-vision literature describes the methods along several independent
axes. A given model takes one value on each.

The terms below are standard. Arranging them as six axes, and the pipeline as nine tasks, is a summary
made for this project, not a published scheme; cite a survey for the taxonomy in formal writing.

## The axes

### 1. Output

| Term | Meaning |
|:--|:--|
| 2D human pose estimation | Joint positions in the image, in pixels |
| 3D human pose estimation | Joint positions in 3D space |
| Human mesh recovery (HMR) | A full 3D body surface with shape and joint rotations; also called human pose and shape estimation |
| Whole-body / expressive | Any of the above extended to hands and face |

### 2. Person detection (mainly 2D)

| Term | Meaning |
|:--|:--|
| Top-down | Detect each person first, then find joints inside the box |
| Bottom-up | Find all joints in the image, then group them into people |

### 3. How 3D is obtained

| Term | Meaning |
|:--|:--|
| Direct estimation | 3D predicted straight from the image |
| 2D-to-3D lifting | 2D joints found first, then lifted to 3D by a second model |
| Model-based | A parametric body model is fitted, so the result must be a plausible body |
| Triangulation | 3D computed geometrically from two or more calibrated views |

### 4. Input

| Term | Meaning |
|:--|:--|
| Image-based | One frame at a time |
| Video-based / temporal | A sequence of frames, using motion for consistency |

### 5. Cameras

| Term | Meaning |
|:--|:--|
| Monocular | One camera |
| Multi-view | Two or more cameras |

### 6. Coordinate frame

| Term | Meaning |
|:--|:--|
| Camera-space | Positions relative to the camera |
| World-space / world-grounded / global | Positions in a fixed frame, consistent as the camera or person moves |

## Example models

Models often span more than one value (MediaPipe outputs both 2D and 3D; mesh models also give keypoints).

| Kind | Examples |
|:--|:--|
| 2D keypoint detectors | OpenPose, HRNet, ViTPose, RTMPose, MoveNet, YOLO pose, MediaPipe Pose |
| 2D-to-3D lifters | VideoPose3D, MotionBERT |
| Image-based mesh recovery | HMR 2.0, TokenHMR, CameraHMR, NLF, PromptHMR, SAM 3D Body, Fast SAM 3D Body |
| Video-based, world-space mesh recovery | WHAM, TRAM, GVHMR, DuoMo |
| Multi-view | Triangulation toolkits (OpenCap, Pose2Sim); learned fusion (RUMPL) |

## The two models used in this project

| Axis | MediaPipe Pose | SAM 3D Body |
|:--|:--|:--|
| Output | 2D and 3D keypoints | Human mesh, with keypoints derived from it |
| Person detection | Top-down | Top-down; handles several people, one box each |
| How 3D is obtained | Direct estimation | Model-based |
| Input | Image-based | Image-based |
| Cameras | Monocular | Monocular |
| Coordinate frame | Camera-space | Camera-space |
| Design goal | Real-time, on-device | Accuracy and robustness |

They differ in output and in how 3D is obtained, and match on everything else. The dataset paper's
two-camera methods (best-view pair, merged 3D, triangulation, RUMPL) are multi-view.

## The tasks inside a pipeline

The axes describe a method from the outside. Inside, markerless motion capture is a chain of separate
tasks. Each model covers some of them, as separate components or folded into one network, and leaves the
rest to other models or to the application. Like the axes, this breakdown is a working summary, not a
published scheme.

| # | Task | What it answers | Image, video, or both |
|:--|:--|:--|:--|
| 1 | Person detection | Where is each person in the frame? | Image |
| 2 | Tracking | Which person is which from frame to frame? | Video |
| 3 | 2D keypoint estimation | Where are the joints in the image? | Image; video optional for stability |
| 4 | Depth recovery | Where are the joints in 3D, relative to the camera? | Both: from one image, or from 2D joints over time (lifting) |
| 5 | Body shape and pose fitting | What full body, with proportions and joint rotations, explains the image? | Both; shape is steadier when shared across a video |
| 6 | Camera intrinsics estimation | What is the lens's field of view? | Image |
| 7 | World-frame estimation | Which way is down, and how is the camera placed and moving? | Gravity and ground: image. Camera motion and the person's path: video |
| 8 | Temporal smoothing | What motion is consistent across frames, including through occlusions? | Video |
| 9 | Kinematics | What are the joint angles and movement measures? | Either; computed from the output of 3 to 8 |

Tasks 1 to 3 work in the image. Tasks 4 to 7 recover what one camera does not record. Task 8 uses time to
clean up. Task 9 is what the application consumes.

Anything about a single moment (1, 3, 6, and single-frame versions of 4 and 5) can be image-based. Anything
about identity, motion or consistency (2, 8, the motion half of 7) requires video. This is why world-space
methods are nearly always video-based, while video-based methods are not always world-space (lifters use
time to improve depth but stay relative to the camera).

### Which model does which

The lifter and video world-space columns are the typical case, not checked paper by paper.

| Task | MediaPipe Pose | SAM 3D Body | Lifters (MotionBERT) | Video world-space (WHAM, GVHMR) |
|:--|:--|:--|:--|:--|
| 1 Detection | Built in | Separate helper model | Separate | Separate |
| 2 Tracking | Light, in video mode | No | Assumed given | Separate |
| 3 2D keypoints | Yes | Yes, derived from the mesh | From a separate 2D model | From a separate 2D model |
| 4 Depth | Yes, direct | Through task 5 | Yes, its main job | Through task 5 |
| 5 Shape and pose | No | Yes, its main job | No, usually | Yes |
| 6 Intrinsics | No | Separate helper model | No | Assumed or estimated |
| 7 World frame | No | No | No | Yes, its main job |
| 8 Smoothing | Light filter in video mode | No | Yes, implicitly | Yes |
| 9 Kinematics | No | Joint rotations come with the body model | No | Joint rotations come with the body model |

Models differ mostly in how far down the list they go: MediaPipe stops at 4, SAM 3D Body at 5, and the
video world-space models reach 7 and 8.

### How this project filled the gaps

| Task | MediaPipe poses | SAM 3D Body poses |
|:--|:--|:--|
| 1 Detection | Done by MediaPipe in the dataset authors' run | Box built from MediaPipe's landmarks |
| 2 Tracking | Not needed, one person | Not needed |
| 3 to 5 | From the model | From the model |
| 6 Intrinsics | Not used | Not confirmed; check the extraction script |
| 7 World frame | Hip alignment, a partial hand-made version | The same |
| 8 Smoothing | Whatever the authors' settings applied | None; the source of frame-to-frame jumps |
| 9 Kinematics | Joint-angle features computed here | Joint-angle features computed here from keypoints, not the model's own rotations |

- Hip alignment stands in for task 7 and nothing stands in for task 8. These are what a video-based
  world-space model would supply.
- SAM 3D Body's own joint rotations (task 9) were not used. Trying them as features is a cheap experiment.

## The typical end-user setting

A patient at home, or most people filming themselves, can offer one phone on a stand or shelf. That fixes
how the data is captured, and the capture constraints then decide which parts of the taxonomy remain open.

### What the setting fixes

| Constraint | Why |
|:--|:--|
| One camera | A second camera needs extra hardware, space and synchronization |
| No calibration | The user will not measure the lens or the camera's position |
| Uncontrolled viewpoint | The user places the camera roughly and stands roughly; the angle varies between sessions |
| Video is available | A phone records video, so both single frames and sequences can be used |
| Limited compute | Live feedback must run on the phone; a heavier model means processing after the session |

### What that does to each axis

| Axis | Effect | What remains |
|:--|:--|:--|
| Cameras | **Fixed** | Monocular only |
| How 3D is obtained | **Narrowed** | Triangulation is ruled out; direct estimation, lifting and model-based remain |
| Coordinate frame | **Narrowed in what is given, not in what can be estimated** | The raw output is camera-space. World-space can still be estimated from one video by video-based methods. Nothing can be measured against the room |
| Input | Open | Image-based or video-based |
| Output | Open | Keypoints or mesh, in 2D or 3D |
| Person detection | Open, and mostly irrelevant | One person in view, so top-down is the natural choice |

The coordinate frame is a property of what a method outputs, not of what the camera records. One camera
does not force camera-space results: a fixed phone already gives a frame that stays still, and video-based
world-space methods recover the direction of gravity and the person's path from a single video. What the
end user cannot supply is anything that pins the result to the room independently, such as a second view
or a measured camera position.

### Models still open in this setting

The user supplies only the video. Every other axis describes what a method computes from it, so a
world-space method is still usable: it estimates the room frame from the single video, with nothing from
the user to confirm it.

Ruled out: triangulation toolkits (OpenCap, Pose2Sim) and learned multi-view fusion (RUMPL), which need
two or more cameras, and depth-sensor tracking (Kinect), which needs special hardware.

| Model | Output | How 3D is obtained | Input | Coordinate frame | Live on a phone? |
|:--|:--|:--|:--|:--|:--|
| MoveNet, YOLO pose, RTMPose | 2D keypoints | None | Image | Image only | Yes |
| ViTPose, HRNet | 2D keypoints | None | Image | Image only | No, heavier |
| MediaPipe Pose | 2D and 3D keypoints | Direct estimation | Image | Camera-space | Yes |
| VideoPose3D, MotionBERT | 3D keypoints | Lifting from a 2D detector | Video | Camera-space | Plausibly, with a light 2D detector |
| HMR 2.0, TokenHMR, CameraHMR, NLF | Body mesh | Model-based | Image | Camera-space | No |
| SAM 3D Body | Body mesh | Model-based | Image | Camera-space | No |
| Fast SAM 3D Body, InstantHMR | Body mesh | Model-based | Image | Camera-space | Claimed near real time or on-phone |
| WHAM, TRAM, GVHMR, DuoMo | Body mesh | Model-based | Video | World-space, estimated | No |

Three groups, by what they offer the application:

- **Live but shallow:** lightweight 2D detectors and MediaPipe. Immediate feedback, weak or no depth, so
  sensitive to viewpoint. The dataset paper works here.
- **Accurate but offline:** image-based mesh recovery. Reliable depth, so viewpoint matters much less.
  Suited to reviewing a recorded session. The fast variants aim to bring this depth to live speeds.
- **Smooth and room-fixed, but heaviest:** video-based world-space recovery. Addresses frame-to-frame jumps
  and gives a frame that does not depend on the camera.

This project tests one model from each of the first two groups. The "live on a phone" column and the
coordinate frames are the typical case from general knowledge, not measured or checked against each paper.

### Speed and where it runs

The setting fixes the camera but not where the pose model runs. There are two options.

| Where | What it allows | What it costs |
|:--|:--|:--|
| On the phone | Feedback during the movement; video never leaves the device | Only small models fit |
| On a GPU (the patient's computer or a server) | Larger models | Extra hardware or an upload; video may leave the home; feedback is delayed |

A phone records 30 frames per second. A method is called **live** here if it keeps up with the camera on
the phone, and **after the session** if it needs a GPU.

| Group | Example | Reported speed | Phone | GPU |
|:--|:--|:--|:--|:--|
| 2D keypoint detectors | MoveNet | 34 to 51 frames per second in a phone browser | Live | Yes |
| 2D keypoint detectors | RTMPose (small, medium) | 70+ and 35+ frames per second on a 2020 phone chip | Live | Yes |
| Keypoint models with depth | MediaPipe Pose | About 22 to 32 frames per second natively on a 2020 phone | Live | Yes |
| 2D-to-3D lifters | VideoPose3D, MotionBERT | No figure found | Unknown | Yes |
| Image-based mesh recovery | SAM 3D Body | About 6 frames per second on a laptop GPU, measured in this project (body only, person box supplied) | No | After the session |
| Image-based mesh recovery | Fast SAM 3D Body | 6.5 frames per second against 0.6 for the original, in its authors' setup | No | After the session |
| Image-based mesh recovery | InstantHMR | 5.5 ms per person on a 2023 phone's neural processor; 30 frames per second in its authors' phone app | Live, as claimed | Yes |
| Video-based mesh recovery | WHAM, GVHMR | No figure found | No | After the session |

Only the SAM 3D Body row was measured here. The others are figures reported by each model's authors or by
third-party benchmarks, on different devices and software, so they show which side of live a model falls
on and are not comparable with each other. InstantHMR was released this month and its figures are its
authors' own.

Of the two models this notebook tests, MediaPipe is live on a phone and SAM 3D Body is an
after-the-session method that needs a GPU.

Sources for the reported speeds, to be read before citing: the RTMPose paper (arXiv:2303.07399) for its
phone-chip figures; third-party 2026 benchmark write-ups for MoveNet and MediaPipe on a Pixel 5 and
iPhone 12; the Fast SAM 3D Body paper (arXiv:2603.15603); the InstantHMR paper (arXiv:2611.09195).

### What this leaves as the real choices

- **Output and how 3D is obtained.** With one view, depth has to be inferred, so this is where pose quality
  is won or lost. It is the choice this project tests: direct estimation (MediaPipe) against model-based
  mesh recovery (SAM 3D Body).
- **Image-based or video-based.** Video-based methods can smooth out glitches and recover a consistent
  frame, at more compute.
- **Live or after the session.** This follows from compute and decides which models are candidates at all.

### What the setting demands of any method

- **Robustness to viewpoint**, because the camera angle cannot be controlled. This can come from reliable
  3D, from a body-centred or world-space frame, or from features that do not depend on the frame, such as
  joint angles.
- **Robustness to self-occlusion**, because one view always hides part of the body.

This is the setting both parts of the project address. The dataset paper answers it by telling the user
where to stand; this project asks how much of that requirement a better monocular pose model removes.

## Status as of November 2026

- SAM 3D Body (CVPR 2026) is the reference point for image-based mesh recovery. The evidence is mostly the
  authors' own benchmarks; one independent paper from May 2026 calls it the state of the art.
- Faster variants exist: Fast SAM 3D Body reports about an 11x speedup at similar error, and InstantHMR
  targets real-time use on a phone. These figures come from abstracts and should be checked before citing.
- Video-based, world-space mesh recovery is the most active area, and the natural next step for removing
  frame-to-frame jumps.

## Sources to read before citing

- Yang et al., *SAM 3D Body: Robust Full-Body Human Mesh Recovery*, CVPR 2026.
- *Fast SAM 3D Body: Accelerating SAM 3D Body for Real-Time Full-Body Human Mesh Recovery*, arXiv:2603.15603.
- *InstantHMR: Real-Time Human Mesh Recovery on Your Phone*, arXiv:2611.09195.
- *Video-Based Markerless Motion Capture for Clinical and Rehabilitation Biomechanics: A PRISMA-ScR Scoping
  Review*, arXiv:2609.18667. A candidate source for the taxonomy and for Related Work.
- Jánošová, Lang, Budikova, & Sedmidubsky, *Impact of Patient Orientation in Single- and Multi-View Camera
  Environments for AI-based Rehabilitation Monitoring*, arXiv:2609.35726.
