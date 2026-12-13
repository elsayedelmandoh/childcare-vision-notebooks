# Childcare vision

Four computer-vision tasks around watching over a child: who is in the room, what they
are doing, how they look, and what they are wearing. The notebooks that worked the
problems out are still here as the record; `src/childcare_vision` is the part that runs,
with one entry point per task.

## Contents

- [Demo](#demo)
- [What runs](#what-runs)
- [Results](#results)
- [Setup](#setup)
- [How to run each task](#how-to-run-each-task)
- [The notebooks](#the-notebooks)
- [What the numbers mean](#what-the-numbers-mean)
- [Sample media](#sample-media)
- [Limits](#limits)
- [Licence and third-party models](#licence-and-third-party-models)
- [Contributing](#contributing)
- [Author](#author)

## Demo

[![The four entry points running in a terminal, with their output.](docs/media/demo-poster.png)](docs/media/demo.mp4)

Also on YouTube: [childcare-vision-notebooks — Childcare vision notebooks demo](https://youtu.be/bXycPbI0gMg).

Twenty-three seconds of the four entry points running on the sample media, with the
output they print: nine kids and two caregivers in the clip, `playing` at 0.82, `happy`
at 0.99 for the face, a `Dress` at 26% coverage and a 0.372 cosine against a second
dress, then the figure being rebuilt. The recording is the real terminal session,
captured through a pty with its own output and timing and encoded to h264; there is no
desktop on the machine that built it, so it is the terminal rather than a window manager.
The poster frame is the last frame of the same run.

There is no hosted demo. The
[project page on Hugging Face](https://huggingface.co/spaces/elsayedelmandoh/childcare-vision-notebooks)
is a static overview of the repository, not a running app; the four commands under
[How to run each task](#how-to-run-each-task) are how you run it.

## What runs

| Task | Entry point | Model | Input | Output |
| --- | --- | --- | --- | --- |
| Kids and caregivers | `childcare-detect` | [YOLOv8n](https://docs.ultralytics.com/models/yolov8/), fine-tuned here on the [nursery dataset](https://universe.roboflow.com/guardian-angel/nursery_project/dataset/1) | image or clip | boxes, per-class counts, annotated frame |
| Activity | `childcare-activity` | [R2Plus1D-18](https://pytorch.org/vision/stable/models/generated/torchvision.models.video.r2plus1d_18.html) action recogniser, trained on [Kinetics-400](https://arxiv.org/abs/1705.06950), read on a person crop | clip or frame | activity group plus the top Kinetics classes |
| Facial expression | `childcare-emotion` | [YuNet](https://github.com/opencv/opencv_zoo) face detector, [ViT expression classifier](https://huggingface.co/trpakov/vit-face-expression) | image or clip | per-face expression, per-track state, per-window state |
| Clothing | `childcare-clothing` | [SegFormer B2](https://huggingface.co/mattmdjaga/segformer_b2_clothes) trained on ATR clothing classes, from the [SegFormer paper](https://arxiv.org/abs/2105.15203), plus ResNet50 features | one image, optionally a second to compare | garment masks, coverage, cosine similarity |

Every task takes `--image` or `--clip`, writes its annotated output and a JSON file with
`--out`, and prints a short summary. `--json` prints the whole result instead.

## Results

![The four tasks run on the sample media: kids and caregivers detected, an activity read from a clip, a face classified, and a dress segmented.](docs/figures/fig-results.png)

Every panel above is an output of a real run on the files in `samples/`, not a mock-up:

- **Kids and caregivers** — a held-out validation frame from the training dataset. Six
  kids and one caregiver, all found.
- **Activity** — an 8 second clip of children playing. The box is the person crop the
  action model reads; on that crop it answers `playing cricket` at 0.80, which maps to the
  `playing` group. On the uncropped frame the same model manages only 0.27 for its top
  class, which is why the crop is the default.
- **Facial expression** — the face detector finds one face and the classifier answers
  `happy` at 0.99. On `samples/images/crying_girl.jpg` the same pipeline answers `sad` at
  0.99.
- **Clothing** — the dress is segmented and covers 26% of the frame; the right panel is the
  class map underneath the photograph.

The comparison pass, run on two different dresses, returns a cosine of 0.372 between the
two `Dress` regions.

Reproduce the figure with:

```bash
python scripts/run_demo.py
python scripts/make_figure.py
```

## Setup

Python 3.10 or newer. On a machine without a GPU, install the CPU wheels of torch first,
then the rest:

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins every version this was built and verified with. The detector
weights ship in `models/`, so nothing else has to be downloaded to run the detection task.
The other three tasks pull their pretrained weights on first use and cache them outside
the repository: the [expression classifier](https://huggingface.co/trpakov/vit-face-expression)
and the [clothing segmenter](https://huggingface.co/mattmdjaga/segformer_b2_clothes) from the
Hub, the [action recogniser](https://pytorch.org/vision/stable/models/generated/torchvision.models.video.r2plus1d_18.html)
from torchvision.

## How to run each task

Detect kids and caregivers:

```bash
childcare-detect --image samples/images/nursery_playroom.jpg --out out/
childcare-detect --clip samples/clips/children_playing.mp4 --out out/
```

Read an activity:

```bash
childcare-activity --clip samples/clips/children_playing.mp4 --out out/
childcare-activity --image samples/images/classroom_blocks.jpg --no-crop
```

Classify expressions:

```bash
childcare-emotion --image samples/images/smiling_woman.jpg --out out/
childcare-emotion --clip samples/clips/children_playing.mp4 --window 30 --out out/
```

Segment clothing, then compare two images:

```bash
childcare-clothing --image samples/images/uzbek_dress.jpg --out out/
childcare-clothing --image samples/images/uzbek_dress.jpg --compare samples/images/dress_dover.jpg
```

Each command writes `out/<task>.json` and an annotated PNG. The JSON carries the same
numbers as the summary line, plus every detection, window and garment behind them.

Fine-tune an activity classifier on your own frame folders, the way the notebook did:

```bash
python -m childcare_vision.activity.train --data frames --epochs 10
```

Retrain the detector:

```bash
cat docs/training.md
```

## The notebooks

The four notebooks stay where they were, as the record of the work:

| Folder | Notebook | What it covers |
| --- | --- | --- |
| `Activity Recognition` | `activity_recognition.ipynb` | frame extraction, face crops, ResNet50 fine-tuned on two classes |
| `Feelings Recognition` | `feelings_recognition.ipynb` | the plan for expression recognition, with the 30 second window |
| `clothing_segmentation` | `clothing.ipynb`, `similarity.ipynb` | person crops, ResNet50 features, cosine similarity; segmentation notes |
| `kids_and_Caregivers_recognition` | `kids_and_caregivers_recognition_yolov8.ipynb` | Roboflow dataset, YOLOv8s training, detection plus EfficientNet classification |

## What the numbers mean

Two sets of numbers are in this repository and they come from different runs. The
notebooks' numbers are what those notebooks printed when they were written:

| Run | Model | Setting | Result |
| --- | --- | --- | --- |
| `activity_recognition.ipynb` | ResNet50, two classes | 10 epochs | 86.59% test accuracy |
| `kids_and_caregivers_recognition_yolov8.ipynb` | YOLOv8s | 20 epochs, 640 px | precision 0.974, recall 0.974, mAP50 0.9899, mAP50-95 0.6893 |
| Detector shipped here | YOLOv8n | 20 epochs, 416 px, one CPU core | precision 0.947, recall 0.873, mAP50 0.942, mAP50-95 0.639 |

The shipped detector is smaller and shorter than the notebook's, because the notebook's
weights were not in the repository and the training had to run on one CPU core. Its
numbers come from the same 14 validation images of the [nursery dataset](https://universe.roboflow.com/guardian-angel/nursery_project/dataset/1), and `docs/training.md` has the command.
The activity, expression and clothing pipelines use pretrained models and report no
accuracy of their own: there is no labelled evaluation set for those tasks in this
repository, and inventing one would be worse than saying so.

## Sample media

`samples/` holds seven public images and one eight second clip, all with a licence that
allows reuse: Wikimedia Commons files under CC0, CC BY 2.0, CC BY 2.5 and CC BY-SA 4.0,
plus one validation frame from the CC BY 4.0 [nursery dataset](https://universe.roboflow.com/guardian-angel/nursery_project/dataset/1). `samples/SOURCES.md` lists
every file with its source page and licence. `nursery_playroom.jpg` is a validation frame
the detector never trained on; the other images are unrelated to the training data and are
there so each task can be run without downloading anything.

## Limits

- The activity model is trained on Kinetics-400, not on children. Its label map to
  childcare activities is a fixed hand-written list in `src/childcare_vision/activity/labels.py`,
  and any Kinetics class not on that list shows up only in the raw top-k. Treat the group
  as a hint, not a decision.
- Activity on a single frame repeats that frame to fill the 16-frame window. The model
  reads motion, so a still is weak evidence and the output says so.
- Expression recognition rolls seven classifier outputs into happy, neutral and sad with a
  fixed mapping: surprise counts as neutral, and anger, disgust and fear count as sad.
  Faces smaller than about 40 pixels, turned away, or partly hidden are missed.
- Face identity across frames is matched by box overlap only. There is no re-identification,
  so a child who leaves the frame and comes back gets a new track.
- Clothing uses the 18 ATR classes. Shoes are split into left and right, and a garment the
  segmenter does not know is simply not reported. The similarity pass is cosine distance
  between pooled ResNet50 features, which is a ranking aid, not a calibrated score.
- The detector was trained on 58 images from one nursery. It will not transfer to a
  different room, camera height or age group without more data.
- Everything runs on CPU in seconds per image; nothing here is real-time.

## Licence and third-party models

This repository is MIT licensed; see [LICENSE](LICENSE). That covers the code, the
notebooks and the documentation.

The models and media carry their own terms, and two of them matter if you reuse this:

- The fine-tuned detector `models/kids_caregivers_yolov8n.pt` was trained with
  [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is
  **AGPL-3.0**. The weights inherit that licence, and so does anything built with them
  under Ultralytics' terms; a commercial use needs Ultralytics' enterprise licence.
- The clothing segmenter [mattmdjaga/segformer_b2_clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes)
  marks its licence as "other" without naming one. Check the model card before using it
  outside personal work.

The expression classifier [trpakov/vit-face-expression](https://huggingface.co/trpakov/vit-face-expression)
is Apache-2.0, the YuNet face detector from [opencv_zoo](https://github.com/opencv/opencv_zoo)
is Apache-2.0, and the R2Plus1D-18 weights come with torchvision (BSD-3-Clause). The
sample images and clip are listed with their sources and licences in
[samples/SOURCES.md](samples/SOURCES.md).

## Contributing

Issues and pull requests are welcome. Keep a change runnable: if it adds a model, add the
entry point, the pinned requirement and one sample it works on.

## Author

Developed by

* Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
