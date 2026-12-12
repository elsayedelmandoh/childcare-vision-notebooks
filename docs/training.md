# Training the kids and caregivers detector

The notebook trained YOLOv8s for 20 epochs and printed mAP50 0.9899 on the 14 validation
images. Those weights are not in the repository. The weights that ship here were trained
the same way, smaller and shorter, so that the repository contains a detector that runs:

```bash
python -c "
from roboflow import Roboflow
rf = Roboflow(api_key='<your key>')
rf.workspace('guardian-angel').project('nursery_project').version(1).download('yolov8', location='data/nursery')
"

yolo detect train model=yolov8n.pt data=data/nursery/data.yaml \
  epochs=20 imgsz=416 batch=8 device=cpu workers=0 seed=0 plots=False \
  project=runs name=kids
```

Measured on the same 14 validation images (107 instances of kids and caregivers), last
epoch:

| Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- |
| 0.947 | 0.873 | 0.942 | 0.639 |

For comparison, the notebook's YOLOv8s run on the same validation split printed
0.974 / 0.974 / 0.9899 / 0.6893. The smaller model is weaker, which is expected: it is
roughly a third of the parameters, trained at 416 px instead of 640 px on one CPU core.

The trained weights are copied to `models/kids_caregivers_yolov8n.pt`:

```bash
cp runs/kids/weights/best.pt models/kids_caregivers_yolov8n.pt
```

## Dataset

`guardian-angel/nursery_project`, version 1, 72 images split 58 train / 14 validation,
two classes (`kids`, `caregiver`), CC BY 4.0, published at
<https://universe.roboflow.com/guardian-angel/nursery_project/dataset/1>.

The notebook hard-codes an API key for this workspace in plain text. It has been replaced
by an environment variable in the notebook and in this guide; treat the old key as
exposed, because it is in the git history.
