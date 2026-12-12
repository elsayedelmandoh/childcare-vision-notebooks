# Childcare vision notebooks

Computer-vision notebooks around watching over a child: who is in the room, what they are doing, how they look and what they are wearing.

## Figure

![The four tasks, the model behind each one, and the numbers the notebooks printed.](docs/figures/fig-childcare-vision.png)

The four tasks with their models and their measured numbers: the activity model at 86.59% test accuracy with ResNet50 fine-tuned on two classes, and the kids and caregivers detector at mAP50 0.9899, precision 0.9736, recall 0.9740 and mAP50-95 0.6893 with YOLOv8s. The feelings notebook carries the test plan and no model, and the clothing notebook produces feature comparisons without a metric, so both say none.

## The four notebooks

| Folder | Notebook | What it covers |
| --- | --- | --- |
| `Activity Recognition` | `activity_recognition.ipynb` | Recognising what a person is doing from video or frames |
| `Feelings Recognition` | `feelings_recognition.ipynb` | Recognising facial expression |
| `clothing_segmentation` | `clothing.ipynb`, `similarity.ipynb` | Segmenting clothing, then comparing items for similarity |
| `kids_and_Caregivers_recognition` | `kids_and_caregivers_recognition_yolov8.ipynb` | Detecting children and caregivers with YOLOv8 |

Each notebook is self-contained and expects its own dataset and weights locally. No trained model files, app or serving code are in the repository yet: this is the modelling work.

## Author

Developed by

* Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
