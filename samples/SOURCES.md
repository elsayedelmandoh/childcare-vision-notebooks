# Where the sample media comes from

Every file in `samples/` is a public file with a licence that allows reuse. Nothing here
is from the nursery the detector was trained on, except `nursery_playroom.jpg`, which is a
held-out validation frame from the public dataset and is labelled as such.

## Images

| File | Source | Licence |
| --- | --- | --- |
| `classroom_blocks.jpg` | [Children play with blocks while an adult sits with them in a classroom](https://commons.wikimedia.org/wiki/File:Children_play_with_blocks_while_an_adult_sits_with_them_in_a_classroom.jpg), Wikimedia Commons | CC BY 2.0 |
| `learning_together.jpg` | [Learning Together](https://commons.wikimedia.org/wiki/File:Learning_Together.jpg), Wikimedia Commons | CC BY-SA 4.0 |
| `smiling_woman.jpg` | [Smiling woman holding a cup and a bottle of beer](https://commons.wikimedia.org/wiki/File:Smiling_woman_holding_a_cup_and_a_bottle_of_beer.jpg), Wikimedia Commons | CC BY-SA 4.0 |
| `crying_girl.jpg` | [Crying-girl](https://commons.wikimedia.org/wiki/File:Crying-girl.jpg), Wikimedia Commons | CC BY-SA 2.0 |
| `dress_dover.jpg` | [Woman wearing a flowered dress in Dover, 2016](https://commons.wikimedia.org/wiki/File:Woman_wearing_a_flowered_dress_in_Dover,_2016.jpg), Wikimedia Commons | CC0 |
| `uzbek_dress.jpg` | [Woman in traditional Uzbek long adras dress](https://commons.wikimedia.org/wiki/File:Woman_in_traditional_Uzbek_long_adras_dress_(Po-i-Kalyan_complex,_2025_Buhara).jpg), Wikimedia Commons | CC BY-SA 4.0 |
| `nursery_playroom.jpg` | [nursery_project, version 1](https://universe.roboflow.com/guardian-angel/nursery_project/dataset/1), a validation frame that the shipped detector was not trained on | CC BY 4.0 |

## Clips

| File | Source | Licence |
| --- | --- | --- |
| `children_playing.mp4` | [Children Playing in Cameroon](https://commons.wikimedia.org/wiki/File:Children_Playing_in_Cameroon.webm), Wikimedia Commons, trimmed to 8 seconds from 0:10 and scaled to 640 px wide | CC BY-SA 4.0 |

## Models in `models/`

| File | Source | Licence |
| --- | --- | --- |
| `kids_caregivers_yolov8n.pt` | trained here on the nursery_project v1 dataset, see `docs/training.md` | AGPL-3.0 (Ultralytics YOLOv8, which the weights inherit) |
| `face_detection_yunet_2023mar.onnx` | [opencv_zoo](https://github.com/opencv/opencv_zoo) | Apache 2.0 |

Attribution for the CC BY-SA files is kept in this file and in the README, which is what
the licences ask for.
