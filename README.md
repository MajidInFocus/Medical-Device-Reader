# Medical Device Reader

Give it a photo of a blood pressure monitor or a wall thermometer and it writes down the reading. Give it a photo of anything else and it stays quiet.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![YOLOv8n](https://img.shields.io/badge/YOLOv8n-Ultralytics-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

Built for COMP3007 Machine Perception at Curtin University. It pairs a fine-tuned YOLOv8n detector with classical computer vision I wrote myself: Otsu thresholding, homography, Hough lines, projection profiles and a HOG + SVM digit reader.

![Photos of the monitor and thermometer next to the corrected reading regions](docs/corrected_regions.png)
*Raw photos and what the pipeline cuts out of them. The angled monitor shots come out as flat, square LCDs, and the thermometer is turned upright.*

## Results

Every validation image came out right, end to end:

| Image | What's in it | Expected | Output |
|---|---|---|---|
| img1 | Wall thermometer, tilted | `thermo 18` | `thermo 18` |
| img2 | Blood pressure monitor, upright | `bpm 135,93,65` | `bpm 135,93,65` |
| img3 | A different LCD gadget (negative) | no file | no file |
| img4 | Blood pressure monitor, rotated | `bpm 134,88,75` | `bpm 134,88,75` |
| img5 | Blood pressure monitor, shot at an angle | `bpm 134,89,72` | `bpm 134,89,72` |

- **21 out of 21** LCD digits read correctly, by a classifier that was trained only on synthetic digits I generated.
- **0.977 mAP50** on the held-out detector test set (0.992 for blood pressure monitors).
- img3 is a trap: it shows a different device with an LCD screen. The detector turned it down (confidence 0.16, under the 0.25 cutoff) because I trained it on hard negatives of similar-looking gadgets.

## How it works

```mermaid
flowchart LR
    A[Photo] --> B{YOLOv8n detector}
    B -- "nothing confident" --> N[No output]
    B -- "blood pressure monitor" --> C[Find the 4 LCD corners]
    C --> D[Homography warp]
    D --> E[Split into rows and digits]
    E --> F[HOG + SVM reads each digit]
    F --> G["bpm 135,93,65"]
    B -- "thermometer" --> H[Rotate upright]
    H --> I[Find fluid top and scale ticks]
    I --> J[Read printed numbers]
    J --> K[Interpolate between ticks]
    K --> L["thermo 18"]
```

Deep learning only does the part classical methods are bad at: finding the device in a messy, uncontrolled photo. Everything after that is classical, for two reasons. A bounding box can't give the exact corners a perspective warp needs, and every classical step can be drawn on the image and checked by eye.

The code is split into four stages, each one importable by the next:

| File | Job |
|---|---|
| `task1.py` | Detect and classify the device, then cut out and straighten the reading region |
| `task2.py` | Split the LCD into individual digits, or crop the thermometer around the fluid top |
| `task3.py` | Read the digits, or calculate the temperature |
| `task4.py` | Run the whole pipeline and write one result file per image |

## The interesting bits

**I built the training set myself.** No public dataset had both device types, so I merged three sources. I cut a 3,629-image Roboflow set down to 777 clean monitor images by removing augmented duplicates, tiny boxes and low-contrast shots, then checked every remaining one by eye. I relabelled 50 thermometer images by hand. I added 84 of my own phone photos as negatives, on purpose including other LCD gadgets like card scanners so the model would learn the difference.

**Stopping the model from cheating.** The monitor photos were greyscale and the thermometer photos were in colour, so the detector could have learned "colour means thermometer" and nothing else. I trained it on greyscale copies of everything so it had to learn the actual shapes.

**Perspective correction that checks its own work.** Otsu thresholding finds the dark LCD. LCD corners are rounded, so instead of trusting the corner points I fit a straight line to each edge (Huber loss) and intersect them for sharp corners. Five geometry checks (side ratios, tilt, area, fill, distance from the border) reject a bad quadrilateral before it gets warped. I used a homography rather than a rotation or affine transform, because a photo taken at an angle turns the rectangle into a trapezoid and an affine transform can't undo that.

![Digits cut out of one LCD](docs/digit_segmentation.png)
*One corrected LCD and the seven digits segmented from it, in reading order.*

**A digit reader that never saw a real digit.** The validation LCDs only had 21 digits and not a single 0, which isn't enough to train on. So I generated 3,000 synthetic seven-segment digits with random size, rotation, shear, contrast, lighting, noise and blur, modelled on measurements of the real crops. No flips, because a mirrored 2 turns into a 5. Training and inference import the same preprocessing function so they can't drift apart, and the saved model stores its input size so it can never be fed something it wasn't trained on.

![Thermometer with the fluid top and scale anchors marked](docs/thermometer_reading.png)
*Thermometer reading: the red line is the detected fluid top, the green boxes are printed numbers used to anchor the scale.*

**Reading an analogue thermometer with geometry.** The coloured fluid stands out in the HSV saturation channel, so a row-by-row profile finds where the column ends. The tick marks give the scale (17.5 pixels per °C on the validation image), a second classifier reads the printed numbers to anchor it, and the temperature is interpolated between the ticks above and below the fluid top. Result: 17.8 °C, reported as 18 °C.

**A pipeline that fails safely.** The detector loads once and the classifiers load on first use. Each image runs in its own try/except, so one bad photo doesn't stop the rest. Old outputs are cleared on every run so a stale file can't turn a negative image into a false positive. Everything runs offline, with Ultralytics telemetry switched off, so no photo leaves the machine.

## Detector training

| Class | Source | Train | Val | Test | Total |
|---|---|---|---|---|---|
| Blood pressure monitor | Roboflow Universe, cleaned | 544 | 155 | 78 | 777 |
| Thermometer | Roboflow Universe, relabelled | 35 | 10 | 5 | 50 |
| Negatives | My own photos | 58 | 17 | 9 | 84 |
| **Total** | | **637** | **182** | **92** | **911** |

Fine-tuned from COCO-pretrained YOLOv8n with AdamW and early stopping. Training stopped at epoch 57 and kept the best weights from epoch 37.

| Split | Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Validation | All | 0.980 | 0.979 | 0.995 | 0.885 |
| Test | Monitor | 0.974 | 0.980 | 0.992 | 0.923 |
| Test | Thermometer | 0.832 | 0.995 | 0.962 | 0.576 |
| Test | All | 0.903 | 0.987 | 0.977 | 0.749 |

## Where it falls short

- The classical stages were tuned on five validation images of one monitor model. I ran 10 extra images with different monitors and scenes: the detector still found the devices, but several readings failed because the thresholds don't transfer to a different LCD layout or font.
- The thermometer is the weakest part. Only 35 training images, and one real test image to measure accuracy on (within 1 °C there).
- If a stage after detection fails, the output is zeros, which looks like a real reading. Replacing that with a clear error is the first thing I'd fix.
- This is a perception experiment, not a medical device. It suggests a reading for a person to confirm and isn't fit for clinical use.

## Run it

```bash
# Python 3.10
pip install ultralytics opencv-python scikit-learn numpy
python task4.py
```

Results go to `output/task4/`, one text file per image, for example `bpm 135,93,65` or `thermo 18`. No file is written for an image with no device in it.

## Credits

- Monitor images: *Blood Pressure Monitor Display* by Kamrul, Roboflow Universe
- Thermometer images: *my-first-project*, Roboflow Universe (filtered and relabelled by me)
- YOLOv8 by Ultralytics, with COCO-pretrained weights
- HOG (Dalal & Triggs, 2005), SVM (Cortes & Vapnik, 1995), Otsu thresholding (Otsu, 1979), Canny edges (Canny, 1986)
