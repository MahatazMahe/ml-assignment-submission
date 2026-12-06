# Chest X-ray pneumonia classification with a CNN

A convolutional neural network that tells apart chest X-rays of children with pneumonia from normal ones. This is an educational project and not a diagnostic tool.

## Problem

Given a paediatric chest X-ray (anterior-posterior view, children aged one to five), the model has to decide whether the image shows pneumonia or a normal chest. In this project, "positive" means pneumonia.

## Dataset

The images come in three folders, `train`, `test` and `val`, each with a `NORMAL` and a `PNEUMONIA` subfolder.

| Folder | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| train | 1,341 | 3,875 | 5,216 |
| test | 234 | 390 | 624 |
| val | 8 | 8 | 16 |

The assignment text says 5,863 images. The folders I downloaded hold 5,856, which is the sum above.

The training set is imbalanced: about 74% of its images show pneumonia.

The `val` folder has only 16 images, which is too few to trust. I ignored it and made my own validation set by setting aside 20% of `train` (4,173 images for training, 1,043 for validation, `seed=42`).

The images are not stored in this repo. Download them from the assignment link and place the `train`, `test` and `val` folders inside `data/`:
https://drive.google.com/file/d/1219EeGE1XTJVXYaulynJSa3BXGsbNCLx/view?usp=sharing

## Repository structure

```
problem-set-01-xray-cnn/
├── data/                       not tracked by Git, put the images here
├── images/                     charts used in this README
├── models/                     saved models, not tracked by Git
├── notebooks/
│   ├── 01_xray_eda.ipynb       exploring the images
│   └── 02_xray_cnn.ipynb       training and evaluating the models
├── results_summary.csv         the results table, saved from the notebook
├── requirements.txt
└── README.md
```

## How to run it

I used Python 3.11 on Windows, with TensorFlow 2.22 on the CPU. No GPU is needed.

```
git clone https://github.com/MahatazMahe/ml-assignment-submission.git
cd ml-assignment-submission/problem-set-01-xray-cnn
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Put the images in `data/`, open the notebooks in VS Code, choose the `.venv` kernel, and run `01_xray_eda.ipynb` and then `02_xray_cnn.ipynb`. Training all three models takes about 15 minutes on a CPU, at roughly 20 seconds per epoch.

## Looking at the data

I counted the images, then drew a few from each class.

![Sample X-rays](images/sample_xrays.png)

The images come in many sizes, from 384 pixels wide up to 2,916. A CNN needs one fixed size, so every image is resized to 128×128 pixels in grayscale.

While checking sizes I noticed that the two classes differ in shape. Normal images are larger and closer to square, and pneumonia images are smaller and wider:

| | Median width | Median width ÷ height |
|---|---|---|
| train NORMAL | 1,640 | 1.22 |
| train PNEUMONIA | 1,168 | 1.49 |
| test NORMAL | 1,762 | 1.35 |
| test PNEUMONIA | 1,111 | 1.51 |

![Image size by class](images/size_by_class.png)

Resizing to a square stretches wide images more than narrow ones, so a model could in principle learn "stretched like this means pneumonia" instead of looking at the lungs. The test NORMAL images sit between the two training classes in shape, and I came back to this when the test results turned out worse than the validation results.

## Model

All three versions use the same small CNN, with 3,304,193 parameters:

| Layer | Details |
|---|---|
| Rescaling | Pixel values 0 to 255 become 0 to 1 |
| Conv2D + MaxPooling | 32 filters of 3×3, ReLU |
| Conv2D + MaxPooling | 64 filters of 3×3, ReLU |
| Conv2D + MaxPooling | 128 filters of 3×3, ReLU |
| Flatten | 14 × 14 × 128 = 25,088 values |
| Dense | 128 units, ReLU |
| Dropout | 0.5 |
| Dense | 1 unit, sigmoid (probability of pneumonia) |

Training settings, shared by all versions:

- Adam optimizer and binary cross-entropy loss
- Batch size 32
- Class weights of 1.94 for NORMAL and 0.67 for PNEUMONIA, computed from the class counts, so the model cannot win by always answering "pneumonia"
- Early stopping on validation loss, restoring the best epoch

## Three versions

### Version 1, stretched

Each image is stretched to 128×128. Early stopping used a patience of 3 epochs.

![Training curves of version 1](images/training_curves.png)

### Version 2, cropped

After seeing the shape difference, I tested the idea that it was the cause. I cut a centered square from every image (`crop_to_aspect_ratio=True`) so that nothing is stretched.

![Cropped samples](images/cropped_samples.png)

### Version 3, augmented

Back to the stretched images, but with random changes during training: rotation of up to about 11 degrees, zoom of up to 10% and contrast changes of up to 20%. I left out horizontal flips. The heart sits on the patient's left, which shows on the right side of the image, and a flipped image would put it on the wrong side. Early stopping used a patience of 5 epochs because the augmented training curve is noisier.

## Results

Validation looked almost the same for all three versions. The best epoch had a validation accuracy of 97.3% for version 1 (epoch 7), 97.0% for version 2 (epoch 8) and 97.3% for version 3 (epoch 9). The differences appear on the test set, which the models never saw during training:

| Test set (624 images) | Accuracy | Pneumonia recall | Normal recall | False alarms | Missed pneumonia | AUC |
|---|---|---|---|---|---|---|
| v1 stretched | 74.5% | 99.7% (389 of 390) | 32.5% (76 of 234) | 158 | 1 | 0.935 |
| v2 cropped | 71.8% | 98.7% (385 of 390) | 26.9% (63 of 234) | 171 | 5 | 0.836 |
| v3 augmented | 79.2% | 99.5% (388 of 390) | 45.3% (106 of 234) | 128 | 2 | 0.961 |
| v3, cutoff 0.837 | 84.8% | 98.2% (383 of 390) | 62.4% (146 of 234) | 88 | 7 | 0.961 |

A "false alarm" is a healthy child's X-ray called pneumonia. "Missed pneumonia" is the reverse, and it is the more dangerous mistake.

![ROC curves](images/roc_comparison.png)

### Choosing the cutoff

By default a model says "pneumonia" when its probability is above 0.5. Version 3 has an AUC of 0.961, so a random pneumonia image gets a higher score than a random normal image 96% of the time. At 0.5, though, it flags too many healthy children. I picked a new cutoff on the validation set, at the point where the true positive rate minus the false positive rate is largest. That gave 0.837. I applied it once to the test set and did not tune it there, because tuning on the test set would make the score look better than it is.

The higher cutoff cut the false alarms from 128 to 88 and raised accuracy from 79.2% to 84.8%. The cost is 5 more missed pneumonia cases (7 instead of 2). Where to set this cutoff is a medical decision. A hospital that fears missing a case would choose a lower one.

## Findings

Every model scored about 97% on validation but only 72% to 85% on the test set. That suggests the test images differ from the training ones in ways the validation set could not show.

My shape hypothesis was not supported. Removing the stretch with cropping made the test results worse (AUC 0.836 against 0.935). The cut-off edges probably held useful parts of the lungs. I can only say that the shape was not the main cause.

Augmentation helped most. It raised the test AUC to 0.961 and cut the false alarms at the default cutoff from 158 to 128. It missed 2 pneumonia cases, against 1 for version 1.

My final model is version 3 with the 0.837 cutoff. It finds 383 of 390 pneumonia cases and clears 62% of healthy children. Even so, it would flag about 38% of healthy children, which is too many for real screening.

## Limitations

- The 1,043 validation images were split from `train` at random, so X-rays of the same child may sit on both sides of the split. I could not check this, and it may make the validation scores too optimistic.
- The test set has only 624 images from one hospital. I have no outside data to check how the model behaves elsewhere.
- Results change a little from run to run. When I trained version 1 a second time without a fixed seed, its test accuracy moved from 75.6% to 74.5% and its AUC from 0.9315 to 0.9353. The tables above come from the second run, which is the one saved in the notebook. Versions 2 and 3 were seeded. Small gaps between versions should not be trusted, but the gap between version 3 and the others is larger than this noise.
- I compared the three versions on the test set, so that set also played a part in choosing the final model. The cutoff itself was chosen on validation only.
- Images are shrunk to 128×128 to train on a CPU. Fine details may be lost.
- I did not check which parts of the image the model looks at. Methods such as Grad-CAM could show whether it focuses on the lungs or on something else.
- The images differ in shape between the classes, and I could not remove that difference cleanly.

## Tools

Python 3.11, TensorFlow and Keras, NumPy, pandas, scikit-learn, Matplotlib, seaborn, Pillow, Jupyter in VS Code, Git and GitHub.
