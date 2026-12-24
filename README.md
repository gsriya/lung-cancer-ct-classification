# Lung Cancer CT Classification (MATLAB, ResNet transfer learning)

Multiclass classification of chest CT images into **adenocarcinoma, large cell carcinoma, squamous cell carcinoma and normal** using ImageNet-pretrained ResNets in MATLAB, with class weighting for imbalance.

MSc coursework for **CN7023 Artificial Intelligence & Machine Vision**, University of East London (submitted May 2026). Author: Sriya Gurrawar.

> Research/educational project only. Not a medical device and not for clinical use.

## Files
| File | What it does |
|---|---|
| `train_resnet18.m` | Loads the train/valid/test folders and prints class counts (data check) |
| `train_resnet18_full.m` | ResNet-18 baseline: class weights, augmentation, new final layers, Adam (lr 1e-4, 12 epochs, batch 16), test accuracy, confusion matrix, per-class precision/recall/F1 and macro F1 |
| `train_resnet50_tuned.m` | ResNet-50 with the same pipeline and a lower learning rate (5e-5, 15 epochs, batch 8) |

## Method
- **Data:** Kaggle *Chest CT-Scan images* dataset (Mohamed Hany, CC0): https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images. Images are not included here; download them into a `Data/` folder (`Data/train`, `Data/valid`, `Data/test`) next to the scripts. The dataset ships with its own split (613 train / 72 valid / 315 test images), which these scripts use as-is.
- **Class imbalance:** inverse-frequency class weights, `sum(counts) / (numClasses * count)`, passed to the classification layer (large cell carcinoma gets the largest weight).
- **Augmentation:** random rotation ±10°, horizontal flip, ±10 px translation in x and y; grayscale converted to 3 channels (`gray2rgb`) and resized to the network input (224×224).
- **Transfer learning:** replace `fc1000` with a 4-class fully connected layer (10× learning-rate factor) and a weighted classification layer; train with Adam.

## Results (from the coursework report)
- Final model test accuracy **93.02%** on the 315-image test set, AUC above 0.98 for every class.
- Learning-rate comparison: about 84% at 1e-4, 88% at 1e-5 and 91% at 5e-5 (which is why the ResNet-50 script uses 5e-5).
- Calibration: expected calibration error 2.92%, though some wrong predictions were made with very high confidence.
- Most errors were **adenocarcinoma confused with the other carcinoma subtypes**; normal scans were classified almost perfectly.
- Grad-CAM was used to check that the model looks at lung regions. (The Grad-CAM and calibration code was run separately for the report and is not in this repo yet.)

## Limitations (what I would fix next)
1. **Possible patient overlap between splits.** The dataset is a set of 2D slices with a ready-made split; slices from the same patient may appear in both train and test, which would make the test score optimistic. Next step: split by patient.
2. **2D JPG/PNG slices, not 3D DICOM volumes.** Real CT analysis uses full 3D scans with Hounsfield-unit windowing.
3. **Small test set (315 images) and a single run.** Report confidence intervals and repeat with several seeds.
4. **Over-confident errors.** Add temperature scaling and selective prediction (refer low-confidence cases to a clinician).
5. **Subtype confusion.** Try higher-resolution inputs, other backbones (EfficientNet) and lesion segmentation (U-Net) before classification.

## How to run
MATLAB R2023a+ with Deep Learning Toolbox and the ResNet-18 / ResNet-50 support packages. Put the dataset in `Data/`, then run `train_resnet18_full.m` or `train_resnet50_tuned.m`.
