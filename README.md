# Preference Learning Project

Face-only MVP for public-score pretraining and later personal pairwise fine-tuning.

## Scope

Current pipeline:

1. Detect usable faces with one detector pass by default.
2. Drop unusable faces: no face, severe side view, very blurry, likely mosaic/blocky.
3. Align/crop the face once.
4. Train a CUDA-capable facial score regressor on public scored face data.

Body training is intentionally not included in this first pass.

## Data layout

Preferred data root:

```text
E:\preference_learning_data
```

Fallback data root:

```text
.\data
```

For SCUT-FBP5500, extract the dataset anywhere and run discovery against the extracted root.

## Quick commands

Create environment:

```powershell
.\scripts\setup_env.ps1
```

Discover and prepare face crops:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_faces --source-root E:\preference_learning_data\SCUT-FBP5500 --output-root E:\preference_learning_data\prepared_faces
```

Female-only SCUT-FBP5500 preparation with relaxed but still face-gated filtering:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_faces --source-root E:\preference_learning_data\SCUT-FBP5500\SCUT-FBP5500_v2 --output-root E:\preference_learning_data\prepared_faces_female --include-prefixes AF,CF --min-face-fraction 0.04 --min-blur-var 15 --max-blockiness 28
```

For later real-world images with tiny faces/full-body framing, add `--two-pass` if one-pass cropping is not stable enough.

Prepare your personal raw image folder for preference labeling:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_personal_faces --input-root E:\your_raw_images --output-root E:\preference_learning_data\personal_faces
```

This writes:

```text
E:\preference_learning_data\personal_faces\manifest.csv
E:\preference_learning_data\personal_faces\crops\usable
E:\preference_learning_data\personal_faces\crops\low_quality
E:\preference_learning_data\personal_faces\crops\rejected
```

The personal preprocessor uses full-image multiscale detection by default:

```text
original size -> long_side 1280 -> long_side 1920
```

Detection is mapped back to the original image before the final crop. Only `status=usable` rows are training-eligible by default.

Train:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_face_model --manifest E:\preference_learning_data\prepared_faces\manifest.csv --output-dir .\outputs\face_regressor --epochs 30 --batch-size 32
```

Check CUDA:

```powershell
.\.venv\Scripts\python.exe -m scripts.check_cuda
```

Download SCUT-FBP5500 from the official Google Drive link:

```powershell
.\.venv\Scripts\python.exe -m scripts.download_scut_fbp5500 --output-root E:\preference_learning_data\SCUT-FBP5500
```

## Personal preference workflow

The public female face model is:

```text
.\outputs\face_regressor_female\best.pt
```

Double-click entrypoints:

```text
Start_URL_Ranking.bat
Training_Based_On_Gallery.bat
Start_Ranking.bat
Training_Based_On_URLs.bat
```

`Training_Based_On_Gallery.bat` has two actions:

```text
1. Start A/D preference training
2. Add images into training set
```

The public female gallery is always included. On a new computer, the launcher checks
for the dataset, prepared gallery, and base checkpoint. Missing assets are downloaded,
prepared, or trained automatically; existing assets are reused:

```text
E:\preference_learning_data\prepared_faces_female_relaxed\manifest.csv
```

Added images are cropped/filtered into this training pool:

```text
E:\preference_learning_data\face_training_pool\manifest.csv
E:\preference_learning_data\face_training_pool\crops
```

When adding images, source image files are deleted only after a crop has been saved into the training pool. Cropped images are not deleted.

A/D selections are stored here by default:

```text
E:\preference_learning_data\preference_labels\face_comparisons.csv
```

The personal preference model is saved here:

```text
.\outputs\face_regressor_personal\best.pt
```

`Start_Ranking.bat` ranks external pictures and copies
the Top N crops and source images into:

```text
.\outputs\rankings
```

## Multi-site URL ranking demo

Double-click:

```text
Start_URL_Ranking.bat
```

This demo asks only for `Top N`, then scrapes the configured demo URLs from:

```text
Ladies.de
Rotelaterne.de
Eurogirlsescort.com
Erotik.markt.de
```

It keeps listing names/titles, cover images, source links when available, runs face detection/quality filtering, ranks with the current personal model, and writes:

```text
.\outputs\rankings\multi_url_top_*\index.html
.\outputs\rankings\multi_url_top_*\ranking.csv
.\outputs\rankings\multi_url_top_*\summary.txt
```

Eurogirls uses local Chrome/Edge through Playwright because the page is behind Cloudflare. A browser window may open briefly during scraping.

## Website-domain A/D learning

Double-click:

```text
Training_Based_On_URLs.bat
```

This launcher visits every detected page of all four configured sites, excludes
TS-tagged listings, downloads new cover images, and permanently retains every usable
face crop in:

```text
E:\preference_learning_data\website_face_training_pool
```

It then builds a shuffled A/D gallery containing all retained website face crops plus
a random 30% sample of the public female gallery. Its choices are appended to the
same cumulative comparison file and update the same personal model used by both
ranking launchers.
