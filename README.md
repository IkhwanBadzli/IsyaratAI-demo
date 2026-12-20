---
title: IsyaratAI
emoji: 🤟
colorFrom: green
colorTo: purple
sdk: docker
app_port: 7860
license: cc-by-nc-4.0
short_description: Experimental BIM sign recognition demo (BM/EN)
---

# IsyaratAI — experimental public demo

A bilingual (Bahasa Melayu / English) prototype for learning Bahasa Isyarat Malaysia (BIM) vocabulary, with experimental sign recognition. **It is a research demo, not a translator.** It is not an official BIM teaching tool and not a substitute for a professional interpreter.

## What it does
- **Static mode:** one image, 10 isolated MyWSL2023 signs. Landmark MLP `isyaratai_lm_v0.1`; a prediction needs a validation-calibrated confidence of at least 0.61.
- **Dynamic mode:** one manually started and stopped clip, 8 BIM-SIGN Pose signs (ambil, baca, berjalan, berlari, hujan, makan, minum, terima kasih). GRU `isyaratai_temporal_v0.2`; its score is **uncalibrated**.
- Inputs that are unclear, unknown, missing hands or not moving are rejected rather than guessed. Rejection of real out-of-vocabulary signs has only been tested with proxies.

## Limitations
- Signer-unverified: no evaluation on new signers, cameras or lighting. Real-world accuracy is unknown and likely lower than the reported figures.
- The BM/EN labels come from the dataset publishers and have **not** been reviewed by a BIM reviewer.
- No sentence translation, no automatic sign segmentation and no proficiency scoring.

## Privacy
Camera use starts only after you click and accept the notice. Frames are sent to the demo server, processed in memory to detect body and hand landmarks with MediaPipe, then discarded. The app stores no images, landmarks or results and writes no access logs. Your browser keeps only your language and preview-mirror preferences. The hosting platform's own terms and logging apply.

## Models, data and licences
- Classifiers were trained by IsyaratAI from random weights (no pretrained classification weights).
- Supporting pretrained components: **MediaPipe** Pose Landmarker (full) and Hand Landmarker, Google, Apache 2.0.
- **MyWSL2023**, DOI 10.17632/zvk55p7ktd.1, CC BY 4.0. Used for the static model. No images are included in this Space.
- **BIM-SIGN Pose v1**, Nurul Japar and Muhammad Tasnimsyamim Abdul Raki, Universiti Malaya (2026), DOI 10.5281/zenodo.21631884, CC BY-NC 4.0. Used for the dynamic model and for its labels, with the publishers' permission for this project as stated by the project owner. **Non-commercial use only.**
- The model weights in this Space are released under CC BY-NC 4.0. No licence is granted for the source code unless stated in the project repository.

Model cards, evaluation reports and decisions: see `docs/` in the project's GitHub repository.
