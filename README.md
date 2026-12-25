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
- Inputs that are unclear, unknown, missing hands or not moving are rejected rather than guessed. **This rejection is weak for signs outside the vocabulary:** in dynamic mode, 157 of 234 real clips (67%) of BIM signs the model does not know were still accepted as one of its 8 signs, as were 81% of synthetic random movements. A "recognised" result does not prove that the sign is one of the 8.

## Sign animations
The dictionary shows 29 signs with the 3D avatar Aru. `VERSION.json` names the source commit and lists both groups.
- **Verified (10):** air, demam, dengar, makan, salah, saya, senyap, tidur, waktu, baca. Two BIM reviewers approved each one. These also appear in lessons.
- **Drafts (19):** minum, ambil, berjalan, berlari, hujan, terima kasih, tolong, sekolah, rumah, selamat pagi, apa khabar, maaf, ya, tidak, nama, awak, buku, belajar, kerja. **No BIM reviewer has verified them.** Each one is labelled "DRAF — Belum disahkan oleh penilai BIM" (DRAFT — Not verified by a BIM reviewer). They appear in the dictionary only and never in a lesson or a translation. Do not learn a sign from a draft.

## Limitations
- Signer-unverified: no evaluation on new signers, cameras or lighting. Real-world accuracy is unknown and likely lower than the reported figures.
- The BM/EN labels come from the dataset publishers and have **not** been reviewed by a BIM reviewer.
- No sentence translation, no automatic sign segmentation and no proficiency scoring.

## Privacy
Camera use starts only after you click and accept the notice. By default, MediaPipe detects body and hand landmarks in your browser: camera frames stay on your device, and only the landmark coordinates (numbers, not images) are sent to the demo server for classification. If your browser cannot run the detector, if it fails, or if you choose server mode in Settings, the page asks first. Camera frames are sent to the server only after you allow it; they are processed in memory, then discarded. That consent is not saved and you can take it back, but a frame that already arrived cannot be called back. The page shows which mode is active. The app stores no images, landmarks or results and writes no access logs. Your browser keeps your settings (language, camera, animation speed and repetition), your learning progress and your bookmarks. They are never sent to the server. The hosting platform's own terms and logging apply.

## Models, data and licences
- Classifiers were trained by IsyaratAI from random weights (no pretrained classification weights).
- Supporting pretrained components: **MediaPipe** Pose Landmarker (full) and Hand Landmarker, Google, Apache 2.0.
- **MyWSL2023**, DOI 10.17632/zvk55p7ktd.1, CC BY 4.0. Used for the static model. No images are included in this Space.
- **BIM-SIGN Pose v1**, Nurul Japar and Muhammad Tasnimsyamim Abdul Raki, Universiti Malaya (2026), DOI 10.5281/zenodo.21631884, CC BY-NC 4.0. Used for the dynamic model and for its labels, with the publishers' permission for this project as stated by the project owner. **Non-commercial use only.**
- The model weights in this Space are released under CC BY-NC 4.0. No licence is granted for the source code unless stated in the project repository.

Model cards, evaluation reports and decisions: see `docs/` in the project's GitHub repository.
