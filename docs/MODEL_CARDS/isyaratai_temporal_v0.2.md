# IsyaratAI temporal v0.2 · GRU

Eksperimen lokal untuk klasifikasi satu klip BIM terpencil. Penanda tidak disahkan. Latihan daripada berat rawak pada [BIM-SIGN Pose v1](https://doi.org/10.5281/zenodo.21631884), Nurul Japar dan Muhammad Tasnimsyamim Abdul Raki, Universiti Malaya (2026), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Hadkan kepada penyelidikan bukan komersial. Subset, normalisasi dan latihan diterangkan dalam [laporan](../reports/P5_2_ACCEPTANCE.md).

- checkpoints/isyaratai_temporal_v0.2.pt ialah state_dict CPU FP32, 144,269 bait, SHA-256 cbfd43be8308c49370593745a152c97656fce08767489dc4ba448b79d7d09902.
- checkpoints/isyaratai_temporal_v0.2.json mengandungi konfigurasi, peta kelas, skema, hash dan identiti split. SHA-256 398fde18f8d6cc3b87384abb1e7aec61bb40d1d1e163b8cde8ed4b48cc4960e6. Salinan metadata dalam [selection.selected](../reports/P5_2_METRICS.json).
- 35,336 parameter. Linear 153→64, ReLU, GRU sehala satu lapisan hidden 64, keadaan akhir sah, dropout 0.2, Linear 64→8. Benih 42, epoch 16. Semak SHA-256 dahulu, muat dengan torch.load(weights_only=True, map_location="cpu") ke PilotModel("gru") dalam mod eval.
- Gunakan [encode dan pad_batch](../../training/temporal_features.py) versi bim258-relative-153-v1. Input NPY T×258 bertertib, maksimum 128 pemerhatian selepas pemilihan, tanpa masa fizikal. Hormati sebab penolakan sebelum batching dan topeng penolakan bersama logits. Indeks 0–7 ialah ambil, baca, berjalan, berlari, hujan, makan, minum, terima_kasih.
- Split 787/96/106. Macro-F1 val 1.0000 dan test 0.9357 (99/106). Lihat laporan untuk matriks, ablasi dan latensi. Skor logits tidak ditentukur. Belum disahkan untuk tanda luar kosa kata, rehat, segmentasi, kamera sebenar, penanda baharu, pengajaran atau terjemahan ayat. Kebergantungan pada urutan lemah. Tiada integrasi automatik dengan backend.

## P5.3 · Inferens dinamik tempatan (21 Disember 2026)

- **Dihidangkan secara berasingan:** melalui `/api/v1/dynamic/*` sahaja (`configs/dynamic_inference.yaml`). Laluan statik dan ambang 0.61 kekal. Tiada sandaran automatik antara model.
- **Pengesahan permulaan:** 27 semakan, termasuk SHA-256 kod sumber encoder dan model yang mesti sama dengan semasa pemilihan, dan pariti `embed` dengan `forward`. Jika gagal, hanya mod dinamik dimatikan.
- **Kalibrasi (tiada test):**
  - Gerbang daripada train: tangan sekurang-kurangnya 25% baris; gerakan pergelangan < 0.5686 **dan** perubahan bentuk tangan < 0.0873 dikira tiada gerakan.
  - OOD: Mahalanobis pada keadaan tersembunyi akhir train.
  - Ambang skor 0.90 dan OOD 433.6 dipilih pada val bersama negatif kalibrasi.
  - Skor ialah softmax **tidak ditentukur**, kerana val tiada ralat untuk dijadikan asas kalibrasi.
- **Keputusan in-sample:**
  - Val: 92 betul, 0 salah, 4 tidak pasti (liputan 95.8%).
  - Negatif penilaian: klip beku 96/96 ditolak; tetingkap kosa kata lain MyWSL val 7/12 ditolak; klip campuran separuh-separuh hanya 13/46 ditolak.
- **Sensitiviti kadar tangkapan (val, dengan polisi):**

  | Langkah (stride) | Betul | Salah | Lain |
  |---|---|---|---|
  | 2 | 85 | 0 | – |
  | 3 | 74 | 0 | – |
  | 4 | 60 | 0 | 26 terlalu pendek |

  Klip dicerminkan (simulasi): 65 betul dan 2 salah dengan polisi (14 salah tanpa polisi). Kamera tempatan mencapai ~11 baris/s. Kadar sumber tidak diketahui.
- **Belum disahkan:** isyarat luar kosa kata sebenar, keadaan rehat sebenar, webcam fizikal, penanda baharu dan segmentasi automatik. Klip campuran sering diterima. Isyarat statik yang ditahan sebenar berbeza daripada klip beku sintetik.

## Open-set evaluation (P5.5, 2026-12-21)
Under the active policy the model accepts 67.1% of held-out out-of-vocabulary BIM-SIGN clips (8 glosses, 234 clips), 75% of mixed OOV-plus-sign sequences and 81% of synthetic random movement. Val coverage is 95.8%. A "recognized" result for a sign outside the 8 classes is therefore not reliable. See docs/reports/P5_5_OPEN_SET.md.

## P5.6 development replay (2026-12-21)

Unchanged weights, encoder, calibration and serving policy. On 96 previously calibrated validation clips, coverage was 92/96, selective error 0/92 and rejection-aware known macro-F1 0.97725. Historical OOV negatives have already been examined. See [feasibility and exposure record](../reports/P5_6_FEASIBILITY.md). No v0.3 checkpoint exists from this work.

## P5.6.2 paired comparison (2026-12-21)

Unchanged and still active. On the 192 new calibration negatives v0.2 accepted 132 (68.75%), and 98 of these were read as berlari or terima_kasih. No v0.3 candidate qualified to replace it. See [training report](../reports/P5_6_2_TRAINING.md).
