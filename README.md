# 🌐 Neural Machine Translation — English to French

Encoder-Decoder neural machine translation system using stacked **LSTM** architecture (Seq2Seq), trained on 175k sentence pairs from the Tatoeba/Anki corpus. Built as part of the Deep Learning course at Universidad de Cundinamarca.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=flat-square&logo=tensorflow)
![Val Accuracy](https://img.shields.io/badge/Val_Accuracy-69.68%25-success?style=flat-square)
![Corpus](https://img.shields.io/badge/Corpus-175k_pairs-blue?style=flat-square)

---

## Results

| Metric | Value |
|--------|-------|
| Training accuracy | 74.99% |
| Validation accuracy | **69.68%** |
| Training loss | 1.17 |
| Validation loss | 1.87 |
| Corpus size | 175,621 sentence pairs |
| Working subset | 27,867 pairs (after filtering) |

## Architecture

```
Encoder: Embedding(128) → LSTM(256) → [h, c] states
                                            │
                                            ▼
Decoder: Embedding(128) → LSTM(256) → Dense(11760) → softmax
```

| Component | Config |
|-----------|--------|
| Embedding dim | 128 |
| LSTM units | 256 |
| Vocabulary (EN) | 7,108 tokens |
| Vocabulary (FR) | 11,760 tokens |
| Max sequence length | 14 tokens |
| Total parameters | 6,225,904 |
| Training | 20 epochs · Teacher forcing · Adam · EarlyStopping |

## Qualitative analysis

The model learns French **syntax correctly** (pronouns, conjugation, punctuation, interrogative structures) but struggles to preserve specific **semantic content** — substituting low-frequency words with high-frequency alternatives from the corpus. This is the documented bottleneck of Seq2Seq without attention, and the main motivation for the Transformer architecture.

| Input | Output | Note |
|-------|--------|------|
| He bought a new car. | il a acheté une voiture . | Almost correct (drops "nouvelle") |
| Can you help me? | pouvez vous me montrer ? | Correct interrogative structure |
| I am a student. | je suis un imbécile . | Correct syntax, wrong noun |

## Notebook structure

```
Step 1 — Dataset download (Tatoeba/Anki via KaggleHub, 175k pairs)
Step 2 — EDA: length distribution, descriptive stats
Step 3 — Preprocessing: Unicode NFD, lowercase, punctuation tokenization, length filter
Step 4 — Keras tokenization + post-padding (max_len=14)
Step 5 — 90/10 train-test split
Step 6 — Encoder-Decoder model definition
Step 7 — Training: 20 epochs, teacher forcing, EarlyStopping(patience=3)
Step 8 — Learning curve visualization
Step 9 — Inference submodels (encoder + autoregressive decoder)
Step 10 — Test set evaluation + qualitative translation examples
```

## Run it

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ja1deR/seq2seq-translation-en-fr/blob/main/Taller_NLP_Parte1_Traduccion_EN_FR.ipynb)

Requires a [Kaggle token](https://www.kaggle.com/settings/account) (`kaggle.json`) for dataset download via KaggleHub.

## Author

**Jaider Romero** · Systems Engineering · Universidad de Cundinamarca  
[LinkedIn](https://www.linkedin.com/in/jaiderromeroudec/) · [jaiderromero8@gmail.com](mailto:jaiderromero8@gmail.com)
