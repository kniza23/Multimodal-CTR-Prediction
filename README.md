# Multimodal CTR Prediction on MicroLens-1M

Click-through rate (CTR) prediction for the **MM-CTR challenge (Task 1&2)**.
The model predicts the probability that a user clicks on a video, using the user's
interaction history and the pre-extracted multimodal item embeddings provided with the dataset.

**Validation AUC: 0.8217**

---

## Table of contents
1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Model architecture](#model-architecture)
4. [Training setup](#training-setup)
5. [Results](#results)
6. [Project structure](#project-structure)
7. [How to run](#how-to-run)
8. [Reproducibility](#reproducibility)
9. [Possible improvements](#possible-improvements)
10. [References](#references)

---

## Overview

**Task.** Given a user, their last interacted videos and a target video, predict the click
probability. The metric is the **AUC** (Area Under the ROC Curve).

**Approach.**
- The pre-extracted 128-dimensional multimodal item embeddings provided with the dataset are
  used as the item representation, and they are fine-tuned during training.
- Item **tags** and **time gaps** between past interactions and the current event are added
  as extra signals.
- A Transformer encodes the user history, a target-aware attention builds the user interest,
  and two parallel branches (DCN-V2 and MLP) produce the final prediction.

---

## Dataset

The data comes from **MicroLens-1M**, as used in the challenge
(https://www.codabench.org/competitions/5372/). It is **not included** in this repository.

| File | Content |
|---|---|
| `train.parquet` | Training samples with labels |
| `valid.parquet` | Validation samples with labels |
| `test_unlabeled.parquet` | Test samples without labels |
| `item_info.parquet` | Item metadata: tags and pre-extracted embeddings |

**Columns of the interaction files**

| Column | Description |
|---|---|
| `user_id` | User identifier (not used by the model) |
| `item_id` | Target item |
| `timestamp` | Time of the current event |
| `hist_seq` | Items previously interacted with by the user |
| `hist_seq_ts` | Timestamps of those past interactions |
| `likes_level`, `views_level` | Discretized popularity levels of the target item |
| `label` | 1 if the user clicked, 0 otherwise |

**Columns of `item_info.parquet`**

| Column | Description |
|---|---|
| `item_id` | Item identifier |
| `item_emb_d128` | Pre-extracted 128-d multimodal embedding |
| `item_tags` | 5 tag ids per item |

---

## Model architecture

```
 Target item                      User history (last 50 items)
      |                                       |
      |                    +------------------+------------------+
      |                    |                  |                  |
      |               item ids          time gaps (log)     positions
      |                    |                  |                  |
      v                    v                  v                  v
+--------------+   +--------------+     +-----------+     +-----------+
| Item repr.   |   | Item repr.   |     | Linear    |     | Position  |
| emb + tags   |   | emb + tags   |     | (1 -> 128)|     | embedding |
+--------------+   +--------------+     +-----------+     +-----------+
      |                    |                  |                  |
      |                    +--------- sum ----+------------------+
      |                                       |
      |                          +---------------------------+
      |                          | Transformer encoder       |
      |                          | 1 layer, 4 heads, pre-LN  |
      |                          +---------------------------+
      |                                       |
      +----------> Target-aware attention <---+
                          |
                    user interest
                          |
   [target, interest, target*interest, |target-interest|,
    likes/views, last time gap, history length]       (516 dims)
                          |
              +-----------+-----------+
              |                       |
        DCN-V2 (2 layers)          MLP (516-128-64)
              |                       |
              +-----------+-----------+
                          |
                  Linear -> sigmoid
                          |
                  click probability
```

### 1. Item representation
Each item is represented by the sum of:
- its **pre-extracted 128-d embedding** (initialized from the dataset, fine-tuned during training);
- a **tag vector**: the 5 tags are embedded (32-d), averaged, and projected to 128-d.

### 2. User history encoder
The last 50 items of the history (left-padded with zeros) are encoded as follows:
- **Positional embedding** to keep the order of interactions.
- **Time-gap embedding**: for each past item, `log(1 + (timestamp - hist_timestamp)) / 10`
  is projected to 128-d, so the model knows how recent each interaction is.
- **Transformer encoder**: 1 layer, 4 attention heads, GELU, pre-layer-norm, dropout 0.2.
  Padding positions are masked.

### 3. Target-aware attention
The target item acts as a query over the encoded history (scaled dot-product). Past items
related to the target get a higher weight. The weighted sum is the **user interest vector**.

### 4. Feature interaction
The following features are concatenated into a 516-dimensional vector:

| Feature | Size |
|---|---|
| Target item representation | 128 |
| User interest | 128 |
| Target x interest (element-wise product) | 128 |
| abs(target - interest) | 128 |
| `likes_level`, `views_level` (scaled) | 2 |
| Time gap of the most recent interaction | 1 |
| History length (normalized) | 1 |

### 5. Prediction layers
Two branches work in parallel on this vector:
- **DCN-V2** (Deep & Cross Network v2): 2 low-rank cross layers (rank 64) that learn explicit
  feature crosses.
- **MLP**: 516 -> 128 -> 64, with batch normalization, SiLU and dropout.

Both outputs are concatenated and passed to a linear layer. A sigmoid gives the click probability.

---

## Training setup

| Setting | Value |
|---|---|
| Loss | Binary cross-entropy (with logits) |
| Optimizer | AdamW |
| Learning rate | 3e-4 for item embeddings, 1e-3 for the other layers |
| Weight decay | 1e-4 for embeddings, 1e-3 for the other layers |
| Scheduler | Cosine annealing (final LR 1e-5) |
| Epochs | 10, with early stopping (patience 3) |
| Batch size | 4096 |
| Precision | Mixed precision (fp16) on GPU |
| Model selection | Best validation AUC |
| Seed | 42 |

The parquet files are streamed in batches with an `IterableDataset`, so the full dataset
never needs to fit in memory.

---

## Results

**Training log**

| Epoch | Train loss | Val AUC |
|---|---|---|
| 1 | 0.4604 | 0.7334 |
| 2 | 0.4349 | 0.7423 |
| 3 | 0.4232 | 0.7524 |
| 4 | 0.4038 | 0.7789 |
| 5 | 0.3813 | 0.7943 |
| 6 | 0.3646 | 0.8024 |
| 7 | 0.3519 | 0.8146 |
| 8 | 0.3423 | 0.8187 |
| 9 | 0.3357 | 0.8207 |
| 10 | 0.3321 | **0.8217** |

**Experiments**

| Model | Val AUC |
|---|---|
| Transformer + DCN-V2 (embeddings + history only) | 0.7491 |
| Same, with stronger dropout (0.3) | 0.7438 |
| + item tags + time gaps (6 epochs) | 0.7901 |
| + item tags + time gaps (10 epochs) | **0.8217** |

The main gain comes from using information that was available in the data but unused at first:
**item tags** and **time gaps** between past interactions and the current event.

---

## Project structure

```
.
├── mmctr_ctr_prediction.ipynb   # full pipeline
├── requirements.txt
└── README.md
```

Expected folder layout on Google Drive (created by the notebook if missing):

```
MMCTR_Work_x2/
├── data/MicroLens_1M_x2/        # train, valid, test_unlabeled, item_info
├── models/                      # best_model.pt
└── predictions/                 # val/test predictions and submission files
```

**Notebook cells**

| Cell | Role |
|---|---|
| 1. Setup | Imports, paths, seed, embedding and tag tables |
| 2. Dataset and model | Data streaming and model definition |
| 3. Training / inference | Trains the model, or loads a saved one, then predicts |
| 4. Submission check | Verifies the submission file |
| 5. Submission file | Builds `prediction.csv` for the challenge |

---

## How to run

1. Download the MicroLens-1M (x2) data from the challenge page and place it as shown above.
2. Open the notebook in **Google Colab** with a **GPU runtime**.
3. In the first cell, edit `BASE_DIR` to point to your own project folder.
4. Run all cells.
   - If `models/best_model.pt` exists, it is loaded and no training is done.
   - Otherwise the model is trained automatically.
   - To force retraining, set `TRAIN = True` in the training cell.

**Requirements:** see `requirements.txt` (PyTorch, NumPy, pandas, PyArrow, scikit-learn).

**Submission format:** a CSV file `prediction.csv` with the columns `ID` and `Task1&2`
(one predicted click probability per test row), zipped for upload to Codabench.

---

## Reproducibility

Random seeds are fixed (`seed = 42`). Small differences in AUC (of the order of 0.001 to 0.003)
can still appear between runs because of non-deterministic GPU operations.

---

## Possible improvements

- Use the `user_id` feature (only useful if users of the validation and test sets also appear in training).
- Ensemble several models trained with different seeds.
- Add a gradient-boosting model on hand-crafted features and blend it with the neural model.
- Train for more epochs: the validation AUC was still increasing slowly at epoch 10.

---

## References

- Wang et al., *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems*, WWW 2021.
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
- Zhou et al., *Deep Interest Network for Click-Through Rate Prediction*, KDD 2018.
- Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale* (MicroLens), 2023.
- MM-CTR challenge: https://www.codabench.org/competitions/5372/

---

## Author

[Your name] - [Your university / program] - [Link to your video]
