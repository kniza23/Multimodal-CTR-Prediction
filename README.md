# 🎯 CTR Prediction Using a Hybrid Deep Learning Model

## 📌 Project Overview

This project aims to predict the probability that a user will click on a recommended video (CTR – Click-Through Rate).

We developed a hybrid Deep Learning architecture combining four complementary components:

- **Transformer Encoder:** Models the user's sequential behavior.
- **Target-Aware Attention:** Identifies historical interactions relevant to the target video.
- **DCN-V2:** Learns explicit feature interactions.
- **MLP:** Captures complex non-linear relationships.

The model reuses the multimodal embeddings prepared in Task 1 and fine-tunes them during CTR training.

---

## 🏗️ Model Architecture

![CTR Model Architecture](ctr_model_pipeline.png)

### Main Pipeline

1. **Input Features:** Target video, user history, time gaps, and likes/views statistics.
2. **Embedding Layer:** Combines multimodal video embeddings with tag embeddings.
3. **Transformer Encoder:** Learns relationships between the user's historical interactions.
4. **Target-Aware Attention:** Focuses on history items relevant to the target video.
5. **Feature Concatenation:** Combines the target representation, user interests, and additional features into a 516-dimensional vector.
6. **Parallel Branches:** DCN-V2 learns explicit feature interactions, while MLP captures non-linear patterns.
7. **Prediction:** Both branches are combined to produce the final click probability using a Sigmoid function.

---

## 📂 Dataset

We use the **MicroLens_1M_x2** dataset, which includes:

- `item_info.parquet`: Item information, multimodal embeddings, and tags.
- `train.parquet`: Training data.
- `valid.parquet`: Validation data.
- `test_unlabeled.parquet`: Unlabeled test data.

The model uses the following features:
- Target video and the user's last 50 viewed videos.
- Temporal information extracted from interaction timestamps.
- `likes_level` and `views_level` statistics.

---

## ⚙️ Model Training

| Parameter | Value |
|---|---|
| Loss Function | BCEWithLogitsLoss |
| Optimizer | AdamW |
| Learning Rate Scheduler | CosineAnnealingLR |
| Maximum Epochs | 10 |
| Batch Size | 4096 |
| Early Stopping | Patience = 3 |
| Evaluation Metric | AUC |

---

## 📈 Results

The best validation performance achieved:

**Validation AUC: 0.8217**

AUC measures the model's ability to distinguish between positive interactions (clicks) and negative interactions (non-clicks).

---

## 🛠️ Technologies

- Python
- PyTorch
- Pandas & NumPy
- Scikit-learn
- PyArrow / Parquet
- Google Colab

---

## 📝 Conclusion

This project combines sequential modeling, target-aware attention, and feature interaction learning to predict user click behavior.

By integrating multimodal embeddings, user history, temporal information, and engagement statistics, the proposed hybrid architecture achieves a validation AUC of **0.8217**.




---

## 📁 Project Resources

- 📓 [Jupyter Notebook – CTR Model Implementation](mmctr_ctr_prediction.ipynb)
- 🎥 [Hybrid CTR Architecture – Video Explanation](ArchitectureCTR_hybride.mp4)
- 🖼️ [Model Architecture Diagram](ctr_model_pipeline.png)

---
