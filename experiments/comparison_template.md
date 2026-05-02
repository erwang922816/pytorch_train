# Fine-Grained Retrieval Experiment Template

## 1. Experimental Setting

- Dataset:
- Split:
- Image size:
- Batch sampler:
- Optimizer:
- Learning rate:
- Epochs:
- Embedding dimension:
- Evaluation metrics: `mAP`, `Recall@1`, `Recall@5`, `Recall@10`

## 2. Main Comparison

| Model | Attention | Loss | mAP | Recall@1 | Recall@5 | Recall@10 | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet50 baseline | None | Triplet |  |  |  |  |  |
| ResNet50 baseline | None | CE + Triplet |  |  |  |  |  |
| ResNet50 + SE | SE | CE + Triplet |  |  |  |  |  |
| ResNet50 + CBAM | CBAM | CE + Triplet |  |  |  |  |  |

## 3. Ablation Study

| Ablation Item | Setting | mAP | Recall@1 | Recall@5 | Recall@10 | Conclusion |
| --- | --- | --- | --- | --- | --- | --- |
| Attention module | None vs SE vs CBAM |  |  |  |  |  |
| Loss design | Triplet vs CE + Triplet |  |  |  |  |  |
| Embedding dimension | 256 vs 512 vs 1024 |  |  |  |  |  |
| Pretraining | ImageNet init vs scratch |  |  |  |  |  |

## 4. Qualitative Analysis

- Retrieval result figures:
- Failure cases:
- Feature visualization:
- Interpretation:

## 5. Paper Figure Checklist

- Overall pipeline figure
- Baseline vs attention block structure figure
- Retrieval examples figure
- Feature projection figure
