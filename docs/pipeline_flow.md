# Retrieval Pipeline Flow

```mermaid
flowchart TD
    A["Dataset Preparation"] --> B["Image Preprocessing and Augmentation"]
    B --> C["ResNet50 Backbone"]
    C --> D["Optional Attention Module (SE / CBAM)"]
    D --> E["Global Pooling + Embedding Head"]
    E --> F["Joint Training"]
    F --> F1["Classification Loss"]
    F --> F2["Triplet Loss"]
    E --> G["Feature Embeddings"]
    G --> H["Similarity Computation"]
    H --> I["Top-K Retrieval"]
    I --> J["Evaluation: mAP / Recall@K"]
    I --> K["Visualization: Retrieval Results"]
    G --> L["Feature Projection Visualization"]
```

## Figure usage suggestion

- Thesis method chapter: use the Mermaid chart as the overall framework figure.
- Experiment chapter: combine this flow with retrieval examples and feature projection.
