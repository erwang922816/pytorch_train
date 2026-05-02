import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data import Subset

from datasets import build_datasets
from model import create_model
from utils import compute_map_and_recall, extract_embeddings, load_checkpoint, write_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize retrieval results and feature embeddings.")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset-type", type=str, default="folder", choices=["folder", "sop"])
    parser.add_argument(
        "--model-name",
        type=str,
        default="resnet50_retrieval",
        choices=["resnet50_retrieval", "resnet50_se", "resnet50_cbam"],
    )
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=str, default="outputs/visualization")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--num-queries", type=int, default=5)
    parser.add_argument("--max-query-samples", type=int, default=0)
    parser.add_argument("--max-gallery-samples", type=int, default=0)
    parser.add_argument("--pretrained", action="store_true")
    return parser.parse_args()


def maybe_limit_dataset(dataset, max_samples):
    if max_samples <= 0 or len(dataset) <= max_samples:
        return dataset
    return Subset(dataset, range(max_samples))


def load_image(path, image_size):
    return Image.open(path).convert("RGB").resize((image_size, image_size))


def save_retrieval_grid(query_paths, gallery_paths, sorted_indices, output_dir, image_size, topk, num_queries):
    output_dir.mkdir(parents=True, exist_ok=True)
    total_queries = min(num_queries, len(query_paths))
    for query_index in range(total_queries):
        figure, axes = plt.subplots(1, topk + 1, figsize=(3 * (topk + 1), 3))
        axes[0].imshow(load_image(query_paths[query_index], image_size))
        axes[0].set_title("Query")
        axes[0].axis("off")
        ranked = sorted_indices[query_index, :topk].tolist()
        for rank, gallery_index in enumerate(ranked, start=1):
            axes[rank].imshow(load_image(gallery_paths[gallery_index], image_size))
            axes[rank].set_title(f"Top-{rank}")
            axes[rank].axis("off")
        figure.tight_layout()
        figure.savefig(output_dir / f"retrieval_{query_index:03d}.png", dpi=200)
        plt.close(figure)


def save_feature_projection(embeddings, labels, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    features = embeddings.cpu().numpy()
    labels = labels.cpu().numpy()

    if features.shape[1] >= 2:
        centered = features - features.mean(axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(centered, full_matrices=False)
        projected = u[:, :2] * s[:2]
    else:
        projected = np.pad(features, ((0, 0), (0, max(0, 2 - features.shape[1]))))

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(projected[:, 0], projected[:, 1], c=labels, cmap="tab20", s=8, alpha=0.8)
    plt.colorbar(scatter)
    plt.title("Feature Projection (PCA)")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_projection.png", dpi=200)
    plt.close()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)

    _, query_dataset, gallery_dataset, metadata = build_datasets(
        data_root=args.data_root,
        dataset_type=args.dataset_type,
        image_size=args.image_size,
    )
    query_dataset = maybe_limit_dataset(query_dataset, args.max_query_samples)
    gallery_dataset = maybe_limit_dataset(gallery_dataset, args.max_gallery_samples)
    query_loader = DataLoader(
        query_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    gallery_loader = DataLoader(
        gallery_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = create_model(
        model_name=args.model_name,
        num_classes=metadata["num_train_classes"],
        embedding_dim=args.embedding_dim,
        pretrained=args.pretrained,
    ).to(device)
    load_checkpoint(args.checkpoint, model=model)

    query_embeddings, query_labels, query_paths = extract_embeddings(model, query_loader, device)
    gallery_embeddings, gallery_labels, gallery_paths = extract_embeddings(model, gallery_loader, device)
    metrics, sorted_indices = compute_map_and_recall(
        query_embeddings,
        query_labels,
        gallery_embeddings,
        gallery_labels,
        ks=[1, 5, 10],
        query_paths=query_paths,
        gallery_paths=gallery_paths,
    )

    save_retrieval_grid(
        query_paths=query_paths,
        gallery_paths=gallery_paths,
        sorted_indices=sorted_indices,
        output_dir=output_dir / "retrieval_results",
        image_size=args.image_size,
        topk=args.topk,
        num_queries=args.num_queries,
    )
    save_feature_projection(query_embeddings, query_labels, output_dir=output_dir)
    write_csv(
        output_dir / "metrics.csv",
        fieldnames=["mAP", "Recall@1", "Recall@5", "Recall@10"],
        rows=[metrics],
    )


if __name__ == "__main__":
    main()
