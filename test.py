import argparse

import torch
from torch.utils.data import DataLoader

from datasets import build_datasets
from model import create_model
from utils import evaluate_retrieval, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a fine-grained image retrieval model.")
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
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--recall-k", type=int, nargs="+", default=[1, 5, 10])
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    _, query_dataset, gallery_dataset, metadata = build_datasets(
        data_root=args.data_root,
        dataset_type=args.dataset_type,
        image_size=args.image_size,
    )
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
    metrics = evaluate_retrieval(model, query_loader, gallery_loader, device=device, ks=args.recall_k)

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
