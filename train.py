import argparse
import shutil
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from datasets import RandomIdentitySampler, build_datasets
from losses import BatchHardTripletLoss, JointClassificationMetricLoss
from model import create_model
from utils import (
    AverageMeter,
    build_optimizer,
    build_scheduler,
    evaluate_retrieval,
    save_checkpoint,
    seed_everything,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a fine-grained image retrieval model.")
    parser.add_argument("--data-root", type=str, required=True, help="Dataset root directory.")
    parser.add_argument(
        "--dataset-type",
        type=str,
        default="folder",
        choices=["folder", "sop"],
        help="Folder layout or Stanford Online Products metadata layout.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="resnet50_retrieval",
        choices=["resnet50_retrieval", "resnet50_se", "resnet50_cbam"],
    )
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "step", "none"])
    parser.add_argument("--step-size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--triplet-weight", type=float, default=1.0)
    parser.add_argument("--classification-weight", type=float, default=1.0)
    parser.add_argument(
        "--loss-type",
        type=str,
        default="joint",
        choices=["triplet", "joint"],
        help="Use Triplet only or classification + triplet joint training.",
    )
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--identities-per-batch", type=int, default=8)
    parser.add_argument("--instances-per-identity", type=int, default=4)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=str, default="outputs/baseline")
    parser.add_argument("--eval-period", type=int, default=1)
    parser.add_argument("--recall-k", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-query-samples", type=int, default=0)
    parser.add_argument("--max-gallery-samples", type=int, default=0)
    return parser.parse_args()


def build_criterion(args):
    if args.loss_type == "triplet":
        return BatchHardTripletLoss(margin=args.margin)
    return JointClassificationMetricLoss(
        margin=args.margin,
        triplet_weight=args.triplet_weight,
        classification_weight=args.classification_weight,
        label_smoothing=args.label_smoothing,
    )


def maybe_limit_dataset(dataset, max_samples):
    if max_samples <= 0 or len(dataset) <= max_samples:
        return dataset
    return Subset(dataset, range(max_samples))


def backup_existing_run(output_dir):
    tracked_files = ["train_log.csv", "train.log", "best.pth"]
    existing_files = [output_dir / name for name in tracked_files if (output_dir / name).exists()]
    if not existing_files:
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = output_dir.parent / f"{output_dir.name}_backup_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)

    for file_path in existing_files:
        shutil.copy2(file_path, backup_dir / file_path.name)

    return backup_dir


def train_one_epoch(
    model,
    criterion,
    optimizer,
    train_loader,
    device,
    epoch,
    total_epochs,
    max_train_batches=0,
):
    model.train()
    total_meter = AverageMeter()
    triplet_meter = AverageMeter()
    cls_meter = AverageMeter()
    total_batches = len(train_loader)
    if max_train_batches > 0:
        total_batches = min(total_batches, max_train_batches)

    progress = tqdm(
        train_loader,
        total=total_batches,
        desc=f"Train {epoch}/{total_epochs}",
        leave=False,
    )
    for batch_index, (images, labels, _) in enumerate(progress, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss_dict = criterion(outputs["embeddings"], labels, outputs.get("logits"))
        loss = loss_dict["loss"]

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_meter.update(loss.item(), batch_size)
        triplet_meter.update(loss_dict.get("triplet_loss", 0.0), batch_size)
        cls_meter.update(loss_dict.get("classification_loss", 0.0), batch_size)
        progress.set_postfix(
            loss=f"{total_meter.avg:.4f}",
            triplet=f"{triplet_meter.avg:.4f}",
            cls=f"{cls_meter.avg:.4f}",
        )

        if max_train_batches > 0 and batch_index >= max_train_batches:
            break

    progress.close()

    return {
        "loss": total_meter.avg,
        "triplet_loss": triplet_meter.avg,
        "classification_loss": cls_meter.avg,
    }


def main():
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = backup_existing_run(output_dir)
    if backup_dir is not None:
        print(f"Existing run files backed up to: {backup_dir}")

    train_dataset, query_dataset, gallery_dataset, metadata = build_datasets(
        data_root=args.data_root,
        dataset_type=args.dataset_type,
        image_size=args.image_size,
    )
    query_dataset = maybe_limit_dataset(query_dataset, args.max_query_samples)
    gallery_dataset = maybe_limit_dataset(gallery_dataset, args.max_gallery_samples)

    sampler = RandomIdentitySampler(
        train_dataset.labels,
        num_identities=args.identities_per_batch,
        num_instances=args.instances_per_identity,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.identities_per_batch * args.instances_per_identity,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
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
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    criterion = build_criterion(args)
    optimizer = build_optimizer(
        model=model,
        optimizer_name=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(
        optimizer=optimizer,
        scheduler_name=args.scheduler,
        epochs=args.epochs,
        step_size=args.step_size,
        gamma=args.gamma,
    )

    best_recall = -1.0
    log_path = output_dir / "train_log.csv"
    text_log_path = output_dir / "train.log"
    with log_path.open("w", encoding="utf-8") as log_file, text_log_path.open("w", encoding="utf-8") as text_log:
        log_file.write("epoch,loss,triplet_loss,classification_loss,mAP,Recall@1,Recall@5,Recall@10\n")

        for epoch in range(1, args.epochs + 1):
            epoch_header = f"Epoch [{epoch}/{args.epochs}]"
            print(epoch_header)
            text_log.write(f"{epoch_header}\n")
            text_log.flush()
            train_metrics = train_one_epoch(
                model,
                criterion,
                optimizer,
                train_loader,
                device,
                epoch=epoch,
                total_epochs=args.epochs,
                max_train_batches=args.max_train_batches,
            )
            eval_metrics = {"mAP": 0.0}
            for k in args.recall_k:
                eval_metrics[f"Recall@{k}"] = 0.0

            if epoch % args.eval_period == 0:
                eval_metrics = evaluate_retrieval(
                    model=model,
                    query_loader=query_loader,
                    gallery_loader=gallery_loader,
                    device=device,
                    ks=args.recall_k,
                )
                if eval_metrics[f"Recall@{args.recall_k[0]}"] > best_recall:
                    best_recall = eval_metrics[f"Recall@{args.recall_k[0]}"]
                    save_checkpoint(
                        output_dir / "best.pth",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        metrics=eval_metrics,
                        metadata={"args": vars(args), "dataset": metadata},
                    )

            if scheduler is not None:
                scheduler.step()

            recall1 = eval_metrics.get("Recall@1", 0.0)
            recall5 = eval_metrics.get("Recall@5", 0.0)
            recall10 = eval_metrics.get("Recall@10", 0.0)
            print(
                f"epoch {epoch:03d} "
                f"loss={train_metrics['loss']:.4f} "
                f"triplet={train_metrics['triplet_loss']:.4f} "
                f"cls={train_metrics['classification_loss']:.4f} "
                f"mAP={eval_metrics['mAP']:.4f} "
                f"R@1={recall1:.4f} "
                f"R@5={recall5:.4f} "
                f"R@10={recall10:.4f}"
            )
            text_log.write(
                f"epoch {epoch:03d} "
                f"loss={train_metrics['loss']:.4f} "
                f"triplet={train_metrics['triplet_loss']:.4f} "
                f"cls={train_metrics['classification_loss']:.4f} "
                f"mAP={eval_metrics['mAP']:.4f} "
                f"R@1={recall1:.4f} "
                f"R@5={recall5:.4f} "
                f"R@10={recall10:.4f}\n"
            )
            text_log.flush()
            log_file.write(
                f"{epoch},{train_metrics['loss']:.6f},{train_metrics['triplet_loss']:.6f},"
                f"{train_metrics['classification_loss']:.6f},{eval_metrics['mAP']:.6f},"
                f"{recall1:.6f},{recall5:.6f},{recall10:.6f}\n"
            )
            log_file.flush()


if __name__ == "__main__":
    main()
