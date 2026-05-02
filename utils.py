import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model, optimizer_name, lr, weight_decay):
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            nesterov=True,
            weight_decay=weight_decay,
        )
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer, scheduler_name, epochs, step_size, gamma):
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if scheduler_name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    return None


def extract_embeddings(model, loader, device, desc="Extract"):
    model.eval()
    embeddings = []
    labels = []
    paths = []

    with torch.no_grad():
        progress = tqdm(loader, total=len(loader), desc=desc, leave=False)
        for images, batch_labels, batch_paths in progress:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            batch_embeddings = F.normalize(outputs["embeddings"], p=2, dim=1)
            embeddings.append(batch_embeddings.cpu())
            labels.append(batch_labels.cpu())
            paths.extend(batch_paths)
            progress.set_postfix(collected=len(paths))
        progress.close()

    return (
        torch.cat(embeddings, dim=0),
        torch.cat(labels, dim=0),
        paths,
    )


def compute_distance_matrix(query_embeddings, gallery_embeddings):
    similarity = query_embeddings @ gallery_embeddings.t()
    return 1.0 - similarity


def compute_map_and_recall(
    query_embeddings,
    query_labels,
    gallery_embeddings,
    gallery_labels,
    ks,
    query_paths=None,
    gallery_paths=None,
):
    distance_matrix = compute_distance_matrix(query_embeddings, gallery_embeddings)
    self_match_mask = None
    if query_paths is not None and gallery_paths is not None:
        self_match_mask = torch.zeros_like(distance_matrix, dtype=torch.bool)
        gallery_lookup = {}
        for index, gallery_path in enumerate(gallery_paths):
            gallery_lookup.setdefault(gallery_path, []).append(index)
        for query_index, query_path in enumerate(query_paths):
            for gallery_index in gallery_lookup.get(query_path, []):
                self_match_mask[query_index, gallery_index] = True
                distance_matrix[query_index, gallery_index] = float("inf")

    sorted_indices = torch.argsort(distance_matrix, dim=1, descending=False)
    matches = gallery_labels[sorted_indices] == query_labels.unsqueeze(1)
    if self_match_mask is not None:
        sorted_self_matches = torch.gather(self_match_mask, dim=1, index=sorted_indices)
        matches = matches & ~sorted_self_matches

    metrics = {}
    for k in ks:
        correct_at_k = matches[:, :k].any(dim=1).float().mean().item()
        metrics[f"Recall@{k}"] = correct_at_k

    average_precisions = []
    for match_row in matches:
        relevant = match_row.nonzero(as_tuple=False).flatten()
        if len(relevant) == 0:
            average_precisions.append(0.0)
            continue
        precisions = []
        for rank in relevant.tolist():
            precision_at_rank = match_row[: rank + 1].float().mean().item()
            precisions.append(precision_at_rank)
        average_precisions.append(float(np.mean(precisions)))
    metrics["mAP"] = float(np.mean(average_precisions))
    return metrics, sorted_indices


def evaluate_retrieval(model, query_loader, gallery_loader, device, ks):
    query_embeddings, query_labels, query_paths = extract_embeddings(
        model,
        query_loader,
        device,
        desc="Extract Query",
    )
    gallery_embeddings, gallery_labels, gallery_paths = extract_embeddings(
        model,
        gallery_loader,
        device,
        desc="Extract Gallery",
    )
    metrics, _ = compute_map_and_recall(
        query_embeddings,
        query_labels,
        gallery_embeddings,
        gallery_labels,
        ks,
        query_paths=query_paths,
        gallery_paths=gallery_paths,
    )
    return metrics


def save_checkpoint(path, model, optimizer, scheduler, epoch, metrics, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "metadata": metadata or {},
    }
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    torch.save(payload, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, map_location="cpu"):
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
