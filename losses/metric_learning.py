import torch
import torch.nn as nn
import torch.nn.functional as F


def pairwise_distance(embeddings):
    embeddings = F.normalize(embeddings, p=2, dim=1)
    squared_norms = torch.sum(embeddings ** 2, dim=1, keepdim=True)
    distances = squared_norms + squared_norms.t() - 2.0 * embeddings @ embeddings.t()
    return distances.clamp_min(1e-12).sqrt()


class BatchHardTripletLoss(nn.Module):
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings, labels, logits=None):
        distances = pairwise_distance(embeddings)
        labels = labels.view(-1, 1)
        positive_mask = labels.eq(labels.t())
        negative_mask = ~positive_mask

        positive_mask.fill_diagonal_(False)

        hardest_positive = (distances * positive_mask.float()).max(dim=1)[0]
        max_distance = distances.max().detach()
        masked_negative = distances.masked_fill(~negative_mask, max_distance + 1.0)
        hardest_negative = masked_negative.min(dim=1)[0]

        loss = F.relu(hardest_positive - hardest_negative + self.margin).mean()
        return {
            "loss": loss,
            "triplet_loss": float(loss.detach().item()),
        }


class JointClassificationMetricLoss(nn.Module):
    def __init__(
        self,
        margin=0.2,
        triplet_weight=1.0,
        classification_weight=1.0,
        label_smoothing=0.0,
    ):
        super().__init__()
        self.triplet = BatchHardTripletLoss(margin=margin)
        self.triplet_weight = triplet_weight
        self.classification_weight = classification_weight
        self.classification = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, embeddings, labels, logits=None):
        if logits is None:
            raise ValueError("JointClassificationMetricLoss requires logits.")

        triplet_dict = self.triplet(embeddings, labels)
        classification_loss = self.classification(logits, labels)
        total = (
            self.triplet_weight * triplet_dict["loss"]
            + self.classification_weight * classification_loss
        )
        return {
            "loss": total,
            "triplet_loss": float(triplet_dict["triplet_loss"]),
            "classification_loss": float(classification_loss.detach().item()),
        }
