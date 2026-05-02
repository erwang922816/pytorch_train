import random
from collections import defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms
from datasets.stanford_online_products import StanfordOnlineProducts


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_train_transform(image_size):
    return transforms.Compose(
        [
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def build_eval_transform(image_size):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


class RetrievalDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform
        self.labels = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label, str(path)


class RandomIdentitySampler(Sampler):
    def __init__(self, labels, num_identities=8, num_instances=4):
        self.labels = list(labels)
        self.num_identities = num_identities
        self.num_instances = num_instances
        self.index_dic = defaultdict(list)
        for index, label in enumerate(self.labels):
            self.index_dic[label].append(index)
        self.identities = list(self.index_dic.keys())
        self.length = self._estimate_length()

    def _estimate_length(self):
        total = 0
        for label in self.identities:
            count = len(self.index_dic[label])
            total += max(count, self.num_instances) - max(count, self.num_instances) % self.num_instances
        return total

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)
        for label in self.identities:
            indices = self.index_dic[label].copy()
            if len(indices) < self.num_instances:
                indices.extend(random.choices(indices, k=self.num_instances - len(indices)))
            random.shuffle(indices)
            for start in range(0, len(indices), self.num_instances):
                chunk = indices[start : start + self.num_instances]
                if len(chunk) == self.num_instances:
                    batch_idxs_dict[label].append(chunk)

        available = [label for label in self.identities if len(batch_idxs_dict[label]) > 0]
        final_indices = []
        while len(available) >= self.num_identities:
            selected = random.sample(available, self.num_identities)
            for label in selected:
                final_indices.extend(batch_idxs_dict[label].pop(0))
                if len(batch_idxs_dict[label]) == 0:
                    available.remove(label)
        return iter(final_indices)

    def __len__(self):
        return self.length


def list_images(directory):
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(
        path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS
    )


def gather_folder_samples(split_dir):
    split_dir = Path(split_dir)
    class_names = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
    class_to_index = {name: idx for idx, name in enumerate(class_names)}
    samples = []
    for class_name in class_names:
        class_dir = split_dir / class_name
        for path in list_images(class_dir):
            samples.append((path, class_to_index[class_name]))
    return samples, class_to_index


def build_folder_datasets(data_root, image_size):
    data_root = Path(data_root)
    train_samples, class_to_index = gather_folder_samples(data_root / "train")

    query_dir = data_root / "query"
    gallery_dir = data_root / "gallery"
    if query_dir.exists() and gallery_dir.exists():
        query_samples, _ = gather_folder_samples(query_dir)
        gallery_samples, _ = gather_folder_samples(gallery_dir)
    else:
        query_samples, _ = gather_folder_samples(data_root / "val")
        gallery_samples, _ = gather_folder_samples(data_root / "val")

    metadata = {
        "num_train_classes": len(class_to_index),
        "train_size": len(train_samples),
        "query_size": len(query_samples),
        "gallery_size": len(gallery_samples),
    }
    return (
        RetrievalDataset(train_samples, transform=build_train_transform(image_size)),
        RetrievalDataset(query_samples, transform=build_eval_transform(image_size)),
        RetrievalDataset(gallery_samples, transform=build_eval_transform(image_size)),
        metadata,
    )


def build_sop_datasets(data_root, image_size):
    train_dataset = StanfordOnlineProducts(
        data_root,
        split="train",
        transform=build_train_transform(image_size),
    )
    query_dataset = StanfordOnlineProducts(
        data_root,
        split="test",
        transform=build_eval_transform(image_size),
    )
    gallery_dataset = StanfordOnlineProducts(
        data_root,
        split="test",
        transform=build_eval_transform(image_size),
    )
    num_train_classes = len(set(train_dataset.labels))
    metadata = {
        "num_train_classes": num_train_classes,
        "train_size": len(train_dataset),
        "query_size": len(query_dataset),
        "gallery_size": len(gallery_dataset),
    }
    return train_dataset, query_dataset, gallery_dataset, metadata


def build_datasets(data_root, dataset_type, image_size):
    if dataset_type == "sop":
        return build_sop_datasets(data_root, image_size)
    return build_folder_datasets(data_root, image_size)
