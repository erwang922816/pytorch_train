from __future__ import annotations

from pathlib import Path
import zipfile
from urllib.request import urlopen

from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets.utils import check_integrity
from tqdm import tqdm


class StanfordOnlineProducts(Dataset):
    base_folder = "Stanford_Online_Products"
    url = "ftp://cs.stanford.edu/cs/cvgl/Stanford_Online_Products.zip"
    filename = "Stanford_Online_Products.zip"
    md5 = "7f73d41a2f44250d4779881525aea32e"
    split_files = {
        "train": "Ebay_train.txt",
        "test": "Ebay_test.txt",
    }

    def __init__(
        self,
        root,
        split="train",
        transform=None,
        target_transform=None,
        download=False,
    ):
        self.root = Path(root).expanduser().resolve()
        self.transform = transform
        self.target_transform = target_transform
        self.split = split.lower()

        if self.split not in self.split_files:
            raise ValueError(f"Unsupported split: {split}. Expected one of {tuple(self.split_files)}.")

        if download:
            self.download()

        if not self._check_exists():
            raise RuntimeError(
                "Stanford Online Products dataset not found or incomplete. "
                "Place the extracted dataset under "
                f"'{self.root / self.base_folder}' or use download=True."
            )

        self.dataset_root = self._resolve_dataset_root()
        self.metadata_path = self.dataset_root / self.split_files[self.split]
        self.samples = self._parse_split_file(self.metadata_path)
        self.imgs = self.samples
        self.targets = [label for _, label in self.samples]
        self.labels = self.targets
        self.classes = sorted({label for label in self.targets})

    def _resolve_dataset_root(self):
        direct_root = self.root
        nested_root = self.root / self.base_folder

        if (direct_root / self.split_files["train"]).exists() and (direct_root / self.split_files["test"]).exists():
            return direct_root
        if (nested_root / self.split_files["train"]).exists() and (nested_root / self.split_files["test"]).exists():
            return nested_root
        return nested_root

    def _check_exists(self):
        dataset_root = self._resolve_dataset_root()
        return all((dataset_root / file_name).exists() for file_name in self.split_files.values())

    def _parse_split_file(self, metadata_path):
        samples = []
        with metadata_path.open("r", encoding="utf-8") as file:
            next(file, None)
            for line_number, line in enumerate(file, start=2):
                parts = line.strip().split(maxsplit=3)
                if len(parts) != 4:
                    raise RuntimeError(f"Malformed SOP metadata at {metadata_path}:{line_number}")
                _, class_id, _, relative_path = parts
                image_path = self.dataset_root / relative_path
                if not image_path.exists():
                    raise FileNotFoundError(f"Missing SOP image referenced by metadata: {image_path}")
                label = int(class_id) - 1
                samples.append((image_path, label))
        return samples

    def download(self):
        archive_path = self.root / self.filename
        self.root.mkdir(parents=True, exist_ok=True)

        if not archive_path.exists() or not check_integrity(archive_path, self.md5):
            self._download_archive(archive_path)

        if not check_integrity(archive_path, self.md5):
            raise RuntimeError(f"Downloaded SOP archive failed MD5 check: {archive_path}")

        if not self._check_exists():
            self._extract_archive(archive_path)

    def _download_archive(self, archive_path):
        with urlopen(self.url) as response, archive_path.open("wb") as output_file:
            total_size = response.headers.get("Content-Length")
            total_size = int(total_size) if total_size is not None else None
            progress = tqdm(total=total_size, unit="B", unit_scale=True, desc="Downloading SOP")
            try:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output_file.write(chunk)
                    progress.update(len(chunk))
            finally:
                progress.close()

    def _extract_archive(self, archive_path):
        with zipfile.ZipFile(archive_path, "r") as zip_file:
            members = zip_file.infolist()
            progress = tqdm(total=len(members), desc="Extracting SOP")
            try:
                for member in members:
                    zip_file.extract(member, path=self.root)
                    progress.update(1)
            finally:
                progress.close()

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return image, target, str(path)

    def __len__(self):
        return len(self.samples)
