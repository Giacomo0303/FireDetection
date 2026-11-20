import os

import pandas as pd
import torch
import torchvision.transforms.v2 as T
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors


def _load_rgbt_tensor(rgb_path, thermal_path, to_tensor):
    has_thermal = (
        isinstance(thermal_path, str)
        and not pd.isna(thermal_path)
        and len(thermal_path.strip()) > 0
    )

    raw_rgb = Image.open(rgb_path).convert("RGB")
    rgb_tensor = to_tensor(raw_rgb)

    if has_thermal:
        raw_thermal = Image.open(thermal_path).convert("L")
        thermal_tensor = to_tensor(raw_thermal)
    else:
        thermal_tensor = torch.zeros(
            (1, rgb_tensor.shape[1], rgb_tensor.shape[2]), dtype=torch.float32
        )

    rgbt_tensor = torch.cat([rgb_tensor, thermal_tensor], dim=0)
    return rgbt_tensor, has_thermal


class FireClassificationDataset(Dataset):
    def __init__(self, path, resolution=256, split="train"):
        super().__init__()

        self.split = split
        if split == "train":
            self.data = pd.read_csv(os.path.join(path, "train_set.csv"))
        elif split == "val":
            self.data = pd.read_csv(os.path.join(path, "val_set.csv"))
        elif split == "test":
            self.data = pd.read_csv(os.path.join(path, "test_set.csv"))
        else:
            raise ValueError(
                f"Split '{split}' non valido. Usa 'train', 'val' o 'test'."
            )

        self.resolution = resolution

        self.to_tensor = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])

        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406, 0.5], std=[0.229, 0.224, 0.225, 0.5]
        )

        if self.split == "train":
            self.transforms = T.Compose(
                [
                    T.Resize((self.resolution, self.resolution)),
                    T.RandomHorizontalFlip(p=0.5),
                    T.RandomVerticalFlip(p=0.5),
                    T.RandomRotation(degrees=15),
                    self.normalize,
                ]
            )
        else:
            self.transforms = T.Compose(
                [
                    T.Resize((self.resolution, self.resolution), antialias=True),
                    self.normalize,
                ]
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample_info = self.data.iloc[index]
        rgb_path, thermal_path, label = (
            sample_info["rgb_path"],
            sample_info["thermal_path"],
            sample_info["label"],
        )

        rgbt_tensor, has_thermal = _load_rgbt_tensor(
            rgb_path, thermal_path, self.to_tensor
        )
        rgbt_tensor = self.transforms(rgbt_tensor)

        return (
            rgbt_tensor,
            torch.tensor(label, dtype=torch.float32),
            torch.tensor(has_thermal, dtype=torch.bool),
        )


def _load_fire_boxes_xyxy(bbox_path, width, height):
    """Carica le sole bbox 'fire' (classe 1 in RGBT-3M) in coordinate pixel XYXY."""
    if not (isinstance(bbox_path, str) and not pd.isna(bbox_path) and bbox_path.strip()):
        return torch.zeros((0, 4), dtype=torch.float32)

    boxes = []
    with open(bbox_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts or int(parts[0]) != 1:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = max(0.0, (cx - 0.5 * bw) * width)
            y1 = max(0.0, (cy - 0.5 * bh) * height)
            x2 = min(float(width), (cx + 0.5 * bw) * width)
            y2 = min(float(height), (cy + 0.5 * bh) * height)
            if (x2 - x1) > 1e-2 and (y2 - y1) > 1e-2:
                boxes.append([x1, y1, x2, y2])

    if not boxes:
        return torch.zeros((0, 4), dtype=torch.float32)
    return torch.tensor(boxes, dtype=torch.float32)


class FireMultiTaskDataset(Dataset):
    """Dataset multi-task (classificazione + fire bbox) da CSV *_det.csv."""

    SPLIT_FILES = {
        "train": "train_det.csv",
        "val": "val_det.csv",
        "test_cls": "test_cls_det.csv",
        "test_box": "test_box_det.csv",
        "test_box_fireman": "test_box_fireman.csv",
    }

    def __init__(self, path, resolution=256, split="train"):
        super().__init__()
        if split not in self.SPLIT_FILES:
            raise ValueError(
                f"Split '{split}' non valido. Usa uno tra {list(self.SPLIT_FILES.keys())}."
            )

        self.split = split
        self.resolution = resolution
        self.data = pd.read_csv(os.path.join(path, self.SPLIT_FILES[split]))

        self.to_tensor = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406, 0.5], std=[0.229, 0.224, 0.225, 0.5]
        )

        self.cls_train_transforms = T.Compose(
            [
                T.Resize((self.resolution, self.resolution)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.RandomRotation(degrees=15),
                self.normalize,
            ]
        )
        # Sui frame con bbox escludiamo la rotazione a 15 gradi per non distorcere le micro-box,
        # aggiungendo scala (0.8-1.2x) e traslazione (+-10%) coerenti con immagine e bbox.
        self.det_train_transforms = T.Compose(
            [
                T.Resize((self.resolution, self.resolution)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.8, 1.2)),
                T.ClampBoundingBoxes(),
                T.SanitizeBoundingBoxes(min_size=2.0, labels_getter="default"),
                self.normalize,
            ]
        )
        self.eval_transforms = T.Compose(
            [
                T.Resize((self.resolution, self.resolution), antialias=True),
                self.normalize,
            ]
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        rgb_path = row["rgb_path"]
        thermal_path = row["thermal_path"]
        label = float(row["label"])
        has_cls = bool(int(row["has_cls"]))
        has_bbox = bool(int(row["has_bbox"]))
        bbox_path = row["bbox_path"]
        ignore_bbox_path = (
            row["ignore_bbox_path"] if "ignore_bbox_path" in self.data.columns else ""
        )

        rgbt_tensor, has_thermal = _load_rgbt_tensor(
            rgb_path, thermal_path, self.to_tensor
        )
        _, h_img, w_img = rgbt_tensor.shape

        if has_bbox:
            boxes_px = _load_fire_boxes_xyxy(bbox_path, w_img, h_img)
            ignore_px = _load_fire_boxes_xyxy(ignore_bbox_path, w_img, h_img)
            img_tv = tv_tensors.Image(rgbt_tensor)
            tf = (
                self.det_train_transforms
                if self.split == "train"
                else self.eval_transforms
            )
            all_px = torch.cat([boxes_px, ignore_px], dim=0)
            box_types = torch.cat(
                [
                    torch.ones(len(boxes_px), dtype=torch.long),
                    torch.full((len(ignore_px),), 2, dtype=torch.long),
                ]
            )
            sample = {
                "image": img_tv,
                "boxes": tv_tensors.BoundingBoxes(
                    all_px, format="XYXY", canvas_size=(h_img, w_img)
                ),
                "labels": box_types,
            }
            out = tf(sample)
            rgbt_out = out["image"].as_subclass(torch.Tensor)
            out_boxes = out["boxes"].as_subclass(torch.Tensor)
            out_labels = out["labels"]
            boxes_norm = (out_boxes[out_labels == 1] / float(self.resolution)).clamp(
                0.0, 1.0
            )
            ignore_norm = (out_boxes[out_labels == 2] / float(self.resolution)).clamp(
                0.0, 1.0
            )
        else:
            tf = (
                self.cls_train_transforms
                if self.split == "train"
                else self.eval_transforms
            )
            rgbt_out = tf(rgbt_tensor)
            boxes_norm = torch.zeros((0, 4), dtype=torch.float32)
            ignore_norm = torch.zeros((0, 4), dtype=torch.float32)

        return (
            rgbt_out,
            torch.tensor(label, dtype=torch.float32),
            torch.tensor(has_thermal, dtype=torch.bool),
            torch.tensor(has_cls, dtype=torch.bool),
            torch.tensor(has_bbox, dtype=torch.bool),
            boxes_norm,
            ignore_norm,
        )


def multitask_collate_fn(batch):
    rgbts, labels, has_ths, has_clss, has_bboxes, boxes_list, ignore_boxes_list = zip(
        *batch
    )
    return (
        torch.stack(rgbts, dim=0),
        torch.stack(labels, dim=0),
        torch.stack(has_ths, dim=0),
        torch.stack(has_clss, dim=0),
        torch.stack(has_bboxes, dim=0),
        list(boxes_list),
        list(ignore_boxes_list),
    )
