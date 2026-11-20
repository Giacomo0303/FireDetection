import argparse
import csv
import os
import re
from random import seed, shuffle

import config as cfg
from src.prepare_datasets_cart import (
    process_cart,
    process_fireman,
    process_fireman_unimodal_rgb,
    process_flame2,
    process_flame3,
)
from src.thermal_preprocess import ensure_thermal_cache_batch

data_path = cfg.DATA_PATH

RGBT3M_SPLIT_VIDEOS = {
    "train": {"video1", "video3", "video5", "video8"},
    "val": {"video2", "video10"},
    "test": {"video4", "video9"},
}


def _natural_sort_key(path_or_name):
    parts = re.split(r"(\d+)", os.path.basename(path_or_name))
    return [int(p) if p.isdigit() else p for p in parts]


def _has_fire_bbox(label_path):
    if not os.path.isfile(label_path):
        return False
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if parts and int(parts[0]) == 1:
                return True
    return False


def _to_cls_only_rows(pairs):
    return [(rgb, th, float(lbl), 1, "", 0) for rgb, th, lbl in pairs]


def _assign_rgbt3m_has_cls(has_fire, target_split, fire_counter, train_cls_step, val_cls_step):
    if has_fire:
        label = 1.0
        if target_split == "train":
            has_cls = 1 if (fire_counter % train_cls_step == 0) else 0
        elif target_split == "val":
            has_cls = 1 if (fire_counter % val_cls_step == 0) else 0
        else:
            has_cls = 0
        return label, has_cls, fire_counter + 1

    # Smoke-only in RGBT-3M: zero bbox fire (hard negative per objectness),
    # escluso dalla loss di classificazione binaria per evitare ambiguita' con FLAME/FireMan.
    return 0.0, 0, fire_counter


def process_rgbt3m_multitask(
    split_mode="official",
    train_cls_step=6,
    val_cls_step=10,
    official_val_mod=7,
    force_cache=False,
):
    """Carica RGBT-3M in modalita' 'official' (6:1:3 con test ufficiale 3366) o 'video' (Split 1)."""
    rgbt3m_path = os.path.join(data_path, "RGBT-3M")
    video_to_split = {
        vid: split_name
        for split_name, vids in RGBT3M_SPLIT_VIDEOS.items()
        for vid in vids
    }

    records_by_key = {}
    cache_tasks = []
    for orig_split in ["train", "test"]:
        rgb_dir = os.path.join(rgbt3m_path, "rgb", orig_split)
        thermal_dir = os.path.join(rgbt3m_path, "thermal", orig_split)
        thermal_wh_dir = os.path.join(rgbt3m_path, "thermal_whitehot", orig_split)
        labels_dir = os.path.join(rgbt3m_path, "labels", orig_split)

        for img_name in sorted(os.listdir(rgb_dir)):
            if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            vid_id = img_name.split("_")[0]
            if split_mode == "video" and vid_id not in video_to_split:
                continue

            rgb_path = os.path.join(rgb_dir, img_name)
            src_thermal_path = os.path.join(thermal_dir, img_name)
            thermal_path = os.path.join(thermal_wh_dir, img_name)
            stem = os.path.splitext(img_name)[0]
            bbox_path = os.path.join(labels_dir, f"{stem}.txt")
            if not (os.path.isfile(src_thermal_path) and os.path.isfile(bbox_path)):
                continue

            cache_tasks.append(("rgbt3m", src_thermal_path, thermal_path))
            has_fire = _has_fire_bbox(bbox_path)
            key = (orig_split, vid_id) if split_mode == "official" else vid_id
            records_by_key.setdefault(key, []).append(
                (rgb_path, thermal_path, bbox_path, has_fire)
            )

    ensure_thermal_cache_batch(cache_tasks, force=force_cache)

    splits = {"train": [], "val": [], "test": []}
    fire_counters = {"train": 0, "val": 0, "test": 0}

    for key, items in sorted(records_by_key.items()):
        items.sort(key=lambda x: _natural_sort_key(x[0]))
        if split_mode == "official":
            orig_split, _ = key
            for i, (rgb_path, thermal_path, bbox_path, has_fire) in enumerate(items):
                if orig_split == "test":
                    target_split = "test"
                else:
                    target_split = "val" if (i % official_val_mod == 0) else "train"
                label, has_cls, fire_counters[target_split] = _assign_rgbt3m_has_cls(
                    has_fire, target_split, fire_counters[target_split], train_cls_step, val_cls_step
                )
                splits[target_split].append(
                    (rgb_path, thermal_path, label, has_cls, bbox_path, 1)
                )
        else:
            target_split = video_to_split[key]
            fire_counter = 0
            for rgb_path, thermal_path, bbox_path, has_fire in items:
                label, has_cls, fire_counter = _assign_rgbt3m_has_cls(
                    has_fire, target_split, fire_counter, train_cls_step, val_cls_step
                )
                splits[target_split].append(
                    (rgb_path, thermal_path, label, has_cls, bbox_path, 1)
                )

    return splits


def _summarize(name, rows):
    n_tot = len(rows)
    n_cls = sum(r[3] for r in rows)
    n_cls_pos = sum(1 for r in rows if r[3] == 1 and r[2] == 1.0)
    n_cls_neg = sum(1 for r in rows if r[3] == 1 and r[2] == 0.0)
    n_box = sum(r[5] for r in rows)
    n_box_fire = sum(1 for r in rows if r[5] == 1 and r[2] == 1.0)
    n_box_neg = sum(1 for r in rows if r[5] == 1 and r[2] == 0.0)
    print(
        f"[{name:12s}] tot={n_tot:5d} | "
        f"cls={n_cls:4d} (pos={n_cls_pos:4d}, neg={n_cls_neg:4d}) | "
        f"det={n_box:4d} (fire={n_box_fire:4d}, smoke_only={n_box_neg:4d})"
    )


def main(force_cache=False):
    flame2 = process_flame2(force_cache=force_cache)
    flame3 = process_flame3()
    fireman = process_fireman(force_cache=force_cache)
    cart_samples = process_cart()
    unimodal_rgb = process_fireman_unimodal_rgb()
    rgbt3m = process_rgbt3m_multitask(
        split_mode="official",
        train_cls_step=6,
        val_cls_step=10,
        official_val_mod=7,
        force_cache=force_cache,
    )

    train_rows = [
        *_to_cls_only_rows(flame2["train"]),
        *_to_cls_only_rows(fireman["train"]),
        *_to_cls_only_rows(cart_samples),
        *_to_cls_only_rows(unimodal_rgb),
        *rgbt3m["train"],
    ]
    val_rows = [
        *_to_cls_only_rows(flame2["val"]),
        *_to_cls_only_rows(fireman["val"]),
        *rgbt3m["val"],
    ]
    test_cls_rows = _to_cls_only_rows(flame3["test"])
    test_box_rows = rgbt3m["test"]

    seed(42)
    shuffle(train_rows)

    header = ["rgb_path", "thermal_path", "label", "has_cls", "bbox_path", "has_bbox"]
    out_files = [
        ("train_det.csv", train_rows),
        ("val_det.csv", val_rows),
        ("test_cls_det.csv", test_cls_rows),
        ("test_box_det.csv", test_box_rows),
    ]

    for fname, rows in out_files:
        _summarize(fname, rows)
        with open(os.path.join(data_path, fname), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force-cache",
        action="store_true",
        help="Rigenera da zero tutte le immagini termiche WhiteHot in cache.",
    )
    args = parser.parse_args()
    main(force_cache=args.force_cache)
