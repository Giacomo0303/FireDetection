import argparse
import csv
import os
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from random import seed, shuffle

from PIL import Image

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

FIREMAN_MC_PAIRS = {
    "train": {
        "video_009": "video_t_01",
        "video_010": "video_t_02",
        "video_011": "video_t_03",
        "video_012": "video_t_04",
        "video_013": "video_t_05",
        "video_015": "video_t_06",
    },
    "val": {
        "video_002": "video_t_01",
        "video_005": "video_t_02",
    },
    "test": {
        "video_002": "video_t_01",
        "video_003": "video_t_02",
    },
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
    return [(rgb, th, float(lbl), 1, "", 0, "") for rgb, th, lbl in pairs]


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
                    (rgb_path, thermal_path, label, has_cls, bbox_path, 1, "")
                )
        else:
            target_split = video_to_split[key]
            fire_counter = 0
            for rgb_path, thermal_path, bbox_path, has_fire in items:
                label, has_cls, fire_counter = _assign_rgbt3m_has_cls(
                    has_fire, target_split, fire_counter, train_cls_step, val_cls_step
                )
                splits[target_split].append(
                    (rgb_path, thermal_path, label, has_cls, bbox_path, 1, "")
                )

    return splits


def _parse_cvat_fire_boxes(xml_path):
    """Estrae le sole bbox 'fire_region' da annotations.xml CVAT in formato YOLO normalizzato."""
    root = ET.parse(xml_path).getroot()
    frames = []
    for ch in root.findall("image"):
        w = float(ch.attrib["width"])
        h = float(ch.attrib["height"])
        stem = os.path.splitext(ch.attrib["name"])[0]
        fire_boxes = []
        for bx in ch.findall("box"):
            if bx.attrib.get("label") != "fire_region":
                continue
            x1 = max(0.0, min(w, float(bx.attrib["xtl"])))
            y1 = max(0.0, min(h, float(bx.attrib["ytl"])))
            x2 = max(0.0, min(w, float(bx.attrib["xbr"])))
            y2 = max(0.0, min(h, float(bx.attrib["ybr"])))
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            if bw <= 1e-4 or bh <= 1e-4:
                continue
            cx = 0.5 * (x1 + x2) / w
            cy = 0.5 * (y1 + y2) / h
            fire_boxes.append((cx, cy, bw, bh))
        frames.append(
            {"stem": stem, "name_jpg": f"{stem}.jpg", "fire_boxes": fire_boxes}
        )
    frames.sort(key=lambda d: _natural_sort_key(d["stem"]))
    return frames


def _write_yolo_fire_txt(txt_path, boxes_yolo):
    if not boxes_yolo:
        return ""
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    with open(txt_path, "w") as f:
        for cx, cy, bw, bh in boxes_yolo:
            f.write(f"1 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
    return txt_path


def _resize_one_rgb(task):
    src_path, dst_path, size, force = task
    if (not force) and os.path.isfile(dst_path):
        return False
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with Image.open(src_path) as im:
        im.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(
            dst_path, quality=95
        )
    return True


def _ensure_rgb_resize_cache_batch(tasks, size=(640, 640), force=False, max_workers=8):
    pending = [
        (src, dst, size, force)
        for src, dst in tasks
        if force or not os.path.isfile(dst)
    ]
    if not pending:
        return 0
    if len(pending) < 32 or max_workers <= 1:
        return sum(1 for t in pending if _resize_one_rgb(t))
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        return sum(1 for done in ex.map(_resize_one_rgb, pending, chunksize=32) if done)


def process_fireman_multiclass_det(force_cache=False):
    """Prepara FireMan Multiclass: coppie RGB+T (con ignore mask termica) + solo-RGB (640x640) + test RGB."""
    mc_base = os.path.join(data_path, "FireMan-UAV-RGBT", "Multiclass")
    rgb_root = os.path.join(mc_base, "Unimodal", "rgb")
    rgb_640_root = os.path.join(mc_base, "Unimodal", f"rgb_{cfg.RESOLUTION}")
    th_root = os.path.join(mc_base, "Unimodal", "thermal")
    th_wh_root = os.path.join(mc_base, "Unimodal", "thermal_whitehot")
    lbl_root = os.path.join(mc_base, "labels_det")

    splits = {"train": [], "test_fireman": []}
    cache_tasks = []
    rgb_cache_tasks = []

    # 1. Train: coppie allineate RGB+T (risoluzione nativa condivisa) + video 4K/1080p solo-RGB (cache 640x640)
    train_rgb_dir = os.path.join(rgb_root, "train")
    train_pairs = FIREMAN_MC_PAIRS["train"]
    for vname in sorted(os.listdir(train_rgb_dir), key=_natural_sort_key):
        vdir = os.path.join(train_rgb_dir, vname)
        xml_path = os.path.join(vdir, "annotations.xml")
        img_dir = os.path.join(vdir, "images")
        if not (os.path.isfile(xml_path) and os.path.isdir(img_dir)):
            continue

        rgb_frames = _parse_cvat_fire_boxes(xml_path)
        if vname in train_pairs:
            tvname = train_pairs[vname]
            tdir = os.path.join(th_root, "train", tvname)
            txml_path = os.path.join(tdir, "annotations.xml")
            timg_dir = os.path.join(tdir, "images")
            twh_dir = os.path.join(th_wh_root, "train", tvname)
            th_by_stem = {fr["stem"]: fr for fr in _parse_cvat_fire_boxes(txml_path)}

            matched = [
                fr
                for fr in rgb_frames
                if fr["stem"] in th_by_stem
                and os.path.isfile(os.path.join(img_dir, fr["name_jpg"]))
                and os.path.isfile(os.path.join(timg_dir, fr["name_jpg"]))
            ]
            step = 8 if any(fr["fire_boxes"] for fr in matched) else 20
            for fr in matched[::step]:
                stem = fr["stem"]
                name_jpg = fr["name_jpg"]
                rgb_path = os.path.join(img_dir, name_jpg)
                src_th = os.path.join(timg_dir, name_jpg)
                dst_th = os.path.join(twh_dir, name_jpg)
                cache_tasks.append(("fireman_mc", src_th, dst_th))

                bbox_path = _write_yolo_fire_txt(
                    os.path.join(lbl_root, "rgb", "train", vname, f"{stem}.txt"),
                    fr["fire_boxes"],
                )
                ign_path = _write_yolo_fire_txt(
                    os.path.join(
                        lbl_root, "thermal_ignore", "train", tvname, f"{stem}.txt"
                    ),
                    th_by_stem[stem]["fire_boxes"],
                )
                label = 1.0 if fr["fire_boxes"] else 0.0
                splits["train"].append(
                    (rgb_path, dst_th, label, 0, bbox_path, 1, ign_path)
                )
        else:
            valid = [
                fr
                for fr in rgb_frames
                if os.path.isfile(os.path.join(img_dir, fr["name_jpg"]))
            ]
            step = 10 if any(fr["fire_boxes"] for fr in valid) else 15
            for fr in valid[::step]:
                stem = fr["stem"]
                src_rgb = os.path.join(img_dir, fr["name_jpg"])
                dst_rgb = os.path.join(rgb_640_root, "train", vname, fr["name_jpg"])
                rgb_cache_tasks.append((src_rgb, dst_rgb))
                bbox_path = _write_yolo_fire_txt(
                    os.path.join(lbl_root, "rgb", "train", vname, f"{stem}.txt"),
                    fr["fire_boxes"],
                )
                label = 1.0 if fr["fire_boxes"] else 0.0
                splits["train"].append((dst_rgb, "", label, 0, bbox_path, 1, ""))

    # 2. Test ufficiale FireMan RGB (solo detection RGB su det_rgb, cache 640x640)
    test_rgb_dir = os.path.join(rgb_root, "test")
    for vname in sorted(os.listdir(test_rgb_dir), key=_natural_sort_key):
        vdir = os.path.join(test_rgb_dir, vname)
        xml_path = os.path.join(vdir, "annotations.xml")
        img_dir = os.path.join(vdir, "images")
        if not (os.path.isfile(xml_path) and os.path.isdir(img_dir)):
            continue
        rgb_frames = [
            fr
            for fr in _parse_cvat_fire_boxes(xml_path)
            if os.path.isfile(os.path.join(img_dir, fr["name_jpg"]))
        ]
        for fr in rgb_frames[::5]:
            stem = fr["stem"]
            src_rgb = os.path.join(img_dir, fr["name_jpg"])
            dst_rgb = os.path.join(rgb_640_root, "test", vname, fr["name_jpg"])
            rgb_cache_tasks.append((src_rgb, dst_rgb))
            bbox_path = _write_yolo_fire_txt(
                os.path.join(lbl_root, "rgb", "test", vname, f"{stem}.txt"),
                fr["fire_boxes"],
            )
            label = 1.0 if fr["fire_boxes"] else 0.0
            splits["test_fireman"].append((dst_rgb, "", label, 0, bbox_path, 1, ""))

    ensure_thermal_cache_batch(cache_tasks, force=force_cache)
    _ensure_rgb_resize_cache_batch(
        rgb_cache_tasks,
        size=(cfg.RESOLUTION, cfg.RESOLUTION),
        force=force_cache,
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
    n_det_rgbt = sum(1 for r in rows if r[5] == 1 and bool(r[1]))
    n_det_rgb = sum(1 for r in rows if r[5] == 1 and not r[1])
    n_ign = sum(1 for r in rows if r[5] == 1 and bool(r[6]))
    print(
        f"[{name:18s}] tot={n_tot:5d} | "
        f"cls={n_cls:4d} (pos={n_cls_pos:4d}, neg={n_cls_neg:4d}) | "
        f"det={n_box:4d} (fire={n_box_fire:4d}, neg={n_box_neg:4d}, "
        f"rgbt={n_det_rgbt:4d}, rgb_only={n_det_rgb:4d}, ign={n_ign:4d})"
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
    fireman_mc = process_fireman_multiclass_det(force_cache=force_cache)

    train_rows = [
        *_to_cls_only_rows(flame2["train"]),
        *_to_cls_only_rows(fireman["train"]),
        *_to_cls_only_rows(cart_samples),
        *_to_cls_only_rows(unimodal_rgb),
        *rgbt3m["train"],
        *fireman_mc["train"],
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

    header = [
        "rgb_path",
        "thermal_path",
        "label",
        "has_cls",
        "bbox_path",
        "has_bbox",
        "ignore_bbox_path",
    ]
    out_files = [
        ("train_det.csv", train_rows),
        ("val_det.csv", val_rows),
        ("test_cls_det.csv", test_cls_rows),
        ("test_box_det.csv", test_box_rows),
        ("test_box_fireman.csv", fireman_mc["test_fireman"]),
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
