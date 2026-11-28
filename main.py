import logging
import os
import shutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config as cfg
from src.datasets import (
    FireClassificationDataset,
    FireMultiTaskDataset,
    multitask_collate_fn,
)
from src.models import MultiTaskModel, SingleClassifierModel
from src.train import (
    eval_model,
    eval_multitask,
    save_detection_samples,
    train_model,
    train_multitask,
)


def setup_logging(log_file):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_file, mode="w"),
            logging.StreamHandler(),
        ],
    )
    for noisy_logger in ("httpx", "httpcore", "huggingface_hub", "timm"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def _log_cls_metrics(branch_dict, title="CLS"):
    logging.info(f"[{title}]")
    logging.info(
        "  Branch  |  Loss  |   Acc   | BalAcc  |   F1    |  Prec   |   Rec   |  FN |  FP |  TP |  TN"
    )
    for branch_key, label_str in [
        ("fused", "FUSED"),
        ("rgb", "RGB"),
        ("thermal", "THERMAL"),
    ]:
        if branch_key not in branch_dict:
            continue
        m = branch_dict[branch_key]
        logging.info(
            f"  {label_str:<7s} | {m['loss']:6.4f} | "
            f"{m['acc'] * 100:6.2f}% | {m['bal_acc'] * 100:6.2f}% | "
            f"{m['f1'] * 100:6.2f}% | {m['precision'] * 100:6.2f}% | "
            f"{m['recall'] * 100:6.2f}% | "
            f"{m['fn']:3d} | {m['fp']:3d} | {m['tp']:3d} | {m['tn']:3d}"
        )


def _log_det_metrics(det_dict, title="DET - RGBT-3M"):
    op30 = det_dict["op_30"]
    op50 = det_dict["op_50"]
    bf1 = det_dict["best_f1"]
    logging.info(
        f"[{title} ({det_dict['num_images']} imgs, {det_dict['total_gt']} GT)]"
    )
    logging.info(
        f"  Loss: {det_dict['loss']:.4f} "
        f"(obj {det_dict['loss_obj']:.3f}, ciou {det_dict['loss_ciou']:.3f}, l1 {det_dict['loss_l1']:.3f}) | "
        f"AP@0.50: {det_dict['ap50']:.4f} | AP@0.25: {det_dict['ap25']:.4f} | "
        f"mIoU(TP): {det_dict['mean_iou']:.4f}"
    )
    logging.info(
        f"  Center-Hit@0.30: {det_dict['center_hit_30'] * 100:.2f}% | "
        f"Neg FP(@0.30/@0.50): {det_dict['neg_fp_30']} / {det_dict['neg_fp_50']} ({det_dict['num_neg_images']} neg imgs)"
    )
    logging.info(
        "  Soglia         |  Prec   |   Rec   |   F1    |   TP |   FP |   FN"
    )
    for label, op in [
        ("conf >= 0.30", op30),
        ("conf >= 0.50", op50),
        (f"bestF1 @ {bf1['conf']:.2f}", bf1),
    ]:
        logging.info(
            f"  {label:<14s} | {op['precision'] * 100:6.2f}% | {op['recall'] * 100:6.2f}% | "
            f"{op['f1'] * 100:6.2f}% | {op['tp']:4d} | {op['fp']:4d} | {op['fn']:4d}"
        )


def _evaluate_multitask_checkpoint(
    model,
    device,
    val_cls_loss_fn,
    test_cls_loader,
    test_box_loader,
    test_box_set,
    vis_rgbt_path,
    test_box_fireman_loader=None,
    test_box_fireman_set=None,
    vis_fireman_path=None,
):
    cls_res = eval_multitask(
        model, test_cls_loader, val_cls_loss_fn, device, desc="[Test Cls FLAME3]"
    )
    _log_cls_metrics(cls_res["cls"], title="CLS - FLAME3")

    for det_key, det_title in [
        ("det", "DET - RGBT-3M (FUSED)"),
        ("det_rgb", "DET - RGBT-3M (RGB-only)"),
        ("det_thermal", "DET - RGBT-3M (TH-only)"),
    ]:
        box_res = eval_multitask(
            model,
            test_box_loader,
            val_cls_loss_fn,
            device,
            desc=f"[Test {det_title}]",
            det_key=det_key,
        )
        _log_det_metrics(box_res["det"], title=det_title)

    save_detection_samples(
        model,
        test_box_set,
        vis_rgbt_path,
        device,
        num_samples=8,
        score_thresh=0.30,
        det_key="det",
    )

    if test_box_fireman_loader is not None and test_box_fireman_set is not None:
        fm_res = eval_multitask(
            model,
            test_box_fireman_loader,
            val_cls_loss_fn,
            device,
            desc="[Test Det FireMan RGB]",
            det_key="det_rgb",
        )
        _log_det_metrics(fm_res["det"], title="DET - FireMan RGB Test")
        if vis_fireman_path:
            save_detection_samples(
                model,
                test_box_fireman_set,
                vis_fireman_path,
                device,
                num_samples=8,
                score_thresh=0.30,
                det_key="det_rgb",
            )


def run_multitask(device):
    train_set = FireMultiTaskDataset(
        path=cfg.DATA_PATH, resolution=cfg.RESOLUTION, split="train"
    )
    val_set = FireMultiTaskDataset(
        path=cfg.DATA_PATH, resolution=cfg.RESOLUTION, split="val"
    )
    test_cls_set = FireMultiTaskDataset(
        path=cfg.DATA_PATH, resolution=cfg.RESOLUTION, split="test_cls"
    )
    test_box_set = FireMultiTaskDataset(
        path=cfg.DATA_PATH, resolution=cfg.RESOLUTION, split="test_box"
    )
    fireman_test_csv = os.path.join(cfg.DATA_PATH, "test_box_fireman.csv")
    test_box_fireman_set = (
        FireMultiTaskDataset(
            path=cfg.DATA_PATH, resolution=cfg.RESOLUTION, split="test_box_fireman"
        )
        if os.path.exists(fireman_test_csv)
        else None
    )

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        num_workers=cfg.NUM_WORKERS,
        collate_fn=multitask_collate_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.BATCH_SIZE,
        pin_memory=True,
        num_workers=cfg.NUM_WORKERS // 2,
        collate_fn=multitask_collate_fn,
    )
    test_cls_loader = DataLoader(
        test_cls_set,
        batch_size=cfg.BATCH_SIZE,
        pin_memory=True,
        num_workers=cfg.NUM_WORKERS // 2,
        collate_fn=multitask_collate_fn,
    )
    test_box_loader = DataLoader(
        test_box_set,
        batch_size=cfg.BATCH_SIZE,
        pin_memory=True,
        num_workers=cfg.NUM_WORKERS // 2,
        collate_fn=multitask_collate_fn,
    )
    test_box_fireman_loader = (
        DataLoader(
            test_box_fireman_set,
            batch_size=cfg.BATCH_SIZE,
            pin_memory=True,
            num_workers=cfg.NUM_WORKERS // 2,
            collate_fn=multitask_collate_fn,
        )
        if test_box_fireman_set is not None
        else None
    )

    fusion_mode = getattr(cfg, "FUSION_MODE", "max_norm")
    det_lr_mult = getattr(cfg, "DET_LR_MULT", 1.0)
    cls_lr_mult = getattr(cfg, "CLS_LR_MULT", 1.0)
    w_df = getattr(cfg, "DET_BRANCH_W_FUSED", 1.0)
    w_dr = getattr(cfg, "DET_BRANCH_W_RGB", 0.5)
    w_dt = getattr(cfg, "DET_BRANCH_W_TH", 0.5)
    kd_w = getattr(cfg, "DET_KD_WEIGHT", 0.0)
    kd_s = getattr(cfg, "DET_KD_WARMUP_START", 5)
    kd_e = getattr(cfg, "DET_KD_WARMUP_END", 15)
    okd_w = getattr(cfg, "DET_OBJ_KD_WEIGHT", 0.0)
    okd_t = getattr(cfg, "DET_OBJ_KD_THRESH", 0.05)
    okd_s = getattr(cfg, "DET_OBJ_KD_WARMUP_START", 10)
    okd_e = getattr(cfg, "DET_OBJ_KD_WARMUP_END", 20)
    logging.info("=== RUN MULTI-TASK ===")
    logging.info(
        f"Model: {cfg.MODEL_NAME} ({fusion_mode}) | Res: {cfg.RESOLUTION}x{cfg.RESOLUTION} | "
        f"BS: {cfg.BATCH_SIZE} | Epochs: {cfg.NUM_EPOCHS} (patience {cfg.PATIENCE})"
    )
    logging.info(
        f"LR: cls={cfg.LEARNING_RATE * cls_lr_mult:.2e} (x{cls_lr_mult:.2f}), "
        f"base={cfg.LEARNING_RATE:.2e}, "
        f"det={cfg.LEARNING_RATE * det_lr_mult:.2e} (x{det_lr_mult:.1f}) | WD: {cfg.WEIGHT_DECAY:.1e}"
    )
    logging.info(
        f"Loss weights: cls(f={cfg.LOSS_WEIGHT_FUSED}, r={cfg.LOSS_WEIGHT_RGB}, th={cfg.LOSS_WEIGHT_TH}), "
        f"det={getattr(cfg, 'LOSS_WEIGHT_DET', 1.0)} "
        f"(obj={getattr(cfg, 'DET_W_OBJ', 1.0)}, ciou={getattr(cfg, 'DET_W_CIOU', 1.0)}, l1={getattr(cfg, 'DET_W_L1', 1.0)}; "
        f"branches f={w_df}, r={w_dr}, th={w_dt}; kd={kd_w} warmup ep {kd_s}->{kd_e}; "
        f"okd={okd_w} thr={okd_t} warmup ep {okd_s}->{okd_e})"
    )
    fm_len = len(test_box_fireman_set) if test_box_fireman_set is not None else 0
    logging.info(
        f"Data: train={len(train_set)} | val={len(val_set)} | "
        f"test_cls={len(test_cls_set)} | test_box={len(test_box_set)} | "
        f"test_box_fireman={fm_len}"
    )
    model = MultiTaskModel(
        model_name=cfg.MODEL_NAME,
        pretrained=cfg.PRETRAINED,
        num_classes=cfg.NUM_CLASSES,
        drop_rate=cfg.DROP_RATE,
        drop_path_rate=cfg.DROP_PATH_RATE,
        fusion_mode=fusion_mode,
    ).to(device)

    fire_loss_weight = getattr(cfg, "LOSS_CLASS_WEIGHT", 1.0)
    cls_loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([fire_loss_weight], device=device)
    )
    val_cls_loss_fn = nn.BCEWithLogitsLoss()

    cls_only_params = []
    base_params = []
    det_params = []
    for n, p in model.named_parameters():
        if not n.startswith("single_cls_model."):
            det_params.append(p)
        elif (
            n.startswith("single_cls_model.rgb_backbone.layer4.")
            or n.startswith("single_cls_model.thermal_backbone.layer4.")
            or (
                not n.startswith("single_cls_model.rgb_backbone.")
                and not n.startswith("single_cls_model.thermal_backbone.")
            )
        ):
            cls_only_params.append(p)
        else:
            base_params.append(p)

    min_lr = getattr(cfg, "MIN_LR", 0.0)
    optimizer = torch.optim.AdamW(
        [
            {"params": cls_only_params, "lr": cfg.LEARNING_RATE * cls_lr_mult},
            {"params": base_params, "lr": cfg.LEARNING_RATE},
            {"params": det_params, "lr": cfg.LEARNING_RATE * det_lr_mult},
        ],
        weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.SCHEDULER_FACTOR,
        patience=cfg.SCHEDULER_PATIENCE,
        min_lr=[min_lr * cls_lr_mult, min_lr, min_lr * det_lr_mult],
    )

    model, history = train_multitask(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cls_loss_fn=cls_loss_fn,
        val_cls_loss_fn=val_cls_loss_fn,
        optimizer=optimizer,
        num_epochs=cfg.NUM_EPOCHS,
        device=device,
        scheduler=scheduler,
        patience=cfg.PATIENCE,
        save_dir=cfg.SAVE_DIR,
    )

    best_ep = history.get("best_epoch")
    best_det_ep = history.get("best_det_epoch")
    best_ep_tag = f"Ep {best_ep}" if best_ep is not None else "n/d"
    best_det_tag = f"Ep {best_det_ep}" if best_det_ep is not None else "n/d"

    best_model_path = os.path.join(cfg.SAVE_DIR, "best_model.pth")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))

    logging.info("-" * 86)
    logging.info(
        f"=== TEST FINALE - best_model.pth ({best_ep_tag}, miglior Val Cls Loss) ==="
    )
    vis_path = os.path.join(cfg.SAVE_DIR, "det_samples_best_model.png")
    vis_fm_path = os.path.join(cfg.SAVE_DIR, "det_samples_fireman_best_model.png")
    _evaluate_multitask_checkpoint(
        model,
        device,
        val_cls_loss_fn,
        test_cls_loader,
        test_box_loader,
        test_box_set,
        vis_path,
        test_box_fireman_loader=test_box_fireman_loader,
        test_box_fireman_set=test_box_fireman_set,
        vis_fireman_path=vis_fm_path,
    )

    best_det_path = os.path.join(cfg.SAVE_DIR, "best_det_model.pth")
    vis_det_path = os.path.join(cfg.SAVE_DIR, "det_samples_best_det_model.png")
    vis_fm_det_path = os.path.join(
        cfg.SAVE_DIR, "det_samples_fireman_best_det_model.png"
    )
    if os.path.exists(best_det_path):
        if best_ep is not None and best_det_ep == best_ep:
            if os.path.exists(vis_path):
                shutil.copy2(vis_path, vis_det_path)
            if os.path.exists(vis_fm_path):
                shutil.copy2(vis_fm_path, vis_fm_det_path)
            logging.info("-" * 86)
            logging.info(
                f"best_det_model.pth coincide con best_model.pth ({best_det_tag}): valutazione identica."
            )
        else:
            model.load_state_dict(torch.load(best_det_path, map_location=device))
            logging.info("-" * 86)
            logging.info(
                f"=== TEST FINALE - best_det_model.pth ({best_det_tag}, miglior Val AP@0.50) ==="
            )
            _evaluate_multitask_checkpoint(
                model,
                device,
                val_cls_loss_fn,
                test_cls_loader,
                test_box_loader,
                test_box_set,
                vis_det_path,
                test_box_fireman_loader=test_box_fireman_loader,
                test_box_fireman_set=test_box_fireman_set,
                vis_fireman_path=vis_fm_det_path,
            )


def run_classification(device):
    train_set = FireClassificationDataset(
        path=cfg.DATA_PATH, resolution=cfg.RESOLUTION, split="train"
    )
    val_set = FireClassificationDataset(
        path=cfg.DATA_PATH, resolution=cfg.RESOLUTION, split="val"
    )
    test_set = FireClassificationDataset(
        path=cfg.DATA_PATH, resolution=cfg.RESOLUTION, split="test"
    )

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        pin_memory=True,
        num_workers=cfg.NUM_WORKERS,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=cfg.BATCH_SIZE,
        pin_memory=True,
        num_workers=cfg.NUM_WORKERS // 2,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=cfg.BATCH_SIZE,
        pin_memory=True,
        num_workers=cfg.NUM_WORKERS // 2,
    )

    fusion_mode = getattr(cfg, "FUSION_MODE", "sum_norm")
    logging.info(
        f"Inizializzazione SingleClassifierModel ({cfg.MODEL_NAME}, fusion_mode={fusion_mode}) con pesi loss: "
        f"Fused={cfg.LOSS_WEIGHT_FUSED}, RGB={cfg.LOSS_WEIGHT_RGB}, TH={cfg.LOSS_WEIGHT_TH}"
    )
    model = SingleClassifierModel(
        model_name=cfg.MODEL_NAME,
        pretrained=cfg.PRETRAINED,
        num_classes=cfg.NUM_CLASSES,
        drop_rate=cfg.DROP_RATE,
        drop_path_rate=cfg.DROP_PATH_RATE,
        fusion_mode=fusion_mode,
    ).to(device)

    fire_loss_weight = getattr(cfg, "LOSS_CLASS_WEIGHT", 1.0)

    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([fire_loss_weight], device=device)
    )
    val_loss_fn = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.SCHEDULER_FACTOR,
        patience=cfg.SCHEDULER_PATIENCE,
        min_lr=getattr(cfg, "MIN_LR", 0.0),
    )

    model, _ = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        val_loss_fn=val_loss_fn,
        optimizer=optimizer,
        num_epochs=cfg.NUM_EPOCHS,
        device=device,
        scheduler=scheduler,
        patience=cfg.PATIENCE,
        save_dir=cfg.SAVE_DIR,
    )

    best_model_path = os.path.join(cfg.SAVE_DIR, "best_model.pth")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))

    test_metrics = eval_model(model, test_loader, val_loss_fn, device)
    logging.info("-" * 80)
    _log_cls_metrics(test_metrics, title="CLS - TEST")


def main():
    setup_logging(cfg.LOG_FILE)
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")
    task_mode = getattr(cfg, "TASK_MODE", "classification")
    if task_mode == "multitask":
        run_multitask(device)
    elif task_mode == "classification":
        run_classification(device)
    else:
        raise ValueError(f"TASK_MODE non valido: {task_mode}")


if __name__ == "__main__":
    main()
