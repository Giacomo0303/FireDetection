import logging
import os
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
    MulticlassAccuracy,
)

import config as cfg
from src.detection import (
    DetectionEvaluator,
    compute_detection_loss,
    decode_predictions,
)


def _create_branch_metrics(device):
    return {
        "acc": BinaryAccuracy().to(device),
        "bal_acc": MulticlassAccuracy(num_classes=2, average="macro").to(device),
        "f1": BinaryF1Score().to(device),
        "precision": BinaryPrecision().to(device),
        "recall": BinaryRecall().to(device),
        "tp": 0,
        "fp": 0,
        "tn": 0,
        "fn": 0,
    }


def _update_branch_metrics(m_dict, logits, y_int):
    preds = (logits > 0.0).long()
    m_dict["acc"].update(preds, y_int)
    m_dict["bal_acc"].update(preds, y_int)
    m_dict["f1"].update(preds, y_int)
    m_dict["precision"].update(preds, y_int)
    m_dict["recall"].update(preds, y_int)

    m_dict["tp"] += ((preds == 1) & (y_int == 1)).sum().item()
    m_dict["fp"] += ((preds == 1) & (y_int == 0)).sum().item()
    m_dict["tn"] += ((preds == 0) & (y_int == 0)).sum().item()
    m_dict["fn"] += ((preds == 0) & (y_int == 1)).sum().item()


def _compute_branch_metrics(m_dict, avg_loss):
    return {
        "loss": avg_loss,
        "acc": m_dict["acc"].compute().item(),
        "bal_acc": m_dict["bal_acc"].compute().item(),
        "f1": m_dict["f1"].compute().item(),
        "precision": m_dict["precision"].compute().item(),
        "recall": m_dict["recall"].compute().item(),
        "tp": m_dict["tp"],
        "fp": m_dict["fp"],
        "tn": m_dict["tn"],
        "fn": m_dict["fn"],
    }


def train_epoch(model, train_loader, loss_fn, optimizer, scaler, device, epoch=1):
    model.train()
    epoch_loss_tot = 0.0
    epoch_loss_fused = 0.0
    epoch_loss_rgb = 0.0
    epoch_loss_th = 0.0
    is_dual = False

    w_fused = getattr(cfg, "LOSS_WEIGHT_FUSED", 1.0)
    w_rgb = getattr(cfg, "LOSS_WEIGHT_RGB", 0.5)
    w_th = getattr(cfg, "LOSS_WEIGHT_TH", 0.5)

    pbar = tqdm(train_loader, desc=f"Epoca {epoch:02d} [Train]", leave=False)
    for batch in pbar:
        x = batch[0].to(device, non_blocking=True)
        y = batch[1].to(device, non_blocking=True)
        has_th = (
            batch[2].to(device, non_blocking=True)
            if len(batch) > 2
            else torch.ones_like(y, dtype=torch.bool)
        )
        smoothing = getattr(cfg, "LABEL_SMOOTHING", 0.1)
        y_float = y.float() * (1.0 - smoothing) + 0.5 * smoothing

        optimizer.zero_grad(set_to_none=True)

        device_type = "cuda" if "cuda" in str(device) else "cpu"
        with torch.amp.autocast(device_type=device_type, dtype=torch.float16):
            output = model(x)
            if isinstance(output, dict):
                is_dual = True
                l_rgb = loss_fn(output["rgb"], y_float)
                if has_th.all():
                    l_fused = loss_fn(output["fused"], y_float)
                    l_th = loss_fn(output["thermal"], y_float)
                elif has_th.any():
                    l_fused = loss_fn(output["fused"][has_th], y_float[has_th])
                    l_th = loss_fn(output["thermal"][has_th], y_float[has_th])
                else:
                    l_fused = torch.zeros((), device=device, dtype=l_rgb.dtype)
                    l_th = torch.zeros((), device=device, dtype=l_rgb.dtype)
                loss = w_fused * l_fused + w_rgb * l_rgb + w_th * l_th
            else:
                logits = output.squeeze(1)
                l_fused = loss_fn(logits, y_float)
                loss = l_fused

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_loss_tot += loss.item()
        epoch_loss_fused += l_fused.item()
        if is_dual:
            epoch_loss_rgb += l_rgb.item()
            epoch_loss_th += l_th.item()
            pbar.set_postfix(
                tot=f"{loss.item():.3f}",
                fus=f"{l_fused.item():.3f}",
                rgb=f"{l_rgb.item():.3f}",
                th=f"{l_th.item():.3f}",
            )
        else:
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    n = len(train_loader)
    if is_dual:
        return {
            "loss": epoch_loss_fused / n,
            "loss_tot": epoch_loss_tot / n,
            "loss_fused": epoch_loss_fused / n,
            "loss_rgb": epoch_loss_rgb / n,
            "loss_th": epoch_loss_th / n,
        }
    return epoch_loss_tot / n


def eval_model(model, val_loader, loss_fn, device):
    model.eval()
    val_loss_tot = 0.0
    val_loss_fused = 0.0
    val_loss_rgb = 0.0
    val_loss_th = 0.0
    is_dual = False

    w_fused = getattr(cfg, "LOSS_WEIGHT_FUSED", 1.0)
    w_rgb = getattr(cfg, "LOSS_WEIGHT_RGB", 0.5)
    w_th = getattr(cfg, "LOSS_WEIGHT_TH", 0.5)

    m_fused = _create_branch_metrics(device)
    m_rgb = _create_branch_metrics(device)
    m_th = _create_branch_metrics(device)

    pbar = tqdm(val_loader, desc="[Validation]", leave=False)
    with torch.no_grad():
        for batch in pbar:
            x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
            y_float = y.float()
            y_int = y.long()

            device_type = "cuda" if "cuda" in str(device) else "cpu"
            with torch.amp.autocast(device_type=device_type, dtype=torch.float16):
                output = model(x)
                if isinstance(output, dict):
                    is_dual = True
                    l_fused = loss_fn(output["fused"], y_float)
                    l_rgb = loss_fn(output["rgb"], y_float)
                    l_th = loss_fn(output["thermal"], y_float)
                    loss = w_fused * l_fused + w_rgb * l_rgb + w_th * l_th
                else:
                    logits = output.squeeze(1)
                    l_fused = loss_fn(logits, y_float)
                    loss = l_fused

            val_loss_tot += loss.item()
            val_loss_fused += l_fused.item()

            if is_dual:
                val_loss_rgb += l_rgb.item()
                val_loss_th += l_th.item()
                _update_branch_metrics(m_fused, output["fused"], y_int)
                _update_branch_metrics(m_rgb, output["rgb"], y_int)
                _update_branch_metrics(m_th, output["thermal"], y_int)
            else:
                _update_branch_metrics(m_fused, logits, y_int)

    n = len(val_loader)
    res = _compute_branch_metrics(m_fused, val_loss_fused / n)
    if is_dual:
        res["loss_tot"] = val_loss_tot / n
        res["fused"] = dict(res)
        res["rgb"] = _compute_branch_metrics(m_rgb, val_loss_rgb / n)
        res["thermal"] = _compute_branch_metrics(m_th, val_loss_th / n)
    return res


def train_model(
    model,
    train_loader,
    val_loader,
    loss_fn,
    val_loss_fn,
    optimizer,
    num_epochs,
    device,
    scheduler=None,
    patience=5,
    save_dir="checkpoints",
):
    os.makedirs(save_dir, exist_ok=True)
    device_type = "cuda" if "cuda" in str(device) else "cpu"
    scaler = torch.amp.GradScaler(device_type)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_loss_rgb": [],
        "val_loss_th": [],
    }
    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_model_path = os.path.join(save_dir, "best_model.pth")

    logging.info(
        f"Avvio addestramento su {device} per {num_epochs} epoche (Patience Early Stopping: {patience})..."
    )
    logging.info("-" * 80)

    for epoch in range(1, num_epochs + 1):
        train_res = train_epoch(
            model, train_loader, loss_fn, optimizer, scaler, device, epoch=epoch
        )
        val_metrics = eval_model(model, val_loader, val_loss_fn, device)

        if isinstance(train_res, dict):
            train_loss_fused = train_res["loss_fused"]
            history["train_loss"].append(train_loss_fused)
            history["val_loss"].append(val_metrics["loss"])
            history["val_loss_rgb"].append(val_metrics["rgb"]["loss"])
            history["val_loss_th"].append(val_metrics["thermal"]["loss"])

            current_lr = optimizer.param_groups[0]["lr"]
            logging.info(
                f"Epoca [{epoch:02d}/{num_epochs:02d}] | LR: {current_lr:.2e} | "
                f"Train Loss [Tot: {train_res['loss_tot']:.4f} | Fus: {train_loss_fused:.4f} | "
                f"RGB: {train_res['loss_rgb']:.4f} | TH: {train_res['loss_th']:.4f}] | "
                f"Val Fus Loss: {val_metrics['loss']:.4f} - "
                f"Acc: {val_metrics['acc']:.3f} - "
                f"BalAcc: {val_metrics['bal_acc']:.3f} "
                f"(RGB: {val_metrics['rgb']['bal_acc']:.3f} | TH: {val_metrics['thermal']['bal_acc']:.3f}) - "
                f"F1: {val_metrics['f1']:.3f} - "
                f"Rec: {val_metrics['recall']:.3f} (FN: {val_metrics['fn']})"
            )
        else:
            train_loss = train_res
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_metrics["loss"])

            current_lr = optimizer.param_groups[0]["lr"]
            logging.info(
                f"Epoca [{epoch:02d}/{num_epochs:02d}] | LR: {current_lr:.2e} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} - "
                f"Acc: {val_metrics['acc']:.3f} - "
                f"BalAcc: {val_metrics['bal_acc']:.3f} - "
                f"F1: {val_metrics['f1']:.3f}"
            )

        if scheduler is not None:
            scheduler.step(val_metrics["loss"])

        # Controllo miglioramento sulla Validation Loss (Fused) per checkpoint ed Early Stopping
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            logging.info(f"  --> Checkpoint salvato con Val Loss: {best_val_loss:.4f}")
        else:
            epochs_no_improve += 1
            logging.info(
                f"  --> Nessun miglioramento sulla Val Loss per {epochs_no_improve}/{patience} epoche."
            )
            if epochs_no_improve >= patience:
                logging.info(
                    f"[Early Stopping] L'addestramento si interrompe all'epoca {epoch} per mancato miglioramento sulla Val Loss."
                )
                break

    # Salva il grafico delle loss
    actual_epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(9, 5.5))
    plt.plot(
        actual_epochs, history["train_loss"], label="Train Loss (Fused)", linewidth=2
    )
    plt.plot(
        actual_epochs,
        history["val_loss"],
        label="Val Loss (Fused)",
        linestyle="--",
        linewidth=2,
    )
    if history["val_loss_rgb"]:
        plt.plot(
            actual_epochs,
            history["val_loss_rgb"],
            label="Val Loss (Solo RGB)",
            linestyle=":",
            linewidth=1.5,
            alpha=0.85,
        )
        plt.plot(
            actual_epochs,
            history["val_loss_th"],
            label="Val Loss (Solo Termico)",
            linestyle="-.",
            linewidth=1.5,
            alpha=0.85,
        )
    plt.xlabel("Epoca", fontsize=12)
    plt.ylabel("Loss (BCE)", fontsize=12)
    plt.title("Andamento della Loss", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plot_path = os.path.join(save_dir, "loss_plot.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    logging.info(f"Grafico delle loss salvato in: {plot_path}")

    return model, history


def _masked_bce_loss(loss_fn, logits, targets, mask):
    if mask.all():
        return loss_fn(logits, targets)
    if mask.any():
        return loss_fn(logits[mask], targets[mask])
    return logits.sum() * 0.0


def _det_loss_weights():
    return (
        getattr(cfg, "LOSS_WEIGHT_DET", 1.0),
        getattr(cfg, "DET_W_OBJ", 1.0),
        getattr(cfg, "DET_W_CIOU", 5.0),
        getattr(cfg, "DET_W_L1", 1.0),
        getattr(cfg, "DET_FOCAL_ALPHA", 0.25),
        getattr(cfg, "DET_FOCAL_GAMMA", 2.0),
        getattr(cfg, "DET_FOCAL_BETA", 4.0),
    )


def _det_branch_weights():
    return (
        getattr(cfg, "DET_BRANCH_W_FUSED", 1.0),
        getattr(cfg, "DET_BRANCH_W_RGB", 0.5),
        getattr(cfg, "DET_BRANCH_W_TH", 0.5),
    )


def _linear_warmup_weight(epoch, max_w, start, end):
    """Restituisce il peso scalato linearmente tra le epoche `start` ed `end`."""
    if max_w <= 0.0:
        return 0.0
    if epoch <= start:
        return 0.0
    if end <= start or epoch >= end:
        return max_w
    return max_w * float(epoch - start) / float(end - start)


def _det_kd_weight(epoch):
    """Peso corrente della feature self-distillation con warmup lineare."""
    return _linear_warmup_weight(
        epoch,
        float(getattr(cfg, "DET_KD_WEIGHT", 0.0)),
        int(getattr(cfg, "DET_KD_WARMUP_START", 5)),
        int(getattr(cfg, "DET_KD_WARMUP_END", 15)),
    )


def _det_obj_kd_weight(epoch):
    """Peso corrente della output self-distillation sul solo canale objectness."""
    return _linear_warmup_weight(
        epoch,
        float(getattr(cfg, "DET_OBJ_KD_WEIGHT", 0.0)),
        int(getattr(cfg, "DET_OBJ_KD_WARMUP_START", 10)),
        int(getattr(cfg, "DET_OBJ_KD_WARMUP_END", 20)),
    )


def _obj_kd_bce_loss(student_logits, teacher_probs, active_mask):
    """BCE soft-target sui soli pixel attivi dell'objectness."""
    if not active_mask.any():
        return student_logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(
        student_logits[active_mask], teacher_probs[active_mask], reduction="mean"
    )


def train_multitask_epoch(
    model, train_loader, cls_loss_fn, optimizer, scaler, device, epoch=1
):
    model.train()
    w_fused = getattr(cfg, "LOSS_WEIGHT_FUSED", 1.0)
    w_rgb = getattr(cfg, "LOSS_WEIGHT_RGB", 1.0)
    w_th = getattr(cfg, "LOSS_WEIGHT_TH", 1.0)
    w_det, w_obj, w_ciou, w_l1, f_alpha, f_gamma, f_beta = _det_loss_weights()
    w_det_fus, w_det_rgb, w_det_th = _det_branch_weights()
    kd_w = _det_kd_weight(epoch)
    kd_enabled = float(getattr(cfg, "DET_KD_WEIGHT", 0.0)) > 0.0
    okd_w = _det_obj_kd_weight(epoch)
    okd_enabled = float(getattr(cfg, "DET_OBJ_KD_WEIGHT", 0.0)) > 0.0
    okd_thresh = float(getattr(cfg, "DET_OBJ_KD_THRESH", 0.05))
    smoothing = getattr(cfg, "LABEL_SMOOTHING", 0.0)
    grad_clip = getattr(cfg, "GRAD_CLIP_NORM", 10.0)

    sum_tot = 0.0
    sum_cls_fus = 0.0
    sum_cls_rgb = 0.0
    sum_cls_th = 0.0
    sum_det = 0.0
    sum_obj = 0.0
    sum_ciou = 0.0
    sum_l1 = 0.0
    sum_kd_rgb = 0.0
    sum_kd_th = 0.0
    sum_okd_rgb = 0.0
    sum_okd_th = 0.0
    n_cls_batches = 0
    n_cls_th_batches = 0
    n_det_batches = 0
    n_kd_batches = 0
    n_okd_batches = 0

    device_type = "cuda" if "cuda" in str(device) else "cpu"
    pbar = tqdm(train_loader, desc=f"Epoca {epoch:02d} [Train MT]", leave=False)

    for x, y, has_th, has_cls, has_bbox, boxes_list, ignore_boxes_list in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        has_th = has_th.to(device, non_blocking=True)
        has_cls = has_cls.to(device, non_blocking=True)
        has_bbox = has_bbox.to(device, non_blocking=True)

        y_float = y.float() * (1.0 - smoothing) + 0.5 * smoothing
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device_type, dtype=torch.float16):
            output = model(x, has_th=has_th)
            cls_rgb_mask = has_cls
            cls_th_mask = has_cls & has_th

            l_rgb = _masked_bce_loss(cls_loss_fn, output["rgb"], y_float, cls_rgb_mask)
            l_fus = _masked_bce_loss(cls_loss_fn, output["fused"], y_float, cls_th_mask)
            l_th = _masked_bce_loss(
                cls_loss_fn, output["thermal"], y_float, cls_th_mask
            )
            l_cls_tot = w_fused * l_fus + w_rgb * l_rgb + w_th * l_th

        # Detection loss in float32 fuori da autocast per stabilita' numerica su micro-box
        mask_det_fused = has_bbox & has_th
        mask_det_rgb = has_bbox
        mask_det_th = has_bbox & has_th

        l_det_fus, det_parts_fus = compute_detection_loss(
            output["det"],
            boxes_list,
            mask_det_fused,
            w_obj=w_obj,
            w_ciou=w_ciou,
            w_l1=w_l1,
            focal_alpha=f_alpha,
            focal_gamma=f_gamma,
            focal_beta=f_beta,
            ignore_boxes_list=ignore_boxes_list,
            return_obj_target=(kd_enabled or okd_enabled),
        )
        l_det_rgb, det_parts_rgb = compute_detection_loss(
            output["det_rgb"],
            boxes_list,
            mask_det_rgb,
            w_obj=w_obj,
            w_ciou=w_ciou,
            w_l1=w_l1,
            focal_alpha=f_alpha,
            focal_gamma=f_gamma,
            focal_beta=f_beta,
            ignore_boxes_list=None,
        )
        l_det_th, _ = compute_detection_loss(
            output["det_thermal"],
            boxes_list,
            mask_det_th,
            w_obj=w_obj,
            w_ciou=w_ciou,
            w_l1=w_l1,
            focal_alpha=f_alpha,
            focal_gamma=f_gamma,
            focal_beta=f_beta,
            ignore_boxes_list=ignore_boxes_list,
        )

        fg_w = det_parts_fus.pop("obj_target", None)
        ign_mask = det_parts_fus.pop("ignore_mask", None)

        l_kd_rgb = None
        l_kd_th = None
        if kd_enabled and mask_det_fused.any():
            feat_rgb = output.get("feat_det_rgb")
            feat_th = output.get("feat_det_th")
            feat_fus = output.get("feat_det_fused")
            feat_idx = output.get("feat_kd_idx")
            if feat_fus is not None and fg_w is not None:
                sub_mask = mask_det_fused if feat_idx is None else has_bbox[feat_idx]
                w_sum = fg_w.sum()
                if sub_mask.any() and w_sum.item() > 1e-6:
                    f_fus_t = feat_fus[sub_mask].float().detach()
                    f_rgb_s = feat_rgb[sub_mask].float()
                    f_th_s = feat_th[sub_mask].float()
                    with torch.set_grad_enabled(kd_w > 0.0):
                        l_kd_rgb = (
                            (f_rgb_s - f_fus_t).pow(2).mean(dim=1) * fg_w
                        ).sum() / w_sum
                        l_kd_th = (
                            (f_th_s - f_fus_t).pow(2).mean(dim=1) * fg_w
                        ).sum() / w_sum
                    sum_kd_rgb += l_kd_rgb.item()
                    sum_kd_th += l_kd_th.item()
                    n_kd_batches += 1

        l_okd_rgb = None
        l_okd_th = None
        if okd_enabled and mask_det_fused.any() and fg_w is not None:
            z_fus = output["det"][mask_det_fused, 0].float().detach()
            p_fus = torch.sigmoid(z_fus)
            z_rgb = output["det_rgb"][mask_det_fused, 0].float()
            z_th = output["det_thermal"][mask_det_fused, 0].float()
            valid = (
                (~ign_mask)
                if ign_mask is not None
                else torch.ones_like(fg_w, dtype=torch.bool)
            )
            base_act = (fg_w > 0.0) | (p_fus > okd_thresh)
            act_rgb = valid & (base_act | (torch.sigmoid(z_rgb.detach()) > okd_thresh))
            act_th = valid & (base_act | (torch.sigmoid(z_th.detach()) > okd_thresh))
            if act_rgb.any() or act_th.any():
                with torch.set_grad_enabled(okd_w > 0.0):
                    l_okd_rgb = _obj_kd_bce_loss(z_rgb, p_fus, act_rgb)
                    l_okd_th = _obj_kd_bce_loss(z_th, p_fus, act_th)
                sum_okd_rgb += l_okd_rgb.item()
                sum_okd_th += l_okd_th.item()
                n_okd_batches += 1

        kd_rgb_term = (
            (kd_w * l_kd_rgb) if (kd_w > 0.0 and l_kd_rgb is not None) else 0.0
        )
        kd_th_term = (
            (kd_w * l_kd_th) if (kd_w > 0.0 and l_kd_th is not None) else 0.0
        )
        okd_rgb_term = (
            (okd_w * l_okd_rgb) if (okd_w > 0.0 and l_okd_rgb is not None) else 0.0
        )
        okd_th_term = (
            (okd_w * l_okd_th) if (okd_w > 0.0 and l_okd_th is not None) else 0.0
        )
        l_det = (
            w_det_fus * l_det_fus
            + w_det_rgb * (l_det_rgb + kd_rgb_term + okd_rgb_term)
            + w_det_th * (l_det_th + kd_th_term + okd_th_term)
        )
        if mask_det_fused.any():
            det_log_loss = l_det_fus.item()
            det_parts = det_parts_fus
        else:
            det_log_loss = l_det_rgb.item()
            det_parts = det_parts_rgb

        loss = l_cls_tot + w_det * l_det
        scaler.scale(loss).backward()
        if grad_clip is not None and grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()

        sum_tot += loss.item()
        if cls_rgb_mask.any():
            sum_cls_rgb += l_rgb.item()
            n_cls_batches += 1
        if cls_th_mask.any():
            sum_cls_fus += l_fus.item()
            sum_cls_th += l_th.item()
            n_cls_th_batches += 1
        if has_bbox.any():
            sum_det += det_log_loss
            sum_obj += det_parts["obj"]
            sum_ciou += det_parts["ciou"]
            sum_l1 += det_parts["l1"]
            n_det_batches += 1

        pbar.set_postfix(
            tot=f"{loss.item():.3f}",
            cls=f"{l_fus.item():.3f}",
            det=f"{det_log_loss:.3f}",
        )

    n_all = max(len(train_loader), 1)
    return {
        "loss_tot": sum_tot / n_all,
        "loss_cls_fused": sum_cls_fus / max(n_cls_th_batches, 1),
        "loss_cls_rgb": sum_cls_rgb / max(n_cls_batches, 1),
        "loss_cls_th": sum_cls_th / max(n_cls_th_batches, 1),
        "loss_det": sum_det / max(n_det_batches, 1),
        "loss_det_obj": sum_obj / max(n_det_batches, 1),
        "loss_det_ciou": sum_ciou / max(n_det_batches, 1),
        "loss_det_l1": sum_l1 / max(n_det_batches, 1),
        "loss_kd_rgb": sum_kd_rgb / max(n_kd_batches, 1),
        "loss_kd_th": sum_kd_th / max(n_kd_batches, 1),
        "kd_weight": kd_w,
        "loss_okd_rgb": sum_okd_rgb / max(n_okd_batches, 1),
        "loss_okd_th": sum_okd_th / max(n_okd_batches, 1),
        "okd_weight": okd_w,
    }


def eval_multitask(model, loader, cls_loss_fn, device, desc="[Eval MT]", det_key="det"):
    model.eval()
    w_det, w_obj, w_ciou, w_l1, f_alpha, f_gamma, f_beta = _det_loss_weights()

    m_fused = _create_branch_metrics(device)
    m_rgb = _create_branch_metrics(device)
    m_th = _create_branch_metrics(device)
    det_eval = DetectionEvaluator(score_thresh=0.01, nms_iou=0.50)

    sum_cls_fus = 0.0
    sum_cls_rgb = 0.0
    sum_cls_th = 0.0
    n_cls_rgb = 0
    n_cls_th = 0

    sum_det = 0.0
    sum_obj = 0.0
    sum_ciou = 0.0
    sum_l1 = 0.0
    n_det = 0

    device_type = "cuda" if "cuda" in str(device) else "cpu"
    pbar = tqdm(loader, desc=desc, leave=False)

    with torch.no_grad():
        for x, y, has_th, has_cls, has_bbox, boxes_list, ignore_boxes_list in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            has_th = has_th.to(device, non_blocking=True)
            has_cls = has_cls.to(device, non_blocking=True)
            has_bbox = has_bbox.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device_type, dtype=torch.float16):
                output = model(x, has_th=has_th)

            y_float = y.float()
            y_int = y.long()

            if has_cls.any():
                l_rgb = cls_loss_fn(output["rgb"][has_cls], y_float[has_cls])
                sum_cls_rgb += l_rgb.item()
                n_cls_rgb += 1
                _update_branch_metrics(m_rgb, output["rgb"][has_cls], y_int[has_cls])

                th_mask = has_cls & has_th
                if th_mask.any():
                    l_fus = cls_loss_fn(output["fused"][th_mask], y_float[th_mask])
                    l_th = cls_loss_fn(output["thermal"][th_mask], y_float[th_mask])
                    sum_cls_fus += l_fus.item()
                    sum_cls_th += l_th.item()
                    n_cls_th += 1
                    _update_branch_metrics(
                        m_fused, output["fused"][th_mask], y_int[th_mask]
                    )
                    _update_branch_metrics(
                        m_th, output["thermal"][th_mask], y_int[th_mask]
                    )

            det_mask = has_bbox if det_key == "det_rgb" else (has_bbox & has_th)
            if det_mask.any():
                ign_eval = None if det_key == "det_rgb" else ignore_boxes_list
                l_det, det_parts = compute_detection_loss(
                    output[det_key],
                    boxes_list,
                    det_mask,
                    w_obj=w_obj,
                    w_ciou=w_ciou,
                    w_l1=w_l1,
                    focal_alpha=f_alpha,
                    focal_gamma=f_gamma,
                    focal_beta=f_beta,
                    ignore_boxes_list=ign_eval,
                )
                sum_det += l_det.item()
                sum_obj += det_parts["obj"]
                sum_ciou += det_parts["ciou"]
                sum_l1 += det_parts["l1"]
                n_det += 1
                det_eval.update(output[det_key], boxes_list, det_mask)

    cls_res = None
    if n_cls_rgb > 0:
        cls_res = {
            "rgb": _compute_branch_metrics(m_rgb, sum_cls_rgb / n_cls_rgb),
        }
        if n_cls_th > 0:
            cls_res["fused"] = _compute_branch_metrics(m_fused, sum_cls_fus / n_cls_th)
            cls_res["thermal"] = _compute_branch_metrics(m_th, sum_cls_th / n_cls_th)

    det_res = None
    if n_det > 0:
        det_res = det_eval.compute()
        det_res.update(
            {
                "loss": sum_det / n_det,
                "loss_obj": sum_obj / n_det,
                "loss_ciou": sum_ciou / n_det,
                "loss_l1": sum_l1 / n_det,
            }
        )

    cls_loss_val = cls_res["fused"]["loss"] if (cls_res and "fused" in cls_res) else 0.0
    det_loss_val = det_res["loss"] if det_res else 0.0

    return {
        "cls": cls_res,
        "det": det_res,
        "total_loss": cls_loss_val + w_det * det_loss_val,
    }


def _save_multitask_plots(history, save_dir):
    epochs = range(1, len(history["train_cls"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(epochs, history["train_cls"], label="Train Cls (Fused)", linewidth=2)
    axes[0].plot(
        epochs, history["val_cls"], label="Val Cls (Fused)", linestyle="--", linewidth=2
    )
    axes[0].set_title("Classification Loss", fontweight="bold")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].plot(epochs, history["train_det"], label="Train Det Loss", linewidth=2)
    axes[1].plot(
        epochs, history["val_det"], label="Val Det Loss", linestyle="--", linewidth=2
    )
    axes[1].set_title("Detection Loss", fontweight="bold")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("Obj + CIoU + L1")
    axes[1].legend()
    axes[1].grid(True, linestyle=":", alpha=0.6)

    axes[2].plot(epochs, history["val_ap50"], label="Val AP@0.50", linewidth=2)
    axes[2].plot(
        epochs, history["val_ap25"], label="Val AP@0.25", linestyle="--", linewidth=2
    )
    axes[2].set_title("Validation Detection AP", fontweight="bold")
    axes[2].set_xlabel("Epoca")
    axes[2].set_ylabel("AP")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].legend()
    axes[2].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "loss_plot.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    logging.info(f"Grafico training multi-task salvato in: {plot_path}")


def _format_duration(seconds):
    total_s = int(round(seconds))
    mins, secs = divmod(total_s, 60)
    if mins >= 60:
        hours, mins = divmod(mins, 60)
        return f"{hours}h{mins:02d}m{secs:02d}s"
    if mins > 0:
        return f"{mins}m{secs:02d}s"
    return f"{secs}s"


def train_multitask(
    model,
    train_loader,
    val_loader,
    cls_loss_fn,
    val_cls_loss_fn,
    optimizer,
    num_epochs,
    device,
    scheduler=None,
    patience=5,
    save_dir="checkpoints_multitask",
):
    os.makedirs(save_dir, exist_ok=True)
    device_type = "cuda" if "cuda" in str(device) else "cpu"
    scaler = torch.amp.GradScaler(device_type)

    history = {
        "train_cls": [],
        "val_cls": [],
        "train_det": [],
        "val_det": [],
        "val_ap50": [],
        "val_ap25": [],
        "best_epoch": None,
        "best_det_epoch": None,
    }
    best_val_cls_loss = float("inf")
    best_val_det_loss = float("inf")
    best_val_ap50 = -1.0
    epochs_no_improve = 0
    best_model_path = os.path.join(save_dir, "best_model.pth")
    best_det_path = os.path.join(save_dir, "best_det_model.pth")

    logging.info(
        f"Avvio training MULTI-TASK su {device} | Epochs: {num_epochs} | Patience: {patience}"
    )
    logging.info("-" * 86)

    for epoch in range(1, num_epochs + 1):
        t0 = time.monotonic()
        tr = train_multitask_epoch(
            model, train_loader, cls_loss_fn, optimizer, scaler, device, epoch=epoch
        )
        if device_type == "cuda":
            torch.cuda.empty_cache()
        val = eval_multitask(
            model, val_loader, val_cls_loss_fn, device, desc="[Validation MT]"
        )
        if device_type == "cuda":
            torch.cuda.empty_cache()

        val_cls = val["cls"]["fused"]
        val_det = val["det"]
        val_tot_loss = val["total_loss"]

        history["train_cls"].append(tr["loss_cls_fused"])
        history["val_cls"].append(val_cls["loss"])
        history["train_det"].append(tr["loss_det"])
        history["val_det"].append(val_det["loss"])
        history["val_ap50"].append(val_det["ap50"])
        history["val_ap25"].append(val_det["ap25"])

        lr_str = " / ".join(f"{pg['lr']:.2e}" for pg in optimizer.param_groups)

        if scheduler is not None:
            scheduler.step(val_det["loss"])

        badges = []
        improved = False

        if val_cls["loss"] < best_val_cls_loss:
            best_val_cls_loss = val_cls["loss"]
            history["best_epoch"] = epoch
            torch.save(model.state_dict(), best_model_path)
            badges.append("[*BEST CLS]")
            improved = True

        if val_det["ap50"] > best_val_ap50:
            best_val_ap50 = val_det["ap50"]
            history["best_det_epoch"] = epoch
            torch.save(model.state_dict(), best_det_path)
            badges.append("[*BEST DET]")
            improved = True

        if val_det["loss"] < best_val_det_loss - 1e-4:
            best_val_det_loss = val_det["loss"]
            improved = True

        if improved:
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            badges.append(f"no improv {epochs_no_improve}/{patience}")

        dur_str = _format_duration(time.monotonic() - t0)
        bf1 = val_det["best_f1"]
        status_str = " ".join(badges) if badges else "det loss improved"

        logging.info(
            f"Ep [{epoch:02d}/{num_epochs:02d}] ({dur_str}) | LR: {lr_str} | "
            f"Val Tot: {val_tot_loss:.4f} | {status_str}"
        )
        logging.info(
            f"  CLS | Train: {tr['loss_cls_fused']:.4f} | Val: {val_cls['loss']:.4f} | "
            f"BalAcc: {val_cls['bal_acc'] * 100:5.1f}% | FN: {val_cls['fn']:3d} | FP: {val_cls['fp']:3d}"
        )
        kd_log_str = (
            f" | kd_r {tr['loss_kd_rgb']:.3f}, kd_t {tr['loss_kd_th']:.3f} @w={tr['kd_weight']:.2f}"
            if float(getattr(cfg, "DET_KD_WEIGHT", 0.0)) > 0.0
            else ""
        )
        okd_log_str = (
            f" | okd_r {tr['loss_okd_rgb']:.3f}, okd_t {tr['loss_okd_th']:.3f} @ow={tr['okd_weight']:.2f}"
            if float(getattr(cfg, "DET_OBJ_KD_WEIGHT", 0.0)) > 0.0
            else ""
        )
        logging.info(
            f"  DET | Train: {tr['loss_det']:.4f} "
            f"(obj {tr['loss_det_obj']:.3f}, ciou {tr['loss_det_ciou']:.3f}, l1 {tr['loss_det_l1']:.3f}){kd_log_str}{okd_log_str}"
        )
        logging.info(
            f"      | Val:   {val_det['loss']:.4f} | AP50: {val_det['ap50']:.3f} | "
            f"AP25: {val_det['ap25']:.3f} | F1: {bf1['f1']:.3f}@{bf1['conf']:.2f} | "
            f"mIoU: {val_det['mean_iou']:.3f}"
        )

        if epochs_no_improve >= patience:
            logging.info(
                f"[Early Stopping] Stop all'epoca {epoch} "
                f"(best_cls=Ep {history['best_epoch']}, best_det=Ep {history['best_det_epoch']})."
            )
            break

    _save_multitask_plots(history, save_dir)
    return model, history


def _draw_detection_panel(
    ax, img_arr, cmap, gt_boxes_np, pred_boxes_np, pred_scores_np, title
):
    ax.imshow(img_arr, cmap=cmap)
    for x1, y1, x2, y2 in gt_boxes_np:
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor="lime", facecolor="none"
        )
        ax.add_patch(rect)
    for (x1, y1, x2, y2), sc in zip(pred_boxes_np, pred_scores_np):
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=1.4,
            edgecolor="red",
            linestyle="--",
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x1,
            max(2, y1 - 3),
            f"{sc:.2f}",
            color="red",
            fontsize=7,
            bbox=dict(facecolor="black", alpha=0.5, pad=0.5, edgecolor="none"),
        )
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def save_detection_samples(
    model, dataset, save_path, device, num_samples=8, score_thresh=0.30, det_key="det"
):
    """Salva una griglia di esempi test (RGB | Termico o RGB-only) con bbox GT e predette."""
    model.eval()
    n_tot = len(dataset)
    if n_tot == 0:
        return

    # Sceglie indici uniformemente distribuiti tra i frame con almeno 1 GT + qualche smoke-only
    pos_idxs = [i for i in range(n_tot) if dataset.data.iloc[i]["label"] == 1.0]
    neg_idxs = [i for i in range(n_tot) if dataset.data.iloc[i]["label"] == 0.0]

    chosen = []
    if pos_idxs:
        n_pos = min(max(1, num_samples - 2), len(pos_idxs))
        step = max(1, len(pos_idxs) // n_pos)
        chosen.extend(pos_idxs[::step][:n_pos])
    if neg_idxs and len(chosen) < num_samples:
        n_neg = min(num_samples - len(chosen), len(neg_idxs))
        step = max(1, len(neg_idxs) // n_neg)
        chosen.extend(neg_idxs[::step][:n_neg])

    mean_rgb = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std_rgb = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    res = dataset.resolution
    cls_key = "rgb" if det_key == "det_rgb" else "fused"

    items = []
    with torch.no_grad():
        for ds_idx in chosen:
            rgbt, _, has_th_t, _, _, gt_boxes, _ = dataset[ds_idx]
            has_th_flag = bool(has_th_t.item())
            out = model(
                rgbt.unsqueeze(0).to(device), has_th=has_th_t.unsqueeze(0).to(device)
            )
            pred_boxes, pred_scores = decode_predictions(
                out[det_key], score_thresh=score_thresh, nms_iou=0.50
            )[0]
            clf_prob = torch.sigmoid(out[cls_key]).item()
            fname = os.path.basename(dataset.data.iloc[ds_idx]["rgb_path"])
            items.append(
                {
                    "rgb": (rgbt[:3] * std_rgb + mean_rgb).clamp(0.0, 1.0).permute(1, 2, 0).numpy(),
                    "th": (rgbt[3] * 0.5 + 0.5).clamp(0.0, 1.0).numpy(),
                    "has_th": has_th_flag,
                    "gt": (gt_boxes * res).numpy(),
                    "pred": (pred_boxes.cpu() * res).numpy(),
                    "scores": pred_scores.cpu().numpy(),
                    "fname": fname,
                    "p_cls": clf_prob,
                }
            )

    show_thermal = any(it["has_th"] for it in items)
    if show_thermal:
        n_rows = len(items)
        fig, axes = plt.subplots(n_rows, 2, figsize=(8, 3.2 * n_rows), squeeze=False)
        for r_idx, it in enumerate(items):
            for c_idx, (img_arr, cmap, title_prefix) in enumerate(
                [(it["rgb"], None, "RGB"), (it["th"], "inferno", "Thermal")]
            ):
                _draw_detection_panel(
                    axes[r_idx, c_idx],
                    img_arr,
                    cmap,
                    it["gt"],
                    it["pred"],
                    it["scores"],
                    f"{title_prefix} | {it['fname']} | p_cls={it['p_cls']:.2f} | GT={len(it['gt'])} Pred={len(it['pred'])}",
                )
    else:
        n_rows = (len(items) + 1) // 2
        fig, axes = plt.subplots(n_rows, 2, figsize=(8, 3.2 * n_rows), squeeze=False)
        for idx in range(n_rows * 2):
            ax = axes[idx // 2, idx % 2]
            if idx >= len(items):
                ax.axis("off")
                continue
            it = items[idx]
            _draw_detection_panel(
                ax,
                it["rgb"],
                None,
                it["gt"],
                it["pred"],
                it["scores"],
                f"RGB | {it['fname']} | p_cls={it['p_cls']:.2f} | GT={len(it['gt'])} Pred={len(it['pred'])}",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()
    logging.info(f"Esempi visuali detection salvati in: {save_path}")
