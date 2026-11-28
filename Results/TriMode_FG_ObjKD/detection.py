import math
import torch
import torch.nn.functional as F
from torchvision.ops import box_iou, complete_box_iou_loss, nms


def cxcywh_to_xyxy(boxes):
    """Converte box [..., 4] da (cx, cy, w, h) a (x1, y1, x2, y2)."""
    cx, cy, w, h = boxes.unbind(dim=-1)
    hw, hh = 0.5 * w, 0.5 * h
    return torch.stack([cx - hw, cy - hh, cx + hw, cy + hh], dim=-1)


def xyxy_to_cxcywh(boxes):
    """Converte box [..., 4] da (x1, y1, x2, y2) a (cx, cy, w, h)."""
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    return torch.stack(
        [0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1], dim=-1
    )


def _grid_coords(grid_h, grid_w, device, dtype):
    ys = torch.arange(grid_h, device=device, dtype=dtype)
    xs = torch.arange(grid_w, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return grid_x.unsqueeze(0), grid_y.unsqueeze(0)


def _splat_gaussian_2d(heatmap, cy, cx, sigma_y, sigma_x):
    """Disegna una Gaussiana 2D ellittica con picco 1.0 in (cy, cx) sulla heatmap."""
    grid_h, grid_w = heatmap.shape
    rx = max(1, int(math.ceil(3.0 * sigma_x)))
    ry = max(1, int(math.ceil(3.0 * sigma_y)))
    x0, x1 = max(0, cx - rx), min(grid_w, cx + rx + 1)
    y0, y1 = max(0, cy - ry), min(grid_h, cy + ry + 1)
    if x1 <= x0 or y1 <= y0:
        return

    ys = torch.arange(y0, y1, device=heatmap.device, dtype=torch.float32) - cy
    xs = torch.arange(x0, x1, device=heatmap.device, dtype=torch.float32) - cx
    dy2 = (ys[:, None] ** 2) / (2.0 * sigma_y * sigma_y)
    dx2 = (xs[None, :] ** 2) / (2.0 * sigma_x * sigma_x)
    patch = torch.exp(-(dy2 + dx2))
    heatmap[y0:y1, x0:x1] = torch.maximum(heatmap[y0:y1, x0:x1], patch)
    heatmap[cy, cx] = 1.0


def compute_detection_loss(
    det_pred,
    boxes_list,
    has_bbox,
    w_obj=1.0,
    w_ciou=5.0,
    w_l1=1.0,
    focal_alpha=0.25,
    focal_gamma=2.0,
    focal_beta=4.0,
    ignore_boxes_list=None,
    return_obj_target=False,
):
    """Loss CenterNet-style (Gaussian focal objectness + multi-cell (l,t,r,b) CIoU + log-L1)."""
    del focal_alpha  # Non usato nella CenterNet modified focal loss (tenuto per compatibilita').
    det_indices = has_bbox.nonzero(as_tuple=True)[0]
    if len(det_indices) == 0:
        zero = det_pred.sum() * 0.0
        parts = {"obj": 0.0, "ciou": 0.0, "l1": 0.0, "n_pos": 0}
        if return_obj_target:
            parts["obj_target"] = None
            parts["ignore_mask"] = None
        return zero, parts

    pred = det_pred[det_indices].float()
    b_det, _, grid_h, grid_w = pred.shape
    device = pred.device

    obj_target = torch.zeros((b_det, grid_h, grid_w), device=device, dtype=torch.float32)
    ignore_mask = torch.zeros((b_det, grid_h, grid_w), device=device, dtype=torch.bool)
    pos_b, pos_r, pos_c, pos_w = [], [], [], []
    target_ltrb_list, target_xyxy_list = [], []

    for b_local, orig_idx in enumerate(det_indices.tolist()):
        gt_xyxy = boxes_list[orig_idx]
        if gt_xyxy.numel() == 0:
            continue

        widths = gt_xyxy[:, 2] - gt_xyxy[:, 0]
        heights = gt_xyxy[:, 3] - gt_xyxy[:, 1]
        valid = (widths > 1e-4) & (heights > 1e-4)
        if not valid.any():
            continue

        gt_xyxy = gt_xyxy[valid]
        areas = widths[valid] * heights[valid]
        # Ordine crescente d'area: le micro-box hanno precedenza nelle celle sovrapposte.
        order = torch.argsort(areas, descending=False)
        assigned = {}

        for idx in order.tolist():
            x1, y1, x2, y2 = gt_xyxy[idx].tolist()
            gx1, gy1, gx2, gy2 = x1 * grid_w, y1 * grid_h, x2 * grid_w, y2 * grid_h
            gcx = 0.5 * (gx1 + gx2)
            gcy = 0.5 * (gy1 + gy2)
            gw = gx2 - gx1
            gh = gy2 - gy1

            c = min(grid_w - 1, max(0, int(gcx)))
            r = min(grid_h - 1, max(0, int(gcy)))
            sigma_x = max(0.55, gw / 4.0)
            sigma_y = max(0.55, gh / 4.0)
            _splat_gaussian_2d(obj_target[b_local], r, c, sigma_y, sigma_x)

            # Assegna regressione alle celle interne al nucleo 5x5 con peso Gaussiano >= 0.5
            r_min, r_max = max(0, r - 2), min(grid_h - 1, r + 2)
            c_min, c_max = max(0, c - 2), min(grid_w - 1, c + 2)
            for rr in range(r_min, r_max + 1):
                for cc in range(c_min, c_max + 1):
                    if (rr, cc) in assigned:
                        continue
                    tl = (cc + 0.5) - gx1
                    tt = (rr + 0.5) - gy1
                    tr = gx2 - (cc + 0.5)
                    tb = gy2 - (rr + 0.5)
                    gw_val = math.exp(
                        -((cc - c) ** 2) / (2.0 * sigma_x * sigma_x)
                        - ((rr - r) ** 2) / (2.0 * sigma_y * sigma_y)
                    )
                    is_center = rr == r and cc == c
                    inside_box = tl > 0.0 and tt > 0.0 and tr > 0.0 and tb > 0.0
                    if is_center or (inside_box and gw_val >= 0.5):
                        assigned[(rr, cc)] = (
                            gw_val,
                            [max(tl, 0.05), max(tt, 0.05), max(tr, 0.05), max(tb, 0.05)],
                            [x1, y1, x2, y2],
                        )

        for (rr, cc), (w_val, ltrb, xyxy) in assigned.items():
            pos_b.append(b_local)
            pos_r.append(rr)
            pos_c.append(cc)
            pos_w.append(w_val)
            target_ltrb_list.append(ltrb)
            target_xyxy_list.append(xyxy)

    if ignore_boxes_list is not None:
        for b_local, orig_idx in enumerate(det_indices.tolist()):
            ign_xyxy = ignore_boxes_list[orig_idx]
            if ign_xyxy.numel() == 0:
                continue
            widths = ign_xyxy[:, 2] - ign_xyxy[:, 0]
            heights = ign_xyxy[:, 3] - ign_xyxy[:, 1]
            valid = (widths > 1e-4) & (heights > 1e-4)
            if not valid.any():
                continue
            for ix1, iy1, ix2, iy2 in ign_xyxy[valid].tolist():
                gx0 = max(0, min(grid_w - 1, int(math.floor(ix1 * grid_w))))
                gy0 = max(0, min(grid_h - 1, int(math.floor(iy1 * grid_h))))
                gx1 = max(gx0 + 1, min(grid_w, int(math.ceil(ix2 * grid_w))))
                gy1 = max(gy0 + 1, min(grid_h, int(math.ceil(iy2 * grid_h))))
                ignore_mask[b_local, gy0:gy1, gx0:gx1] = True

    # CenterNet Modified Focal Loss su heatmap Gaussiana (i positivi vincono su eventuali zone ignore)
    ignore_mask = ignore_mask & obj_target.eq(0.0)
    logits = pred[:, 0]
    probs = torch.sigmoid(logits)
    log_p = F.logsigmoid(logits)
    log_1mp = F.logsigmoid(-logits)

    pos_mask = obj_target.eq(1.0)
    neg_mask = (~pos_mask) & (~ignore_mask)
    pos_loss = -((1.0 - probs).pow(focal_gamma) * log_p * pos_mask).sum()
    neg_weights = (1.0 - obj_target).pow(focal_beta)
    neg_loss = -(neg_weights * probs.pow(focal_gamma) * log_1mp * neg_mask).sum()

    n_objs = int(pos_mask.sum().item())
    denom = float(n_objs) if n_objs > 0 else float(b_det)
    loss_obj = (pos_loss + neg_loss) / denom

    if pos_b:
        pos_b_t = torch.tensor(pos_b, device=device, dtype=torch.long)
        pos_r_t = torch.tensor(pos_r, device=device, dtype=torch.long)
        pos_c_t = torch.tensor(pos_c, device=device, dtype=torch.long)
        pos_w_t = torch.tensor(pos_w, device=device, dtype=torch.float32)
        target_ltrb_t = torch.tensor(
            target_ltrb_list, device=device, dtype=torch.float32
        )
        target_xyxy_t = torch.tensor(
            target_xyxy_list, device=device, dtype=torch.float32
        )

        raw_reg = pred[pos_b_t, :, pos_r_t, pos_c_t][:, 1:5]
        pred_ltrb = torch.exp(raw_reg.clamp(-4.0, 5.0))

        cx_grid = pos_c_t.float() + 0.5
        cy_grid = pos_r_t.float() + 0.5
        pred_xyxy = torch.stack(
            [
                (cx_grid - pred_ltrb[:, 0]) / grid_w,
                (cy_grid - pred_ltrb[:, 1]) / grid_h,
                (cx_grid + pred_ltrb[:, 2]) / grid_w,
                (cy_grid + pred_ltrb[:, 3]) / grid_h,
            ],
            dim=1,
        )

        w_sum = pos_w_t.sum().clamp(min=1e-6)
        ciou_vals = complete_box_iou_loss(
            pred_xyxy, target_xyxy_t, reduction="none", eps=1e-7
        )
        loss_ciou = (ciou_vals * pos_w_t).sum() / w_sum

        l1_vals = F.l1_loss(
            torch.log1p(pred_ltrb), torch.log1p(target_ltrb_t), reduction="none"
        ).mean(dim=1)
        loss_l1 = (l1_vals * pos_w_t).sum() / w_sum
    else:
        loss_ciou = pred.sum() * 0.0
        loss_l1 = pred.sum() * 0.0

    total_loss = w_obj * loss_obj + w_ciou * loss_ciou + w_l1 * loss_l1
    parts = {
        "obj": loss_obj.item(),
        "ciou": loss_ciou.item(),
        "l1": loss_l1.item(),
        "n_pos": n_objs,
    }
    if return_obj_target:
        parts["obj_target"] = obj_target
        parts["ignore_mask"] = ignore_mask
    return total_loss, parts


def decode_predictions(det_pred, score_thresh=0.05, nms_iou=0.50, max_dets=100):
    """Decodifica picchi locali 3x3 della griglia [B, 5, G_h, G_w] (obj + l,t,r,b) in bbox XYXY."""
    pred = det_pred.detach().float()
    bsz, _, grid_h, grid_w = pred.shape

    scores = torch.sigmoid(pred[:, 0])
    hmax = F.max_pool2d(
        scores.unsqueeze(1), kernel_size=3, stride=1, padding=1
    ).squeeze(1)
    peak_mask = (scores == hmax) & (scores >= score_thresh)

    results = []
    for b in range(bsz):
        ys, xs = peak_mask[b].nonzero(as_tuple=True)
        if ys.numel() == 0:
            results.append(
                (
                    torch.zeros((0, 4), device=pred.device, dtype=torch.float32),
                    torch.zeros((0,), device=pred.device, dtype=torch.float32),
                )
            )
            continue

        ltrb = torch.exp(pred[b, 1:5, ys, xs].transpose(0, 1).clamp(-4.0, 5.0))
        cx_grid = xs.float() + 0.5
        cy_grid = ys.float() + 0.5
        boxes_b = torch.stack(
            [
                (cx_grid - ltrb[:, 0]) / grid_w,
                (cy_grid - ltrb[:, 1]) / grid_h,
                (cx_grid + ltrb[:, 2]) / grid_w,
                (cy_grid + ltrb[:, 3]) / grid_h,
            ],
            dim=1,
        ).clamp(0.0, 1.0)
        scores_b = scores[b, ys, xs]

        keep = nms(boxes_b, scores_b, nms_iou)[:max_dets]
        results.append((boxes_b[keep], scores_b[keep]))

    return results


class DetectionEvaluator:
    """Valutatore AP@0.50, AP@0.25 e Precision/Recall/F1/IoU su immagini RGBT annotate."""

    def __init__(self, score_thresh=0.01, nms_iou=0.50):
        self.score_thresh = score_thresh
        self.nms_iou = nms_iou
        self.gt_per_image = []
        self.preds = []  # tuple (score, img_idx, box_tensor_cpu[4])

    def update(self, det_pred, boxes_list, has_bbox):
        det_indices = has_bbox.nonzero(as_tuple=True)[0]
        if len(det_indices) == 0:
            return

        decoded = decode_predictions(
            det_pred[det_indices],
            score_thresh=self.score_thresh,
            nms_iou=self.nms_iou,
        )
        for orig_idx, (pred_boxes, pred_scores) in zip(det_indices.tolist(), decoded):
            img_idx = len(self.gt_per_image)
            gt_b = boxes_list[orig_idx].detach().cpu().float()
            self.gt_per_image.append(gt_b)
            pred_boxes_cpu = pred_boxes.cpu()
            pred_scores_cpu = pred_scores.cpu()
            for s, box in zip(pred_scores_cpu.tolist(), pred_boxes_cpu):
                self.preds.append((s, img_idx, box))

    def _eval_at_iou(self, iou_thresh):
        total_gt = sum(len(gt) for gt in self.gt_per_image)
        if total_gt == 0 or len(self.preds) == 0:
            return {
                "ap": 0.0,
                "scores": torch.empty(0),
                "tp_cum": torch.empty(0),
                "fp_cum": torch.empty(0),
                "matched_ious": [],
                "total_gt": total_gt,
            }

        preds_sorted = sorted(self.preds, key=lambda x: x[0], reverse=True)
        matched = [
            torch.zeros(len(gt), dtype=torch.bool) for gt in self.gt_per_image
        ]

        tps = torch.zeros(len(preds_sorted), dtype=torch.float32)
        fps = torch.zeros(len(preds_sorted), dtype=torch.float32)
        scores = torch.empty(len(preds_sorted), dtype=torch.float32)
        matched_ious = []

        for idx, (score, img_idx, pred_box) in enumerate(preds_sorted):
            scores[idx] = score
            gt_boxes = self.gt_per_image[img_idx]
            if len(gt_boxes) == 0:
                fps[idx] = 1.0
                continue

            ious = box_iou(pred_box.unsqueeze(0), gt_boxes).squeeze(0)
            best_iou, best_gt_idx = ious.max(dim=0)
            b_iou = best_iou.item()
            b_idx = best_gt_idx.item()

            if b_iou >= iou_thresh and not matched[img_idx][b_idx]:
                matched[img_idx][b_idx] = True
                tps[idx] = 1.0
                matched_ious.append((score, b_iou))
            else:
                fps[idx] = 1.0

        tp_cum = torch.cumsum(tps, dim=0)
        fp_cum = torch.cumsum(fps, dim=0)
        recalls = tp_cum / total_gt
        precisions = tp_cum / (tp_cum + fp_cum).clamp(min=1e-9)

        # VOC all-point interpolation
        mrec = torch.cat([torch.tensor([0.0]), recalls, torch.tensor([1.0])])
        mpre = torch.cat([torch.tensor([0.0]), precisions, torch.tensor([0.0])])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = torch.maximum(mpre[i], mpre[i + 1])
        idx_change = torch.where(mrec[1:] != mrec[:-1])[0]
        ap = torch.sum((mrec[idx_change + 1] - mrec[idx_change]) * mpre[idx_change + 1]).item()

        return {
            "ap": ap,
            "scores": scores,
            "tp_cum": tp_cum,
            "fp_cum": fp_cum,
            "tps": tps,
            "matched_ious": matched_ious,
            "total_gt": total_gt,
        }

    def _op_point(self, res50, conf_thresh):
        total_gt = res50["total_gt"]
        scores = res50["scores"]
        if total_gt == 0 or scores.numel() == 0:
            return {
                "conf": conf_thresh,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "tp": 0,
                "fp": 0,
                "fn": total_gt,
            }

        mask = scores >= conf_thresh
        n_kept = int(mask.sum().item())
        if n_kept == 0:
            tp, fp = 0, 0
        else:
            tp = int(res50["tp_cum"][n_kept - 1].item())
            fp = int(res50["fp_cum"][n_kept - 1].item())
        fn = total_gt - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(total_gt, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "conf": conf_thresh,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    def compute(self):
        res50 = self._eval_at_iou(0.50)
        res25 = self._eval_at_iou(0.25)

        total_gt = res50["total_gt"]
        op_30 = self._op_point(res50, 0.30)
        op_50 = self._op_point(res50, 0.50)

        # Best F1 lungo la curva PR (IoU >= 0.50)
        best_f1_op = op_30
        scores = res50["scores"]
        if total_gt > 0 and scores.numel() > 0:
            recalls = res50["tp_cum"] / total_gt
            precisions = res50["tp_cum"] / (res50["tp_cum"] + res50["fp_cum"]).clamp(min=1e-9)
            f1s = 2 * precisions * recalls / (precisions + recalls).clamp(min=1e-9)
            best_idx = int(torch.argmax(f1s).item())
            best_th = float(scores[best_idx].item())
            tp = int(res50["tp_cum"][best_idx].item())
            fp = int(res50["fp_cum"][best_idx].item())
            fn = total_gt - tp
            prec = float(precisions[best_idx].item())
            rec = float(recalls[best_idx].item())
            best_f1_op = {
                "conf": best_th,
                "precision": prec,
                "recall": rec,
                "f1": float(f1s[best_idx].item()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }

        # Mean IoU sui TP al miglior punto operativo (o su conf >= 0.01 se nessun TP al best_f1)
        matched_pairs = res50["matched_ious"]
        best_th = best_f1_op["conf"] if best_f1_op["tp"] > 0 else 0.0
        ious_best = [iou for s, iou in matched_pairs if s >= best_th]
        ious_30 = [iou for s, iou in matched_pairs if s >= 0.30]
        mean_iou = (
            float(sum(ious_30) / len(ious_30))
            if ious_30
            else (float(sum(ious_best) / len(ious_best)) if ious_best else 0.0)
        )

        # Metriche diagnostiche su negativi puri e centratura (box-style agnostic)
        num_neg_images = sum(1 for gt in self.gt_per_image if len(gt) == 0)
        neg_fp_30 = 0
        neg_fp_50 = 0
        centers_by_img = {}
        for score, img_idx, box in self.preds:
            if score < 0.30:
                continue
            if len(self.gt_per_image[img_idx]) == 0:
                neg_fp_30 += 1
                if score >= 0.50:
                    neg_fp_50 += 1
            else:
                cx = 0.5 * (box[0].item() + box[2].item())
                cy = 0.5 * (box[1].item() + box[3].item())
                centers_by_img.setdefault(img_idx, []).append((cx, cy))

        center_hits = 0
        for img_idx, gt in enumerate(self.gt_per_image):
            if len(gt) == 0:
                continue
            cs = centers_by_img.get(img_idx, [])
            if not cs:
                continue
            for gx1, gy1, gx2, gy2 in gt.tolist():
                if any(gx1 <= cx <= gx2 and gy1 <= cy <= gy2 for cx, cy in cs):
                    center_hits += 1
        center_hit_30 = (center_hits / total_gt) if total_gt > 0 else 0.0

        return {
            "ap50": res50["ap"],
            "ap25": res25["ap"],
            "total_gt": total_gt,
            "num_images": len(self.gt_per_image),
            "num_neg_images": num_neg_images,
            "neg_fp_30": neg_fp_30,
            "neg_fp_50": neg_fp_50,
            "center_hit_30": center_hit_30,
            "op_30": op_30,
            "op_50": op_50,
            "best_f1": best_f1_op,
            "mean_iou": mean_iou,
        }
