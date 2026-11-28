import math
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleClassifierModel(nn.Module):
    def __init__(
        self,
        model_name="resnet50",
        pretrained=True,
        num_classes=1,
        drop_rate=0.4,
        drop_path_rate=0.2,
        fusion_mode="sum_norm",
    ):
        super().__init__()
        self.fusion_mode = fusion_mode

        # 1. Branch RGB (3 canali, pre-addestrato su ImageNet, senza classificatore finale)
        self.rgb_backbone = timm.create_model(
            model_name=model_name,
            pretrained=pretrained,
            in_chans=3,
            num_classes=0,
            drop_path_rate=drop_path_rate,
            global_pool="max",
        )

        # 2. Branch Termico (1 canale, pesi conv1 adattati da ImageNet, senza classificatore)
        self.thermal_backbone = timm.create_model(
            model_name=model_name,
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,
            drop_path_rate=drop_path_rate,
            global_pool="max",
        )

        # Dimensione reale del vettore di feature in uscita dalla backbone
        feat_dim = getattr(
            self.rgb_backbone, "head_hidden_size", self.rgb_backbone.num_features
        )

        self.fuse_norm = nn.LayerNorm(feat_dim)

        self.rgb_norm = nn.LayerNorm(feat_dim)
        self.thermal_norm = nn.LayerNorm(feat_dim)

        if self.fusion_mode == "gated_norm":
            # Inizializzato a zero in modo che sigmoid(0) = 0.5 (partenza bilanciata 50/50)
            self.gate = nn.Parameter(torch.zeros(feat_dim))

        self.dropout = nn.Dropout(p=drop_rate)
        self.classifier = nn.Linear(in_features=feat_dim, out_features=num_classes)

    def forward(self, x):
        x_rgb = x[:, :3, :, :]
        x_thermal = x[:, 3:4, :, :]

        rgb_features = self.rgb_norm(self.rgb_backbone(x_rgb))  # [b, feat_dim]
        thermal_features = self.thermal_norm(self.thermal_backbone(x_thermal))

        if self.fusion_mode == "sum_norm":
            fused_raw = (rgb_features + thermal_features) / 2.0
        elif self.fusion_mode == "max_norm":
            fused_raw = torch.max(rgb_features, thermal_features)
        elif self.fusion_mode == "gated_norm":
            alpha = torch.sigmoid(self.gate)
            fused_raw = alpha * rgb_features + (1.0 - alpha) * thermal_features
        elif self.fusion_mode == "prod_norm":
            fused_raw = rgb_features * thermal_features
        else:
            raise ValueError(f"Modalità di fusione non supportata: {self.fusion_mode}")

        fused_features = self.fuse_norm(fused_raw)

        rgb_logits = self.classifier(self.dropout(rgb_features)).squeeze(1)
        thermal_logits = self.classifier(self.dropout(thermal_features)).squeeze(1)
        fused_logits = self.classifier(self.dropout(fused_features)).squeeze(1)

        return {
            "fused": fused_logits,
            "rgb": rgb_logits,
            "thermal": thermal_logits,
        }


class FeaturePyramidNetwork(nn.Module):
    def __init__(self, high_res_channels, hidden_dim=128, out_dim=128):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.out_dim = out_dim

        self.lat_low = nn.Sequential(
            nn.Conv2d(
                high_res_channels * 4,
                hidden_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
        )
        self.lat_mid = nn.Sequential(
            nn.Conv2d(
                high_res_channels * 2,
                hidden_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
        )
        self.lat_high = nn.Sequential(
            nn.Conv2d(
                high_res_channels,
                hidden_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
        )

        self.smooth_mid = nn.Sequential(
            nn.Conv2d(
                hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
        )
        self.smooth_high = nn.Sequential(
            nn.Conv2d(
                hidden_dim, out_dim, kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )

    def forward(self, x):
        x_high_res, x_normal_res, x_low_res = x

        p4 = self.lat_low(x_low_res)
        p3 = self.smooth_mid(
            self.lat_mid(x_normal_res)
            + F.interpolate(
                p4, size=x_normal_res.shape[-2:], mode="bilinear", align_corners=False
            )
        )
        p2 = self.smooth_high(
            self.lat_high(x_high_res)
            + F.interpolate(
                p3, size=x_high_res.shape[-2:], mode="bilinear", align_corners=False
            )
        )
        return p2


class BranchNormDetHead(nn.Module):
    """Testa di detection a 2 blocchi con convoluzioni condivise e BatchNorm2d separata per ramo."""

    def __init__(self, in_ch, out_ch, branches=("fused", "rgb", "thermal")):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bns1 = nn.ModuleDict({b: nn.BatchNorm2d(in_ch) for b in branches})
        self.conv2 = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bns2 = nn.ModuleDict({b: nn.BatchNorm2d(in_ch) for b in branches})
        self.act = nn.GELU()
        self.conv_out = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x, branch):
        x = self.act(self.bns1[branch](self.conv1(x)))
        x = self.act(self.bns2[branch](self.conv2(x)))
        return self.conv_out(x)


class MultiTaskModel(nn.Module):
    def __init__(
        self,
        model_name="resnet50",
        pretrained=True,
        num_classes=1,
        drop_rate=0.4,
        drop_path_rate=0.2,
        fusion_mode="max_norm",
        detection_layer=1,
    ):
        super().__init__()
        self.single_cls_model = SingleClassifierModel(
            model_name=model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            fusion_mode=fusion_mode,
        )
        self.det_layers = [detection_layer, detection_layer + 1, detection_layer + 2]
        self.fusion_mode = fusion_mode

        det_high_res_channels = self.single_cls_model.rgb_backbone.feature_info[
            self.det_layers[0]
        ]["num_chs"]

        det_dim = 128
        self.rgb_module = FeaturePyramidNetwork(
            high_res_channels=det_high_res_channels, hidden_dim=det_dim, out_dim=det_dim
        )

        self.thermal_module = FeaturePyramidNetwork(
            high_res_channels=det_high_res_channels, hidden_dim=det_dim, out_dim=det_dim
        )

        self.fusion_module = nn.Sequential(
            nn.Conv2d(
                in_channels=det_dim * 2,
                out_channels=det_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(det_dim),
            nn.GELU(),
            nn.Conv2d(
                in_channels=det_dim,
                out_channels=det_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(det_dim),
            nn.GELU(),
        )

        self.obj_head = BranchNormDetHead(det_dim, 1)
        self.reg_head = BranchNormDetHead(det_dim, 4)
        # Inizializza objectness al prior sparso su griglia 160x160 (-4.5 -> p≈0.011)
        # e regressione a ln(3.0) celle (~24x24 px a stride 4).
        with torch.no_grad():
            self.obj_head.conv_out.bias.fill_(-4.5)
            self.reg_head.conv_out.bias.fill_(math.log(3.0))

    def _apply_det_head(self, feat_map, branch):
        return torch.cat(
            [self.obj_head(feat_map, branch), self.reg_head(feat_map, branch)], dim=1
        )

    def _classify_fused(self, rgb_features, thermal_features):
        if self.fusion_mode == "sum_norm":
            fused_raw = (rgb_features + thermal_features) / 2.0
        elif self.fusion_mode == "max_norm":
            fused_raw = torch.max(rgb_features, thermal_features)
        elif self.fusion_mode == "gated_norm":
            alpha = torch.sigmoid(self.single_cls_model.gate)
            fused_raw = alpha * rgb_features + (1.0 - alpha) * thermal_features
        elif self.fusion_mode == "prod_norm":
            fused_raw = rgb_features * thermal_features
        else:
            raise ValueError(f"Modalità di fusione non supportata: {self.fusion_mode}")

        fused_features = self.single_cls_model.fuse_norm(fused_raw)
        thermal_logits = self.single_cls_model.classifier(
            self.single_cls_model.dropout(thermal_features)
        ).squeeze(1)
        fused_logits = self.single_cls_model.classifier(
            self.single_cls_model.dropout(fused_features)
        ).squeeze(1)
        return thermal_logits, fused_logits

    def forward(self, x, has_th=None):
        x_rgb = x[:, :3, :, :]
        x_thermal = x[:, 3:4, :, :]

        rgb_out, rgb_det = self.single_cls_model.rgb_backbone.forward_intermediates(
            x_rgb, indices=self.det_layers
        )
        rgb_det = self.rgb_module(rgb_det)
        det_rgb = self._apply_det_head(rgb_det, "rgb")

        rgb_out = self.single_cls_model.rgb_backbone.global_pool(rgb_out)
        rgb_features = self.single_cls_model.rgb_norm(rgb_out)  # [b, feat_dim]
        rgb_logits = self.single_cls_model.classifier(
            self.single_cls_model.dropout(rgb_features)
        ).squeeze(1)

        all_th = has_th is None or bool(has_th.all().item())
        if all_th:
            th_out, th_det = (
                self.single_cls_model.thermal_backbone.forward_intermediates(
                    x_thermal, indices=self.det_layers
                )
            )
            th_det = self.thermal_module(th_det)
            det_thermal = self._apply_det_head(th_det, "thermal")
            det_fused_map = self.fusion_module(torch.cat([rgb_det, th_det], dim=1))
            det_out = self._apply_det_head(det_fused_map, "fused")

            th_out = self.single_cls_model.thermal_backbone.global_pool(th_out)
            thermal_features = self.single_cls_model.thermal_norm(th_out)
            thermal_logits, fused_logits = self._classify_fused(
                rgb_features, thermal_features
            )

            feat_det_rgb = rgb_det
            feat_det_th = th_det
            feat_det_fused = det_fused_map
            feat_kd_idx = None
        else:
            det_out = torch.zeros_like(det_rgb)
            det_thermal = torch.zeros_like(det_rgb)
            thermal_logits = torch.zeros_like(rgb_logits)
            fused_logits = torch.zeros_like(rgb_logits)

            th_idx = has_th.nonzero(as_tuple=True)[0]
            feat_det_rgb = None
            feat_det_th = None
            feat_det_fused = None
            feat_kd_idx = th_idx
            if th_idx.numel() > 0:
                th_out, th_det = (
                    self.single_cls_model.thermal_backbone.forward_intermediates(
                        x_thermal[th_idx], indices=self.det_layers
                    )
                )
                th_det = self.thermal_module(th_det)
                det_th_sub = self._apply_det_head(th_det, "thermal")
                det_fused_sub = self.fusion_module(
                    torch.cat([rgb_det[th_idx], th_det], dim=1)
                )
                det_fus_sub = self._apply_det_head(det_fused_sub, "fused")

                th_out = self.single_cls_model.thermal_backbone.global_pool(th_out)
                th_feat_sub = self.single_cls_model.thermal_norm(th_out)
                th_log_sub, fus_log_sub = self._classify_fused(
                    rgb_features[th_idx], th_feat_sub
                )

                det_thermal[th_idx] = det_th_sub.to(det_thermal.dtype)
                det_out[th_idx] = det_fus_sub.to(det_out.dtype)
                thermal_logits[th_idx] = th_log_sub.to(thermal_logits.dtype)
                fused_logits[th_idx] = fus_log_sub.to(fused_logits.dtype)

                feat_det_rgb = rgb_det[th_idx]
                feat_det_th = th_det
                feat_det_fused = det_fused_sub

        out = {
            "fused": fused_logits,
            "rgb": rgb_logits,
            "thermal": thermal_logits,
            "det": det_out,
            "det_rgb": det_rgb,
            "det_thermal": det_thermal,
        }
        if self.training:
            out["feat_det_rgb"] = feat_det_rgb
            out["feat_det_th"] = feat_det_th
            out["feat_det_fused"] = feat_det_fused
            out["feat_kd_idx"] = feat_kd_idx
        return out
