import math
import timm
import torch
import torch.nn as nn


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
    def __init__(self, high_res_channels, hidden_dim, out_dim):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.out_dim = out_dim

        self.high_res_process = nn.Sequential(
            nn.Conv2d(
                in_channels=high_res_channels,
                out_channels=self.hidden_dim,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(num_features=self.hidden_dim),
            nn.GELU(),
        )

        self.normal_res_process = nn.Sequential(
            nn.Conv2d(
                in_channels=high_res_channels * 2,
                out_channels=self.hidden_dim,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(num_features=self.hidden_dim),
            nn.GELU(),
        )

        self.low_res_process = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.Conv2d(
                in_channels=high_res_channels * 4,
                out_channels=self.hidden_dim,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(num_features=self.hidden_dim),
            nn.GELU(),
        )

        self.res_mix = nn.Sequential(
            nn.BatchNorm2d(self.hidden_dim),
            nn.Conv2d(
                in_channels=self.hidden_dim,
                out_channels=out_dim,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
            nn.BatchNorm2d(self.out_dim),
            nn.GELU(),
        )

    def forward(self, x):
        x_high_res, x_normal_res, x_low_res = x

        x = (
            self.high_res_process(x_high_res)
            + self.normal_res_process(x_normal_res)
            + self.low_res_process(x_low_res)
        )

        return self.res_mix(x)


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

        self.rgb_module = FeaturePyramidNetwork(
            high_res_channels=det_high_res_channels, hidden_dim=128, out_dim=32
        )

        self.thermal_module = FeaturePyramidNetwork(
            high_res_channels=det_high_res_channels, hidden_dim=128, out_dim=32
        )

        self.fusion_module = nn.Sequential(
            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )

        self.obj_head = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0),
        )
        self.reg_head = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 4, kernel_size=1, stride=1, padding=0),
        )
        # Inizializza objectness al prior sparso (-3.5 -> p≈0.029) e regressione
        # a ln(1.5) celle per partire subito sulla scala mediana di RGBT-3M (3x3 celle).
        with torch.no_grad():
            self.obj_head[-1].bias.fill_(-3.5)
            self.reg_head[-1].bias.fill_(math.log(1.5))

    def forward(self, x):
        x_rgb = x[:, :3, :, :]
        x_thermal = x[:, 3:4, :, :]

        rgb_out, rgb_det = self.single_cls_model.rgb_backbone.forward_intermediates(
            x_rgb, indices=self.det_layers
        )
        th_out, th_det = self.single_cls_model.thermal_backbone.forward_intermediates(
            x_thermal, indices=self.det_layers
        )

        rgb_det = self.rgb_module(rgb_det)
        th_det = self.thermal_module(th_det)

        det_fused_map = torch.cat([rgb_det, th_det], dim=1)

        det_fused_map = self.fusion_module(det_fused_map)

        det_obj = self.obj_head(det_fused_map)
        det_reg = self.reg_head(det_fused_map)
        det_out = torch.cat([det_obj, det_reg], dim=1)

        rgb_out = self.single_cls_model.rgb_backbone.global_pool(rgb_out)
        th_out = self.single_cls_model.thermal_backbone.global_pool(th_out)

        rgb_features = self.single_cls_model.rgb_norm(rgb_out)  # [b, feat_dim]
        thermal_features = self.single_cls_model.thermal_norm(th_out)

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

        rgb_logits = self.single_cls_model.classifier(
            self.single_cls_model.dropout(rgb_features)
        ).squeeze(1)
        thermal_logits = self.single_cls_model.classifier(
            self.single_cls_model.dropout(thermal_features)
        ).squeeze(1)
        fused_logits = self.single_cls_model.classifier(
            self.single_cls_model.dropout(fused_features)
        ).squeeze(1)

        return {
            "fused": fused_logits,
            "rgb": rgb_logits,
            "thermal": thermal_logits,
            "det": det_out,
        }
