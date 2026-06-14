from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset
from torchvision.models import efficientnet_b3
from tqdm.auto import tqdm

try:
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
except Exception:
    SegformerConfig = None
    SegformerForSemanticSegmentation = None

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, read_json, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


class RoofSegmentationDataset(Dataset[dict[str, Any]]):
    def __init__(self, samples: list[dict[str, Any]], image_size_px: int, augment: bool) -> None:
        self._samples = samples
        self._image_size_px = int(image_size_px)
        self._augment = bool(augment)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self._samples[index]
        image_tensor = self._load_image(Path(str(sample["image_path"])))
        ndsm_tensor = self._load_ndsm(Path(str(sample["ndsm_path"])))
        mask_tensor = self._load_mask(Path(str(sample["mask_path"])))
        stacked = torch.cat([image_tensor, ndsm_tensor], dim=0)
        if self._augment:
            stacked, mask_tensor = self._augment_sample(stacked, mask_tensor)
        stacked = F.interpolate(stacked.unsqueeze(0), size=(self._image_size_px, self._image_size_px), mode="bilinear", align_corners=False).squeeze(0)
        mask_tensor = F.interpolate(mask_tensor.unsqueeze(0).unsqueeze(0).float(), size=(self._image_size_px, self._image_size_px), mode="nearest").squeeze(0).squeeze(0).long()
        return {
            "image": stacked.float(),
            "mask": mask_tensor,
            "object_id": str(sample["object_id"]),
            "split": str(sample["split"]),
        }

    def _augment_sample(self, image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[1])
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[1])
            mask = torch.flip(mask, dims=[0])
        rotation_k = int(torch.randint(0, 4, (1,)).item())
        if rotation_k:
            image = torch.rot90(image, k=rotation_k, dims=[1, 2])
            mask = torch.rot90(mask, k=rotation_k, dims=[0, 1])
        return image, mask

    def _load_image(self, path: Path) -> torch.Tensor:
        if not path.exists():
            raise FileNotFoundError(f"Missing roof image: {path}")
        array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(np.transpose(array, (2, 0, 1)))

    def _load_ndsm(self, path: Path) -> torch.Tensor:
        if not path.exists():
            raise FileNotFoundError(f"Missing nDSM image: {path}")
        with rasterio.open(path) as dataset:
            array = dataset.read(1).astype(np.float32)
            nodata = dataset.nodata
        finite_mask = np.isfinite(array)
        if nodata is not None:
            finite_mask &= array != float(nodata)
        values = array[finite_mask]
        if values.size == 0:
            normalized = np.zeros_like(array, dtype=np.float32)
        else:
            positive_values = values[values > 0.0]
            if positive_values.size == 0:
                positive_values = values
            lower = float(np.percentile(positive_values, 1.0))
            upper = float(np.percentile(positive_values, 99.0))
            if not math.isfinite(lower):
                lower = float(np.min(positive_values))
            if not math.isfinite(upper):
                upper = float(np.max(positive_values))
            if upper <= lower:
                upper = lower + 1.0
            clipped = np.clip(array, lower, upper)
            normalized = (clipped - lower) / (upper - lower)
            normalized[~finite_mask] = 0.0
        normalized = np.clip(normalized, 0.0, 1.0)
        return torch.from_numpy(normalized[None, :, :])

    def _load_mask(self, path: Path) -> torch.Tensor:
        if not path.exists():
            raise FileNotFoundError(f"Missing roof mask: {path}")
        array = np.asarray(Image.open(path).convert("L"), dtype=np.int64)
        return torch.from_numpy(array)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.block = ConvBlock(out_channels + skip_channels, out_channels) if skip_channels > 0 else ConvBlock(out_channels, out_channels)
        self.skip_channels = skip_channels

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = self.up(inputs)
        if self.skip_channels > 0 and skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.block(x)


class EfficientNetB3RoofUNet(nn.Module):
    def __init__(self, input_channels: int, num_classes: int) -> None:
        super().__init__()
        backbone = efficientnet_b3(weights=None)
        first_conv = backbone.features[0][0]
        backbone.features[0][0] = nn.Conv2d(
            input_channels,
            int(first_conv.out_channels),
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=False,
        )
        self.encoder = backbone.features
        self.bottleneck = nn.Sequential(
            nn.Conv2d(1536, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.up4 = UpBlock(512, 96, 256)
        self.up3 = UpBlock(256, 48, 128)
        self.up2 = UpBlock(128, 32, 64)
        self.up1 = UpBlock(64, 24, 32)
        self.up0 = UpBlock(32, 0, 32)
        self.classifier = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs
        skip_128 = None
        skip_64 = None
        skip_32 = None
        skip_16 = None
        for index, layer in enumerate(self.encoder):
            x = layer(x)
            if index == 1:
                skip_128 = x
            elif index == 2:
                skip_64 = x
            elif index == 3:
                skip_32 = x
            elif index == 4:
                skip_16 = x
            elif index == 8:
                break
        x = self.bottleneck(x)
        x = self.up4(x, skip_16)
        x = self.up3(x, skip_32)
        x = self.up2(x, skip_64)
        x = self.up1(x, skip_128)
        x = self.up0(x, None)
        return self.classifier(x)


class MultiClassDiceLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights.float())

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probabilities = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(targets.long(), num_classes=probabilities.shape[1]).permute(0, 3, 1, 2).float()
        intersection = torch.sum(probabilities * one_hot, dim=(0, 2, 3))
        denominator = torch.sum(probabilities + one_hot, dim=(0, 2, 3))
        dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
        weighted = dice * self.class_weights
        return 1.0 - (weighted.sum() / self.class_weights.sum().clamp_min(1e-6))


class MultiClassFocalLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights.float())
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets.long(), weight=self.class_weights, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()


def _training_settings(config: PipelineConfig) -> dict[str, Any]:
    raw_settings = config.values.get("roof_segmentation", {})
    if not isinstance(raw_settings, dict):
        raw_settings = {}
    return {
        "image_size_px": int(raw_settings.get("image_size_px", 256)),
        "num_workers": int(raw_settings.get("num_workers", 0)),
        "device": str(raw_settings.get("device", "auto")),
        "class_labels": [str(item) for item in raw_settings.get("class_labels", ["background", "roof_area"])],
        "class_weights": dict(raw_settings.get("class_weights", {"background": 1.0, "roof_area": 2.0})),
        "default_experiments": [str(item) for item in raw_settings.get("default_experiments", ["unet_efficientnet_b3", "segformer_b1"])],
    }


def _resolve_training_root(config: PipelineConfig, run_id: str, experiment_name: str, paths: dict[str, Any]) -> Path:
    template = str(paths["roof_segmentation_training"])
    return resolve_project_path(config, template.format(run_id=run_id, experiment_name=experiment_name))


def _resolve_checkpoint_path(config: PipelineConfig, run_id: str, experiment_name: str, paths: dict[str, Any], key: str) -> Path:
    template = str(paths[key])
    return resolve_project_path(config, template.format(run_id=run_id, experiment_name=experiment_name))


def _load_manifest(config: PipelineConfig, paths: dict[str, Any]) -> dict[str, Any]:
    manifest_path = resolve_project_path(config, str(paths["roof_segmentation_manifest"]))
    if not manifest_path.exists():
        raise FileNotFoundError(f"Roof segmentation dataset manifest not found: {manifest_path}")
    payload = read_json(manifest_path)
    if not isinstance(payload, dict):
        raise ValueError(f"Dataset manifest must be a JSON object: {manifest_path}")
    return payload


def _selected_experiments(plan: dict[str, Any], experiment_names: list[str] | None) -> list[dict[str, Any]]:
    experiments = plan.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("Roof segmentation experiment plan is empty.")
    if experiment_names is None or not experiment_names:
        return [dict(item) for item in experiments if isinstance(item, dict)]
    selected = {name.strip().lower() for name in experiment_names}
    picked = [dict(item) for item in experiments if isinstance(item, dict) and str(item.get("experiment_name", "")).lower() in selected]
    if not picked:
        raise ValueError(f"No matching roof segmentation experiments found for: {sorted(selected)}")
    return picked


def _class_weights_tensor(experiment: dict[str, Any], device: torch.device) -> torch.Tensor:
    class_labels = experiment.get("class_labels", [])
    class_weights = experiment.get("class_weights", {})
    if not isinstance(class_labels, list) or not isinstance(class_weights, dict):
        raise ValueError("Experiment plan class labels and class weights must be valid.")
    weights = [float(class_weights.get(str(label), 1.0)) for label in class_labels]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _build_dataloaders(
    samples: list[dict[str, Any]],
    image_size_px: int,
    num_workers: int,
    batch_size: int,
) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]]]:
    train_samples = [sample for sample in samples if str(sample.get("split", "")).lower() == "train"]
    val_samples = [sample for sample in samples if str(sample.get("split", "")).lower() == "val"]
    if not train_samples:
        raise ValueError("No training samples were found in the dataset manifest.")
    if not val_samples:
        raise ValueError("No validation samples were found in the dataset manifest.")
    train_dataset = RoofSegmentationDataset(train_samples, image_size_px=image_size_px, augment=True)
    val_dataset = RoofSegmentationDataset(val_samples, image_size_px=image_size_px, augment=False)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)
    return train_loader, val_loader


def _confusion_matrix(predictions: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    with torch.no_grad():
        predictions = predictions.view(-1).to(torch.int64)
        targets = targets.view(-1).to(torch.int64)
        valid = (targets >= 0) & (targets < num_classes)
        indices = targets[valid] * num_classes + predictions[valid]
        matrix = torch.bincount(indices, minlength=num_classes * num_classes)
        return matrix.reshape(num_classes, num_classes)


def _metrics_from_confusion(matrix: torch.Tensor) -> dict[str, Any]:
    matrix = matrix.to(torch.float32)
    true_positive = torch.diag(matrix)
    false_positive = matrix.sum(dim=0) - true_positive
    false_negative = matrix.sum(dim=1) - true_positive
    union = true_positive + false_positive + false_negative
    iou = torch.where(union > 0, true_positive / union, torch.zeros_like(union))
    accuracy = torch.where(matrix.sum() > 0, true_positive.sum() / matrix.sum(), torch.tensor(0.0))
    return {
        "pixel_accuracy": float(accuracy.item()),
        "mean_iou": float(iou.mean().item()),
        "class_iou": [float(value) for value in iou.tolist()],
    }


def _evaluate(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    loss_fn: nn.Module,
    num_classes: int,
    architecture: str,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = _forward_logits(model, images, architecture, (masks.shape[-2], masks.shape[-1]))
            loss = loss_fn(logits, masks)
            total_loss += float(loss.item())
            total_batches += 1
            predictions = torch.argmax(logits, dim=1)
            confusion += _confusion_matrix(predictions, masks, num_classes).to(device)
    metrics = _metrics_from_confusion(confusion.cpu())
    metrics["loss"] = total_loss / max(1, total_batches)
    return metrics


def _preview_prediction(
    model: nn.Module,
    dataset: RoofSegmentationDataset,
    device: torch.device,
    preview_path: Path,
    architecture: str,
) -> None:
    sample = dataset[0]
    with torch.no_grad():
        image = sample["image"].unsqueeze(0).to(device)
        logits = _forward_logits(model, image, architecture, (sample["mask"].shape[-2], sample["mask"].shape[-1]))
        prediction = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    rgb = (sample["image"][:3].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    gt = sample["mask"].cpu().numpy().astype(np.uint8)
    overlay_gt = _overlay(rgb, gt, title=f"gt {sample['object_id']}")
    overlay_pred = _overlay(rgb, prediction, title=f"pred {sample['object_id']}")
    canvas = Image.new("RGB", (overlay_gt.width + overlay_pred.width, max(overlay_gt.height, overlay_pred.height)), color=(255, 255, 255))
    canvas.paste(overlay_gt, (0, 0))
    canvas.paste(overlay_pred, (overlay_gt.width, 0))
    ensure_directory(preview_path.parent)
    canvas.save(preview_path, quality=92)


def _overlay(rgb: np.ndarray, mask: np.ndarray, title: str) -> Image.Image:
    image = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    overlay[mask == 1] = np.array([255, 220, 0, 90], dtype=np.uint8)
    blended = Image.alpha_composite(image, Image.fromarray(overlay, mode="RGBA"))
    draw = ImageDraw.Draw(blended, "RGBA")
    draw.rectangle((8, 8, 340, 42), fill=(0, 0, 0, 160))
    draw.text((16, 16), title, fill=(255, 255, 255), font=ImageFont.load_default())
    return blended.convert("RGB")


def _device_from_setting(setting: str) -> torch.device:
    if setting.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(setting)


def _experiment_model_info(experiment: dict[str, Any]) -> dict[str, Any]:
    model = experiment.get("model", {})
    if not isinstance(model, dict):
        raise ValueError("Experiment model settings must be a JSON object.")
    architecture = str(model.get("architecture", "")).lower()
    backbone = str(model.get("backbone", ""))
    return {"architecture": architecture, "backbone": backbone}


def _experiment_training_info(experiment: dict[str, Any]) -> dict[str, Any]:
    training = experiment.get("training", {})
    if not isinstance(training, dict):
        raise ValueError("Experiment training settings must be a JSON object.")
    return training


def _build_segformer_model(input_channels: int, num_classes: int) -> nn.Module:
    if SegformerConfig is None or SegformerForSemanticSegmentation is None:
        raise ImportError(
            "transformers is required for SegFormer training. Install it in the lod2_vlm environment before running full training."
        )
    config = SegformerConfig(
        num_channels=input_channels,
        num_labels=num_classes,
        num_encoder_blocks=4,
        depths=[2, 2, 2, 2],
        sr_ratios=[8, 4, 2, 1],
        hidden_sizes=[64, 128, 320, 512],
        patch_sizes=[7, 3, 3, 3],
        strides=[4, 2, 2, 2],
        mlp_ratios=[4, 4, 4, 4],
        num_attention_heads=[1, 2, 5, 8],
        decoder_hidden_size=256,
        hidden_act="gelu",
        classifier_dropout_prob=0.1,
        drop_path_rate=0.1,
        reshape_last_stage=True,
        semantic_loss_ignore_index=255,
    )
    return SegformerForSemanticSegmentation(config)


def _forward_logits(model: nn.Module, inputs: torch.Tensor, architecture: str, target_size: tuple[int, int]) -> torch.Tensor:
    if architecture == "segformer":
        outputs = model(pixel_values=inputs)
        logits = outputs.logits
        if logits.shape[-2:] != target_size:
            logits = F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)
        return logits
    return model(inputs)


def _build_model(experiment: dict[str, Any], input_channels: int, num_classes: int) -> nn.Module:
    info = _experiment_model_info(experiment)
    architecture = info["architecture"]
    if architecture == "unet":
        return EfficientNetB3RoofUNet(input_channels=input_channels, num_classes=num_classes)
    if architecture == "segformer":
        return _build_segformer_model(input_channels=input_channels, num_classes=num_classes)
    raise ValueError(f"Unsupported roof segmentation architecture: {architecture}")


def _train_experiment(
    config: PipelineConfig,
    run_id: str,
    experiment: dict[str, Any],
    samples: list[dict[str, Any]],
    settings: dict[str, Any],
    paths: dict[str, Any],
    logger: Any,
    overwrite: bool,
    epochs_override: int | None,
    image_size_override: int | None,
) -> dict[str, Any]:
    experiment_name = str(experiment["experiment_name"])
    model_info = _experiment_model_info(experiment)
    training_info = _experiment_training_info(experiment)
    architecture = model_info["architecture"]
    backbone = model_info["backbone"]
    training_root = _resolve_training_root(config, run_id, experiment_name, paths)
    best_checkpoint = _resolve_checkpoint_path(config, run_id, experiment_name, paths, "roof_segmentation_best_checkpoint")
    last_checkpoint = _resolve_checkpoint_path(config, run_id, experiment_name, paths, "roof_segmentation_last_checkpoint")
    report_dir = resolve_project_path(config, str(paths["output"]))
    report_path = resolve_project_path(config, str(paths["roof_segmentation_training_report"]))
    preview_path = resolve_project_path(config, str(paths["roof_segmentation_training_preview"]))
    for candidate in (best_checkpoint, last_checkpoint):
        if candidate.exists():
            refuse_overwrite(candidate, overwrite)
    if report_path.exists():
        refuse_overwrite(report_path, overwrite)
    ensure_directory(training_root)
    ensure_directory(best_checkpoint.parent)
    ensure_directory(last_checkpoint.parent)
    ensure_directory(report_dir)

    device = _device_from_setting(settings["device"])
    image_size_px = int(image_size_override if image_size_override is not None else settings["image_size_px"])
    num_workers = int(settings["num_workers"])
    batch_size = int(training_info.get("batch_size", 1))
    train_loader, val_loader = _build_dataloaders(samples, image_size_px=image_size_px, num_workers=num_workers, batch_size=batch_size)
    num_classes = int(experiment.get("num_classes", len(settings["class_labels"])))
    input_channels = int(experiment.get("input_channels", 4))
    class_weights = _class_weights_tensor(experiment, device)
    model = _build_model(experiment, input_channels=input_channels, num_classes=num_classes).to(device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    dice_loss = MultiClassDiceLoss(class_weights)
    focal_loss = MultiClassFocalLoss(class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training_info["learning_rate"]), weight_decay=float(training_info["weight_decay"]))
    max_epochs = int(epochs_override if epochs_override is not None else training_info["epochs"])
    history: list[dict[str, Any]] = []
    best_metrics: dict[str, Any] | None = None
    best_epoch = 0
    best_score = -1.0
    epoch_bar = tqdm(range(1, max_epochs + 1), desc=f"{experiment_name}", unit="epoch", leave=True)
    for epoch in epoch_bar:
        model.train()
        train_loss_total = 0.0
        train_batches = 0
        batch_bar = tqdm(train_loader, desc=f"{experiment_name} train", unit="batch", leave=False, total=len(train_loader))
        for batch in batch_bar:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = _forward_logits(model, images, architecture, (masks.shape[-2], masks.shape[-1]))
            loss = ce_loss(logits, masks) + dice_loss(logits, masks) + focal_loss(logits, masks)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_total += float(loss.item())
            train_batches += 1
            batch_bar.set_postfix({"loss": f"{float(loss.item()):.4f}"})
        val_metrics = _evaluate(
            model,
            val_loader,
            device,
            lambda logits, masks: ce_loss(logits, masks) + dice_loss(logits, masks) + focal_loss(logits, masks),
            num_classes,
            architecture,
        )
        train_loss = train_loss_total / max(1, train_batches)
        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": float(val_metrics["loss"]),
            "val_pixel_accuracy": float(val_metrics["pixel_accuracy"]),
            "val_mean_iou": float(val_metrics["mean_iou"]),
            "val_class_iou": val_metrics["class_iou"],
        }
        history.append(epoch_record)
        epoch_bar.set_postfix(
            {
                "train_loss": f"{train_loss:.4f}",
                "val_iou": f"{float(val_metrics['mean_iou']):.4f}",
                "best": f"{best_epoch}",
            }
        )
        logger.info(
            "Epoch completed",
            extra={
                "experiment_name": experiment_name,
                "epoch": epoch,
                "max_epochs": max_epochs,
                "train_loss": train_loss,
                "val_loss": float(val_metrics["loss"]),
                "val_mean_iou": float(val_metrics["mean_iou"]),
                "best_epoch": best_epoch,
            },
        )
        if float(val_metrics["mean_iou"]) > best_score:
            best_score = float(val_metrics["mean_iou"])
            best_epoch = epoch
            best_metrics = dict(val_metrics)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "model": {
                        "architecture": architecture,
                        "backbone": backbone,
                        "input_channels": input_channels,
                        "num_classes": num_classes,
                    },
                    "experiment": experiment,
                },
                best_checkpoint,
            )
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "model": {
                    "architecture": architecture,
                    "backbone": backbone,
                    "input_channels": input_channels,
                    "num_classes": num_classes,
                },
                "experiment": experiment,
            },
            last_checkpoint,
        )

    preview_dataset = RoofSegmentationDataset([sample for sample in samples if str(sample.get("split", "")).lower() == "val"], image_size_px=image_size_px, augment=False)
    if len(preview_dataset) > 0:
        _preview_prediction(model, preview_dataset, device, preview_path, architecture)
    report = {
        "experiment_name": experiment_name,
        "status": "success",
        "training_root": str(training_root),
        "best_checkpoint": str(best_checkpoint),
        "last_checkpoint": str(last_checkpoint),
        "preview_path": str(preview_path),
        "epochs_ran": max_epochs,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics or {},
        "history": history,
        "training_config": {
            "device": str(device),
            "image_size_px": image_size_px,
            "num_workers": num_workers,
            "epochs": max_epochs,
            "learning_rate": float(experiment["training"]["learning_rate"]),
            "weight_decay": float(experiment["training"]["weight_decay"]),
            "optimizer": "adamw",
            "loss": "weighted_ce+dice+focal",
            "input_channels": input_channels,
            "num_classes": num_classes,
            "batch_size": batch_size,
            "architecture": architecture,
            "backbone": backbone,
        },
    }
    epoch_bar.close()
    write_json(report_path, report)
    write_stage_metadata(
        resolve_project_path(config, str(paths["metadata"])),
        f"train-roof-segmentation-{experiment_name}",
        [str(_resolve_checkpoint_path(config, run_id, experiment_name, paths, "roof_segmentation_experiment_plan")), str(_resolve_checkpoint_path(config, run_id, experiment_name, paths, "roof_segmentation_manifest"))],
        [str(best_checkpoint), str(last_checkpoint), str(report_path), str(preview_path)],
        report["training_config"],
        [],
    )
    return report


def _overlay_training_report(report_path: Path, payload: dict[str, Any]) -> None:
    write_json(report_path, payload)


def run_train_roof_segmentation_stage(
    config: PipelineConfig,
    run_id: str,
    experiment_names: list[str] | None,
    overwrite: bool,
    epochs_override: int | None,
    image_size_override: int | None,
) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    settings = _training_settings(config)
    plan_path = resolve_project_path(config, str(paths["roof_segmentation_experiment_plan"]))
    manifest = _load_manifest(config, paths)
    report_path = resolve_project_path(config, str(paths["roof_segmentation_training_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    if report_path.exists():
        refuse_overwrite(report_path, overwrite)
    ensure_directory(report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("train-roof-segmentation", log_dir)

    if not plan_path.exists():
        raise FileNotFoundError(f"Roof segmentation experiment plan not found: {plan_path}")
    plan = read_json(plan_path)
    if not isinstance(plan, dict):
        raise ValueError(f"Experiment plan must be a JSON object: {plan_path}")
    experiments = _selected_experiments(plan, experiment_names)
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Roof segmentation dataset manifest does not contain samples.")

    trained: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for experiment in experiments:
        name = str(experiment.get("experiment_name", "unknown"))
        logger.info("Training roof segmentation baseline", extra={"experiment_name": name})
        trained.append(
            _train_experiment(
                config,
                run_id,
                experiment,
                samples,
                settings,
                paths,
                logger,
                overwrite,
                epochs_override,
                image_size_override,
            )
        )

    report: dict[str, Any] = {
        "status": "success" if not skipped else "partial",
        "roof_segmentation_training_report": str(report_path),
        "experiment_plan": str(plan_path),
        "dataset_manifest": str(resolve_project_path(config, str(paths["roof_segmentation_manifest"]))),
        "trained_experiments": trained,
        "skipped_experiments": skipped,
        "experiment_count": len(experiments),
        "trained_count": len(trained),
        "skipped_count": len(skipped),
    }
    _overlay_training_report(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "train-roof-segmentation",
        [str(plan_path), str(resolve_project_path(config, str(paths["roof_segmentation_manifest"])))],
        [str(report_path)],
        {"experiment_count": len(experiments), "trained_count": len(trained)},
        [],
    )
    return report
