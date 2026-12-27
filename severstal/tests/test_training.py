import torch

from src.training.losses import BCEDiceLoss, soft_dice_loss
from src.training.metrics import SegmentationMetrics
from src.training.train_baseline import deterministic_subset
from src.training.transforms import BaselineTransform
from src.training.weights import rle_area


def test_dice_loss_prefers_correct_logits():
    targets = torch.zeros(1, 4, 4, 4)
    targets[:, 1, 1:3, 1:3] = 1
    correct = torch.where(targets.bool(), torch.tensor(10.0), torch.tensor(-10.0))
    wrong = -correct
    assert soft_dice_loss(correct, targets) < soft_dice_loss(wrong, targets)
    assert BCEDiceLoss()(correct, targets) < BCEDiceLoss()(wrong, targets)


def test_weighted_bce_dice_accepts_channel_weights():
    targets = torch.zeros(1, 4, 4, 4)
    targets[:, 1, 1:3, 1:3] = 1
    logits = torch.zeros_like(targets)
    loss = BCEDiceLoss(positive_weights=[1.0, 10.0, 1.0, 1.0])(logits, targets)
    assert torch.isfinite(loss)


def test_rle_area_sums_run_lengths():
    assert rle_area("1 3 10 4") == 7
    assert rle_area("") == 0


def test_metrics_report_perfect_prediction():
    targets = torch.zeros(1, 4, 4, 4)
    targets[:, :, 1:3, 1:3] = 1
    logits = torch.where(targets.bool(), torch.tensor(10.0), torch.tensor(-10.0))
    metrics = SegmentationMetrics()
    metrics.update(logits, targets)
    result = metrics.compute()
    assert result["macro_dice"] == 1.0
    assert result["macro_precision"] == 1.0
    assert result["macro_recall"] == 1.0
    assert result["macro_iou"] == 1.0
    assert result["macro_pixel_accuracy"] == 1.0
    assert result["macro_specificity"] == 1.0
    assert result["minority_recall"] == 1.0


def test_baseline_transform_resizes_image_and_mask_together():
    image = torch.rand(3, 16, 40)
    mask = torch.zeros(4, 16, 40)
    mask[1, 4:8, 10:20] = 1

    resized_image, resized_mask = BaselineTransform(
        training=False, image_height=8, image_width=20
    )(image, mask)

    assert resized_image.shape == (3, 8, 20)
    assert resized_mask.shape == (4, 8, 20)
    assert set(torch.unique(resized_mask).tolist()) <= {0.0, 1.0}


def test_deterministic_subset_is_repeatable_and_bounded():
    dataset = list(range(20))
    first = deterministic_subset(dataset, maximum=5, seed=42)
    second = deterministic_subset(dataset, maximum=5, seed=42)

    assert len(first) == 5
    assert first.indices == second.indices
    assert deterministic_subset(dataset, maximum=20, seed=42) is dataset
