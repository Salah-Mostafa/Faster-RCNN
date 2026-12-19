import torch
from torchmetrics.detection import MeanAveragePrecision


def calculate_iou(boxes1, boxes2):
    """
    Calculate pairwise IoU between two sets of bounding boxes.

    boxes1: Tensor [N, 4]
    boxes2: Tensor [M, 4]

    Returns:
        IoU matrix [N, M]
    """

    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros(
            (boxes1.shape[0], boxes2.shape[0]),
            device=boxes1.device
        )

    area1 = (
        (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) *
        (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    )

    area2 = (
        (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) *
        (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    )

    top_left = torch.maximum(
        boxes1[:, None, :2],
        boxes2[None, :, :2]
    )

    bottom_right = torch.minimum(
        boxes1[:, None, 2:],
        boxes2[None, :, 2:]
    )

    intersection_wh = (bottom_right - top_left).clamp(min=0)

    intersection = (
        intersection_wh[:, :, 0] *
        intersection_wh[:, :, 1]
    )

    union = area1[:, None] + area2[None, :] - intersection

    return intersection / union.clamp(min=1e-7)


class DetectionMetrics:

    def __init__(self):

        self.metric = MeanAveragePrecision(
            box_format="xyxy",
            iou_type="bbox",
            iou_thresholds=[
                0.50, 0.55, 0.60, 0.65, 0.70,
                0.75, 0.80, 0.85, 0.90, 0.95
            ],
            class_metrics=True
        )

    def update(self, predictions, targets):

        preds = []
        ground_truths = []

        for prediction, target in zip(predictions, targets):

            preds.append({
                "boxes": prediction["boxes"].detach().cpu(),
                "scores": prediction["scores"].detach().cpu(),
                "labels": prediction["labels"].detach().cpu()
            })

            ground_truths.append({
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu()
            })

        self.metric.update(preds, ground_truths)

    def compute(self):

        results = self.metric.compute()

        return {
            key: value.detach().cpu()
            if isinstance(value, torch.Tensor)
            else value
            for key, value in results.items()
        }

    def reset(self):

        self.metric.reset()
