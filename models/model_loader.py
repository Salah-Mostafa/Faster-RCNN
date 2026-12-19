import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from configs.config import DEVICE, NUM_CLASSES


def faster_rcnn():
    
    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features, NUM_CLASSES
    )
    
    model.to(DEVICE)
    
    checkpoint = torch.load(
        "models/faster_rcnn_model.pth",
        map_location = DEVICE,
        weights_only = True
    )
    
    model.load_state_dict(checkpoint["model_state_dict"])
    return model













