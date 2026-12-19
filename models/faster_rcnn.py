import torch, torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from configs.config import NUM_CLASSES, LEARNING_RATE, MOMENTUM, WEIGHT_DECAY, DEVICE

# Initialize the Faster R-CNN model with a ResNet-50 backbone and FPN (Feature Pyramid Network)
weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn(weights=weights)

in_features = model.roi_heads.box_predictor.cls_score.in_features

# Replacing the pre-trained head (predictor) with a new one for our dataset
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)

# Assign the model to the specified accelerator device (CPU or GPU)
model.to(DEVICE)
    
# Starting with Stochastic Gradient Descent (SGD) optimizer
optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)

