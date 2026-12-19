import torch

DATASET_ROOT = r"C:\Users\Salah\Downloads\VOCtrainval_03-May-2010\VOCdevkit\VOC2010"

NUM_CLASSES = 21

BATCH_SIZE = 5
NUM_EPOCHS = 10

LEARNING_RATE = 0.005
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0009

DEVICE = torch.device("cuda")