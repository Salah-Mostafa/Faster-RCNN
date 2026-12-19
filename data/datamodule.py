from torch.utils.data import DataLoader
from data.datareader import train_valid_sets
from configs.config import BATCH_SIZE

def collate_fn(batch):
    return tuple(zip(*batch))

def dataLoaders():
    train_dataset, valid_dataset = train_valid_sets()
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    return train_loader, valid_loader