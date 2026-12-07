import torch
from torch.utils.data import Dataset

class CSVDataset(Dataset):
    def __init__(self, data: list, label_col: int):
        data = torch.tensor(data, dtype=torch.float32)
        self.labels = data[:, label_col].unsqueeze(1)
        self.features = data[:, [i for i in range(data.shape[1]) if i != label_col]]

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]