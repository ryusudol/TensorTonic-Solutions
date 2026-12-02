import torch

def create_tensor(method: str, shape: list, value: float = 0.0) -> torch.Tensor:
    if method == "zeros":
        return torch.zeros(shape, dtype=torch.float32)
    if method == "ones":
        return torch.ones(shape, dtype=torch.float32)
    if method == "full":
        return torch.full(shape, value, dtype=torch.float32)