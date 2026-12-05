import torch
import torch.nn as nn

def manual_train_step(model: nn.Module, X: torch.Tensor, y: torch.Tensor, criterion: nn.Module, lr: float) -> float:
    pred = model(X)
    loss = criterion(pred, y)
    loss.backward()

    with torch.no_grad():
        for param in model.parameters():
            param -= lr * param.grad

    model.zero_grad()

    return loss.item()