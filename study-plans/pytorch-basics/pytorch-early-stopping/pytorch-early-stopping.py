import torch
import torch.nn as nn

def train_with_early_stopping(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    max_epochs: int,
    patience: int
) -> dict:
    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    patience_cnt = 0

    for i in range(1, max_epochs + 1):
        # Training pass
        model.train()
        total_train_loss = 0.0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        train_losses.append(total_train_loss / len(train_loader))

        # Validation pass
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                total_val_loss += loss.item()
        val_losses.append(total_val_loss / len(val_loader))
    
        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt == patience:
                return {
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                    "stopped_epoch": i,
                }

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "stopped_epoch": max_epochs,
    }