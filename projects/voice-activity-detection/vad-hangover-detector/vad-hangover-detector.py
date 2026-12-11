import torch


def threshold_with_hangover(energy_db: torch.Tensor, threshold_db: float, hangover: int) -> torch.Tensor:
    """
    Returns a bool tensor: True for frames above the threshold and for the hangover frames after them.
    """
    decisions = torch.zeros(len(energy_db), dtype=torch.bool)
    elapsed_time = None

    for t in range(len(energy_db)):
        if energy_db[t] > threshold_db:
            elapsed_time = 0
        elif elapsed_time is not None:
            elapsed_time += 1
        decisions[t] = elapsed_time is not None and elapsed_time <= hangover

    return decisions