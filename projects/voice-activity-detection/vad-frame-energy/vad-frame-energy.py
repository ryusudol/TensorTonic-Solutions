import torch


def frame_energy_db(waveform: torch.Tensor, frame_length: int, hop_length: int) -> torch.Tensor:
    """
    Returns the energy of every full frame in decibels, as a float32 tensor of shape (num_frames,).
    """
    if len(waveform) < frame_length:
        return torch.zeros(0, dtype=torch.float32)
    frames = waveform.unfold(0, frame_length, hop_length)
    return 10 * torch.log10(frames.pow(2).mean(dim=1) + 1e-10)