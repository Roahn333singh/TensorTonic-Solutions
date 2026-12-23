import torch


def frame_energy_db(waveform: torch.Tensor, frame_length: int, hop_length: int) -> torch.Tensor:
    """
    Returns the energy of every full frame in decibels, as a float32 tensor of shape (num_frames,).
    """
    step=hop_length
    output=[]
    for i in range(0,len(waveform),step):
        if i+frame_length>len(waveform):
            break
        arr=waveform[i:i+frame_length]
        output.append(10*torch.log10((sum([j**2 for j in arr])/frame_length)+10**-10))
    return torch.tensor(output)
