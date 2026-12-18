import torch

def train_discriminator_step(
    real_data: torch.Tensor,
    fake_data: torch.Tensor,
    D_W: torch.Tensor,
    learning_rate: float,
) -> dict:
    """
    Returns new_discriminator_weights with shape (D, 1) and the dtype of D_W, and discriminator_loss computed before the update as a 0-dimensional tensor with the dtype of D_W or a Python float.
    """
    batch_size=len(real_data)
    p_real=torch.sigmoid(real_data@D_W)
    p_fake=torch.sigmoid(fake_data@D_W)
    
    Ld=(-1/batch_size) * sum(torch.log(p_real) + torch.log(1-p_fake))

    WLd=((real_data.T)@(p_real-1)+(fake_data.T)@p_fake)/batch_size

    updated_w= D_W-learning_rate*(WLd)

    return {"new_discriminator_weights":updated_w,"discriminator_loss":Ld[-1]}
    
