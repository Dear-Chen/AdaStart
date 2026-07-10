import os
import torch


def get_dinov2_encoder(model_name='dinov2_vits14'):
    """
    parameter:
        model_name:
            dinov2_vits14
            dinov2_vitb14
            dinov2_vitl14
            dinov2_vitg14
    """
    if os.path.isdir('/home/Chen/.cache/torch/hub/facebookresearch_dinov2_main'):
        head_dinov2_vits14 = torch.hub.load('/home/Chen/.cache/torch/hub/facebookresearch_dinov2_main',
                                            model=model_name,
                                            source='local')
    else:
        head_dinov2_vits14 = torch.hub.load('facebookresearch/dinov2', model_name)

    return head_dinov2_vits14
