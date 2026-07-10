import torch.nn as nn

import model.common.qwen3 as qwen3
import model.vision.visual_encoder as visual_encoder
import model.vision.dino_encoder as dino_encoder


def create_vision_model(conf):
    """
    load vision model
    Example:
        load_vision_model(conf.image)
    Return:
        vision_encoder
        vision_feature_dim
    """
    if conf.image_encoder == 'dinov2':
        vision_encoder = dino_encoder.get_dinov2_encoder(model_name='dinov2_vits14')
        vision_feature_dim = 384

    elif conf.image_encoder == 'resnet_base':
        import torchvision
        vision_encoder = visual_encoder.get_resnet('resnet18',
                                                   weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        vision_encoder = visual_encoder.replace_bn_with_gn(vision_encoder)
        vision_feature_dim = 512

    elif conf.image_encoder == 'resnet_sf':
        if conf.dataset_name == 'pusht':
            input_size_h = 84  # 96
            input_size_w = 84  # 96
        elif conf.dataset_name == 'robomimic':
            input_size_h = 76
            input_size_w = 76
            if conf.task_name == 'tool_hang':
                input_size_h = 216
                input_size_w = 216
        elif conf.dataset_name == 'libero':
            input_size_h = 116
            input_size_w = 116
        else:
            raise NotImplementedError
        vision_encoder = visual_encoder.VisionRGBEncoder(input_size_h=input_size_h, input_size_w=input_size_w)
        vision_feature_dim = vision_encoder.out.out_features

    elif conf.image_encoder == 'r3m':
        vision_encoder = visual_encoder.get_r3m(model_name='resnet18')
        vision_feature_dim = 512

    else:
        raise NotImplementedError

    # conf.mlp.hidden_size = vision_feature_dim
    # conf.mlp.intermediate_size = vision_feature_dim*4
    # conf.mlp.output_size = vision_feature_dim
    # output_head = qwen3.Qwen3MLPLayer(conf.mlp)
    # vision_encoder = nn.Sequential(vision_encoder, output_head)

    print('image encoder: ', conf.image_encoder)
    return vision_encoder, vision_feature_dim
