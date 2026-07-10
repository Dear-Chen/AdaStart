from typing import Tuple, Sequence, Dict, Union, Optional, Callable
import numpy as np

import torch
import torch.nn as nn
import torchvision

import model.vision.r3m as r3m


def remove_r3m_language_head_and_module_start(state_dict):
    keys = state_dict.keys()
    ## Hardcodes to remove the language head
    ## Assumes downstream use is as visual representation
    for key in list(keys):
        if ("lang_enc" in key) or ("lang_rew" in key):
            del state_dict[key]
            continue
        new_key = key.replace("module.", "")  # 替换掉 module.
        state_dict[new_key] = state_dict[key]
        del state_dict[key]
    return state_dict


def get_r3m(model_name):
    """
    name: resnet18, resnet34, resnet50
    """
    if model_name == 'resnet50':
        r3m_dict = torch.load("/home/Chen/.cache/mymodel/r3m/resnet50.pt", map_location='cpu')
        r3m_model = r3m.R3M(size=50)
    elif model_name == 'resnet34':
        r3m_dict = torch.load("/home/Chen/.cache/mymodel/r3m/resnet34.pt", map_location='cpu')
        r3m_model = r3m.R3M(size=34)
    elif model_name == 'resnet18':
        r3m_dict = torch.load("/home/Chen/.cache/mymodel/r3m/resnet18.pt", map_location='cpu')
        r3m_model = r3m.R3M(size=18)
    else:
        raise NotImplementedError

    r3m_dict = remove_r3m_language_head_and_module_start(r3m_dict['r3m'])
    r3m_model.load_state_dict(r3m_dict)
    return r3m_model


def get_resnet(name: str, weights=None, **kwargs) -> nn.Module:
    """
        name: resnet18, resnet34, resnet50
        weights: "IMAGENET1K_V1", None
    """

    # Use standard ResNet implementation from torchvision
    net_init_func = getattr(torchvision.models, name)
    resnet = net_init_func(weights=weights, **kwargs)

    # remove the final fully connected layer
    # for resnet18, the output dim should be 512
    resnet.fc = nn.Identity()

    return resnet


def replace_submodules(
        root_module: nn.Module,
        predicate: Callable[[nn.Module], bool],
        func: Callable[[nn.Module], nn.Module]
) -> nn.Module:
    """
    Replace all submodules selected by the predicate with the output of func.

    predicate: Return true if the module is to be replaced.
    func: Return new module to use.
    """

    # 若是需要被替换的目标模块，则调用相应函数(`func`)替换它
    if predicate(root_module):
        return func(root_module)

    bn_list = [
        name.split('.') for name, module \
        in root_module.named_modules() if predicate(module)
    ]
    for *prefix, name in bn_list:
        parent = root_module
        if len(prefix):
            parent = root_module.get_submodule('.'.join(prefix))

        if isinstance(parent, nn.Sequential):
            module = parent[int(name)]
            parent[int(name)] = func(module)
        else:
            module = getattr(parent, name)
            setattr(parent, name, func(module))

    # verify that all modules are replaced
    bn_list = [
        name.split('.') for name, module \
        in root_module.named_modules() if predicate(module)
    ]
    assert not bn_list

    return root_module


def replace_bn_with_gn(
        root_module: nn.Module,
        features_per_group: int = 16
) -> nn.Module:
    """
    Relace all BatchNorm layers with GroupNorm.
    """

    replace_submodules(
        root_module,
        lambda x: isinstance(x, nn.BatchNorm2d),
        lambda x: nn.GroupNorm(
            x.num_features // features_per_group,
            x.num_features
        )
    )

    return root_module


class SpatialSoftmax(nn.Module):
    """
    Spatial Soft Argmax operation described in "Deep Spatial Autoencoders for Visuomotor Learning" by Finn et al.
    (https://arxiv.org/pdf/1509.06113). A minimal port of the robomimic implementation.

    At a high level, this takes 2D feature maps (from a convnet/ViT) and returns the "center of mass"
    of activations of each channel, i.e., keypoints in the image space for the policy to focus on.

    Example: take feature maps of size (512x10x12). We generate a grid of normalized coordinates (10x12x2):
    -----------------------------------------------------
    | (-1., -1.)   | (-0.82, -1.)   | ... | (1., -1.)   |
    | (-1., -0.78) | (-0.82, -0.78) | ... | (1., -0.78) |
    | ...          | ...            | ... | ...         |
    | (-1., 1.)    | (-0.82, 1.)    | ... | (1., 1.)    |
    -----------------------------------------------------
    This is achieved by applying channel-wise softmax over the activations (512x120) and computing the dot
    product with the coordinates (120x2) to get expected points of maximal activation (512x2).

    The example above results in 512 keypoints (corresponding to the 512 input channels). We can optionally
    provide num_kp != None to control the number of keypoints. This is achieved by a first applying a learnable
    linear mapping (in_channels, H, W) -> (num_kp, H, W).
    """

    def __init__(self, input_shape, num_keypoints=None):
        """
        Args:
            input_shape (tuple): (C, H, W) input feature map shape.
            num_keypoints (int): number of keypoints in output.
              If None, output will have the same number of channels as input.
        """

        super().__init__()

        self.in_c, self.in_h, self.in_w = input_shape
        if num_keypoints is not None:
            self.out_c = num_keypoints
            self.net = nn.Conv2d(self.in_c, self.out_c, 1)
        else:
            self.out_c = self.in_c
            self.net = None

        # we could use torch.linspace directly but that seems to
        # behave slightly differently than numpy and
        # causes a small degradation in pc_success of pre-trained models.
        pos_x, pos_y = np.meshgrid(
            np.linspace(-1., 1., self.in_w),
            np.linspace(-1., 1., self.in_h)
        )

        shape = (self.in_h * self.in_w, 1)
        pos_x, pos_y = pos_x.reshape(shape), pos_y.reshape(shape)
        pos_x, pos_y = torch.from_numpy(pos_x).float(), torch.from_numpy(pos_y).float()
        # (in_h*in_w, 2)
        pos_grid = torch.cat([pos_x, pos_y], dim=1)
        # register as buffer so it's moved to the correct device.
        self.register_buffer('pos_grid', pos_grid)

    def forward(self, feat):
        """
        Args:
            feat: (B, C, H, W) input feature maps.
        Returns:
            (B, K, 2) image-space coordinates of keypoints.
        """

        if self.net is not None:
            feat = self.net(feat)

        feat = feat.reshape(-1, self.in_h * self.in_w)
        # 2d softmax normalization
        attn = nn.functional.softmax(feat, dim=-1)
        feat = attn @ self.pos_grid
        feat = feat.reshape(-1, self.out_c, 2)

        return feat


class VisionRGBEncoder(nn.Module):
    def __init__(
            self,
            input_size_h: int = 96,
            input_size_w: int = 96,
            backbone: str = 'resnet18',
            backbone_out_channels: int = 512,
            spatial_softmax_num_keypoints: int = 32
    ):
        super().__init__()

        self.backbone = get_resnet(backbone, weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        # Note: This assumes that the layer4 feature map is children()[-3]
        # 将全局平均池化和最后的全连接层都丢掉了
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
        # IMPORTANT!
        # replace all BatchNorm with GroupNorm to work with EMA
        # performance will tank if you forget to do this!
        self.backbone = replace_bn_with_gn(self.backbone)

        backbone_out_size_h = input_size_h // 32 if input_size_h % 32 == 0 else input_size_h // 32 + 1
        backbone_out_size_w = input_size_w // 32 if input_size_w % 32 == 0 else input_size_w // 32 + 1
        # 使用 spatial softmax 作为新的池化层
        self.pool = SpatialSoftmax(
            input_shape=(backbone_out_channels, backbone_out_size_h, backbone_out_size_w),
            num_keypoints=spatial_softmax_num_keypoints
        )

        out_dim = spatial_softmax_num_keypoints * 2
        self.out = nn.Linear(out_dim, out_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        # (B,K,2)
        x = self.backbone(x)
        x = self.pool(x)
        x = x.flatten(start_dim=1)
        x = self.relu(self.out(x))

        return x
