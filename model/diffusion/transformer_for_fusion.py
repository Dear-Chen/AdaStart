import torch
import torch.nn as nn


class TransformerForFusion(nn.Module):
    """
    用来合并图像特征和状态特征的
    image_feature: (B, T, number, image_dim)
    prop: (B, T, prpo_dim)
    output: (B, hidden_dim) 返回最后一个维度的结果
    """

    def __init__(self,
                 hidden_dim: int,
                 prop_dim: int,
                 obs_horizon: int,
                 camera_number: int,
                 dropout=0.2,
                 num_layers=4,
                 nhead=8,
                 dim_feedforward=None,
                 layer_norm_eps=1e-5,
                 norm_first=True,
                 ) -> None:
        super().__init__()

        self.hidden_dim = hidden_dim
        self.prop_dim = prop_dim
        self.obs_horizon = obs_horizon
        self.camera_number = camera_number

        self.dropout = dropout
        self.num_layers = num_layers

        if dim_feedforward is None:
            dim_feedforward = self.hidden_dim * 4

        self.token_len = self.obs_horizon * (1 + self.camera_number) + 1

        self.prop_proj = nn.Linear(self.prop_dim, self.hidden_dim)
        self.encoder_emb = nn.Embedding(self.token_len, self.hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(d_model=self.hidden_dim,
                                                   nhead=nhead,
                                                   dim_feedforward=dim_feedforward,
                                                   dropout=self.dropout,
                                                   batch_first=True,
                                                   layer_norm_eps=layer_norm_eps,
                                                   norm_first=norm_first)
        self.encoder_transformer_model = nn.TransformerEncoder(encoder_layer=encoder_layer,
                                                               num_layers=self.num_layers,
                                                               enable_nested_tensor=False)

    def forward(self, image_features, prop):
        """
        image_features: (B, T, number, image_dim)
        prop: (B, T, prpo_dim)
        output: (B, hidden_dim) 返回最后一个维度的结果
        """
        B, T, C, dim = image_features.shape
        image_features = image_features.view(B, -1, dim)
        prop = self.prop_proj(prop)

        zero_data = torch.zeros(B, 1, dim, device=image_features.device, dtype=image_features.dtype)
        trans_input = torch.cat([image_features, prop, zero_data], dim=1)
        trans_input = trans_input + self.encoder_emb.weight

        trans_output = self.encoder_transformer_model(src=trans_input)

        return trans_output[:, -1, :]


if __name__ == "__main__":
    B = 2
    obs_horizon = 4
    camera_dim = 512
    prop_dim = 2
    camera_number = 2

    model = TransformerForFusion(hidden_dim=camera_dim,
                                 prop_dim=prop_dim,
                                 obs_horizon=obs_horizon,
                                 camera_number=camera_number, )
    image = torch.randn(B, obs_horizon, camera_number, camera_dim)
    prop = torch.randn(B, obs_horizon, prop_dim)

    output = model(image_features=image,
                   prop=prop)
    # b, camera_dim
    print(output.shape)
