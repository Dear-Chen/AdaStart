import torch
import torch.nn as nn
import torch.nn.functional as F

import model.common.energy as energy


class SimpleRegressionHead(nn.Module):
    """
    简单的确定性回归头。
    不使用 EnergyMLP 的噪声采样机制，直接用 L1/L2 loss 训练。
    """

    def __init__(self, token_dim, output_dim, hidden_dim=None):
        super(SimpleRegressionHead, self).__init__()
        if hidden_dim is None:
            hidden_dim = token_dim
        self.head = nn.Sequential(
            nn.LayerNorm(token_dim, elementwise_affine=False),
            nn.Linear(token_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.head(x)


class StateEncoderActionHead(nn.Module):
    def __init__(self,
                 camera_dim,
                 camera_number,
                 hidden_dim,
                 prop_dim,
                 action_dim,
                 obs_horizon,
                 pred_horizon,
                 model_type,
                 dropout=0.2,
                 num_layers=4,
                 nhead=8,
                 dim_feedforward=None,
                 layer_norm_eps=1e-5,
                 norm_first=True,
                 prop_loss_type='l1',
                 prop_use_energy=False,
                 action_loss_type='l1',
                 action_use_energy=True,
                 energy_noise_dim=64,
                 energy_depth=3,
                 energy_expand=2):
        super(StateEncoderActionHead, self).__init__()

        self.camera_dim = camera_dim
        self.camera_number = camera_number
        self.hidden_dim = hidden_dim
        self.prop_dim = prop_dim
        self.action_dim = action_dim
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon

        self.model_type = model_type
        assert model_type in ['trans', 'mlp']

        self.dropout = dropout
        self.num_layers = num_layers

        # 记录两个头的 loss 配置
        self.prop_loss_type = prop_loss_type.lower()
        self.prop_use_energy = prop_use_energy
        self.action_loss_type = action_loss_type.lower()
        self.action_use_energy = action_use_energy

        assert self.prop_loss_type in ['l1', 'l2']
        assert self.action_loss_type in ['l1', 'l2']

        if model_type == 'trans':
            self.camera_token_len = self.camera_number * self.obs_horizon

            self.prop_token_len = self.obs_horizon
            self.action_token_len = self.pred_horizon

            self.qformer_token_len = self.prop_token_len + self.action_token_len
            self.token_len = self.camera_token_len + self.prop_token_len + self.action_token_len

            self.input_camera_proj = nn.Linear(self.camera_dim, self.hidden_dim)

            # 状态头
            if self.prop_use_energy:
                self.output_prop_proj = energy.EnergyMLP(token_dim=self.hidden_dim,
                                                         output_dim=self.prop_dim,
                                                         noise_dim=energy_noise_dim,
                                                         depth=energy_depth,
                                                         expand=energy_expand)
            else:
                self.output_prop_proj = SimpleRegressionHead(token_dim=self.hidden_dim, output_dim=self.prop_dim)

            # 动作头
            if self.action_use_energy:
                self.output_action_proj = energy.EnergyMLP(token_dim=self.hidden_dim,
                                                           output_dim=self.action_dim,
                                                           noise_dim=energy_noise_dim,
                                                           depth=energy_depth,
                                                           expand=energy_expand)
            else:
                self.output_action_proj = SimpleRegressionHead(token_dim=self.hidden_dim, output_dim=self.action_dim)

            if dim_feedforward is None:
                dim_feedforward = self.hidden_dim * 4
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

            self.encoder_emb = nn.Embedding(self.token_len, self.hidden_dim)
        elif model_type == 'mlp':
            self.prop_len = self.prop_dim * self.obs_horizon
            self.action_len = self.action_dim * self.pred_horizon

            self.linear = nn.Linear(self.camera_dim * self.camera_number * self.obs_horizon, self.hidden_dim)

            # 状态头
            if self.prop_use_energy:
                self.prop_mlp = energy.EnergyMLP(token_dim=self.hidden_dim,
                                                 output_dim=self.prop_len,
                                                 noise_dim=energy_noise_dim,
                                                 depth=energy_depth,
                                                 expand=energy_expand)
            else:
                self.prop_mlp = SimpleRegressionHead(token_dim=self.hidden_dim, output_dim=self.prop_len)

            # 动作头
            if self.action_use_energy:
                self.action_mlp = energy.EnergyMLP(token_dim=self.hidden_dim,
                                                   output_dim=self.action_len,
                                                   noise_dim=energy_noise_dim,
                                                   depth=energy_depth,
                                                   expand=energy_expand)
            else:
                self.action_mlp = SimpleRegressionHead(token_dim=self.hidden_dim, output_dim=self.action_len)
        else:
            raise NotImplementedError

    def forward(self,
                image_features: torch.Tensor,
                prop=None,
                action=None):
        """
        image_features: image feature,      B,To,Num,dim
        prop: state ground true,            B,To,dim
        action: action ground true,         B,Tp,dim
        return_loss:
            Ture: return loss
            False: return (predict_action, predict_prop)
        """
        B, To, Num, dim = image_features.shape

        if action is None or prop is None:
            return_loss = False
        else:
            return_loss = True

        if self.model_type == 'trans':
            image_features = image_features.view(B, -1, dim)
            image_features = self.input_camera_proj(image_features)  # B, *, dim
            zero_data = torch.zeros(B, self.qformer_token_len, self.hidden_dim, device=image_features.device,
                                    dtype=image_features.dtype)

            trans_input = torch.cat([image_features, zero_data], dim=1)
            trans_input = trans_input + self.encoder_emb.weight

            trans_output = self.encoder_transformer_model(src=trans_input)

            trans_prop_output = trans_output[:, self.camera_token_len: -self.action_token_len, :]
            trans_action_output = trans_output[:, -self.action_token_len:, :]

            if return_loss:
                if self.prop_use_energy:
                    prop_pred1, prop_pred2 = self.output_prop_proj(trans_prop_output, sample_twice=True)
                    prop_loss = self.calc_energy_loss(prop_pred1, prop_pred2, prop, self.prop_loss_type)
                else:
                    prop_pred = self.output_prop_proj(trans_prop_output)
                    prop_loss = self.calc_regression_loss(prop_pred, prop, self.prop_loss_type)

                if self.action_use_energy:
                    action_pred1, action_pred2 = self.output_action_proj(trans_action_output, sample_twice=True)
                    action_loss = self.calc_energy_loss(action_pred1, action_pred2, action, self.action_loss_type)
                else:
                    action_pred = self.output_action_proj(trans_action_output)
                    action_loss = self.calc_regression_loss(action_pred, action, self.action_loss_type)

                return prop_loss + action_loss
            else:
                prop_output = self.output_prop_proj(trans_prop_output, sample_twice=False) \
                    if self.prop_use_energy else self.output_prop_proj(trans_prop_output)
                action_output = self.output_action_proj(trans_action_output, sample_twice=False) \
                    if self.action_use_energy else self.output_action_proj(trans_action_output)
                return prop_output, action_output

        else:
            x = image_features.flatten(start_dim=1)
            x = x.unsqueeze(1)
            x = self.linear(x)

            if return_loss:
                if self.prop_use_energy:
                    prop_pred1, prop_pred2 = self.prop_mlp(x, sample_twice=True)
                    prop_pred1 = prop_pred1.squeeze(1)
                    prop_pred2 = prop_pred2.squeeze(1)
                    prop_loss = self.calc_energy_loss(prop_pred1, prop_pred2, prop.view(B, -1), self.prop_loss_type)
                else:
                    prop_pred = self.prop_mlp(x).squeeze(1)
                    prop_loss = self.calc_regression_loss(prop_pred, prop.view(B, -1), self.prop_loss_type)

                if self.action_use_energy:
                    action_pred1, action_pred2 = self.action_mlp(x, sample_twice=True)
                    action_pred1 = action_pred1.squeeze(1)
                    action_pred2 = action_pred2.squeeze(1)
                    action_loss = self.calc_energy_loss(action_pred1, action_pred2, action.view(B, -1),
                                                        self.action_loss_type)
                else:
                    action_pred = self.action_mlp(x).squeeze(1)
                    action_loss = self.calc_regression_loss(action_pred, action.view(B, -1), self.action_loss_type)

                return prop_loss + action_loss
            else:
                prop = self.prop_mlp(x, sample_twice=False).squeeze(1) \
                    if self.prop_use_energy else self.prop_mlp(x).squeeze(1)
                action = self.action_mlp(x, sample_twice=False).squeeze(1) \
                    if self.action_use_energy else self.action_mlp(x).squeeze(1)
                return prop.view(B, self.obs_horizon, self.prop_dim), action.view(B, self.pred_horizon, self.action_dim)

    @staticmethod
    def norm_loss(pred, gt, loss_type):
        """选择 L1 或 L2 损失。"""
        if loss_type == 'l1':
            return F.l1_loss(pred, gt)
        elif loss_type == 'l2':
            return F.mse_loss(pred, gt)
        else:
            raise NotImplementedError(f"Unsupported loss_type: {loss_type}")

    def calc_regression_loss(self, pred, gt, loss_type):
        """普通回归损失（非能量机制）。"""
        return self.norm_loss(pred, gt, loss_type)

    def calc_energy_loss(self, pred1, pred2, gt, loss_type):
        """
        能量机制损失：使用指定的 L1/L2 范数。
        pred1, pred2: 两次独立噪声采样得到的预测
        gt: ground truth
        """
        loss = self.norm_loss(pred1, gt, loss_type) \
               + self.norm_loss(pred2, gt, loss_type) \
               - self.norm_loss(pred1, pred2, loss_type)
        return loss


def create_state_action_head(conf):
    """
    create image encoder head
    output shape: B, outpu_dim
    """

    state_encoder_head = StateEncoderActionHead(camera_dim=conf.input_dim,
                                                camera_number=1,
                                                hidden_dim=conf.hidden_dim,
                                                prop_dim=conf.prop_dim,
                                                action_dim=conf.action_dim,
                                                obs_horizon=conf.obs_horizon,
                                                pred_horizon=conf.pred_horizon,
                                                model_type=conf.model_type,
                                                dropout=conf.dropout,
                                                num_layers=conf.num_layers,
                                                nhead=conf.nhead,
                                                dim_feedforward=conf.dim_feedforward,
                                                layer_norm_eps=conf.layer_norm_eps,
                                                norm_first=conf.norm_first,
                                                prop_loss_type=conf.prop_loss_type,
                                                prop_use_energy=conf.prop_use_energy,
                                                action_loss_type=conf.action_loss_type,
                                                action_use_energy=conf.action_use_energy,
                                                energy_noise_dim=conf.energy_noise_dim,
                                                energy_depth=conf.energy_depth,
                                                energy_expand=conf.energy_expand)

    return state_encoder_head


if __name__ == "__main__":
    B = 2
    obs_horizon = 4
    pred_horizon = 16
    camera_dim = 256
    hidden_dim = 512
    prop_dim = 2
    action_dim = 2
    camera_number = 2
    # model_type = 'trans'
    model_type = 'mlp'

    state_encoder_head = StateEncoderActionHead(camera_dim=camera_dim,
                                                camera_number=camera_number,
                                                hidden_dim=hidden_dim,
                                                prop_dim=prop_dim,
                                                action_dim=action_dim,
                                                obs_horizon=obs_horizon,
                                                pred_horizon=pred_horizon,
                                                model_type=model_type,
                                                dropout=0.2,
                                                num_layers=4)

    image = torch.randn(B, obs_horizon, camera_number, camera_dim)
    prop = torch.randn(B, obs_horizon, prop_dim)
    action = torch.randn(B, pred_horizon, action_dim)

    loss = state_encoder_head(image_features=image, prop=prop, action=action)
    print(loss)
    prop_hat, action_hat = state_encoder_head(image_features=image)
    print(f'{prop_hat.shape = }')
    print(f'{action_hat.shape = }')
