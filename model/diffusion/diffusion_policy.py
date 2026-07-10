import torch
import torch.nn as nn
import numpy as np
from model.vision.vision import create_vision_model

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.optimization import get_scheduler

from model.diffusion.conditional_unet1d import ConditionalUnet1D
from model.diffusion.transformer_for_diffusion import TransformerForDiffusion
from model.diffusion.align_encoder import StateEncoderActionHead
from model.diffusion.transformer_for_fusion import TransformerForFusion


def create_noise_pred_network(conf, **kwargs):
    """
    Create noise prediction network
    Parameters:
        conf: config
        kwargs:
            camera_dim (require)
            camera_num (not required)
    """
    camera_dim = kwargs['camera_dim']
    camera_num = kwargs['camera_num']

    # obs_dim = visual_dim + conf.prop_dim
    obs_dim = camera_dim

    if conf.noise_model == 'unet':
        unet = conf.unet
        noise_pred_net = ConditionalUnet1D(input_dim=conf.action_dim,
                                           global_cond_dim=obs_dim,
                                           diffusion_step_embed_dim=conf.emb_dim,
                                           down_dims=unet.down_dims,
                                           kernel_size=unet.kernel_size,
                                           n_groups=unet.n_groups,
                                           cond_predict_scale=unet.cond_predict_scale)
    elif conf.noise_model == 'transformer':
        # 这个版本的还没修改，先别用
        trans = conf.transformer
        noise_pred_net = TransformerForDiffusion(input_dim=conf.action_dim,
                                                 output_dim=conf.action_dim,
                                                 horizon=conf.pred_horizon,
                                                 n_obs_steps=conf.obs_horizon,
                                                 cond_dim=obs_dim,
                                                 n_layer=trans.n_layer,
                                                 n_head=trans.n_head,
                                                 n_cond_layers=trans.n_cond_layers,
                                                 n_emb=conf.emb_dim,
                                                 p_drop_emb=trans.p_drop_emb,
                                                 p_drop_attn=trans.p_drop_attn,
                                                 causal_attn=trans.causal_attn,
                                                 time_as_cond=trans.time_as_cond,
                                                 obs_as_cond=trans.obs_as_cond)
    else:
        raise NotImplementedError

    print(f"noise model: {conf.noise_model}")
    return noise_pred_net


def create_fusion_network(conf, **kwargs):
    """
    Fusion image feature map +  state
    """
    camera_dim = kwargs['camera_dim']
    camera_num = kwargs['camera_num']

    fusion_conf = getattr(conf, 'fusion', None)
    fusion_model = TransformerForFusion(hidden_dim=camera_dim,
                                        prop_dim=conf.prop_dim,
                                        obs_horizon=conf.obs_horizon,
                                        camera_number=camera_num,
                                        dropout=getattr(fusion_conf, 'dropout', 0.2) if fusion_conf else 0.2,
                                        num_layers=getattr(fusion_conf, 'num_layers', 4) if fusion_conf else 4,
                                        nhead=getattr(fusion_conf, 'nhead', 8) if fusion_conf else 8,
                                        dim_feedforward=getattr(fusion_conf, 'dim_feedforward', None) if fusion_conf else None,
                                        layer_norm_eps=getattr(fusion_conf, 'layer_norm_eps', 1e-5) if fusion_conf else 1e-5,
                                        norm_first=getattr(fusion_conf, 'norm_first', True) if fusion_conf else True)

    return fusion_model


def create_state_action_head(conf, **kwargs):
    """
    create image encoder head
    camera_dim = kwargs['camera_dim']
    camera_num = kwargs['camera_num']
    """
    camera_dim = kwargs['camera_dim']
    camera_num = kwargs['camera_num']

    state_encoder_head = StateEncoderActionHead(camera_dim=camera_dim,
                                                camera_number=camera_num,
                                                hidden_dim=conf.hidden_dim,
                                                prop_dim=conf.prop_dim,
                                                action_dim=conf.action_dim,
                                                obs_horizon=conf.obs_horizon,
                                                pred_horizon=conf.pred_horizon,
                                                model_type=conf.model_type,
                                                dropout=conf.dropout,
                                                num_layers=conf.num_layers,
                                                nhead=getattr(conf, 'nhead', 8),
                                                dim_feedforward=getattr(conf, 'dim_feedforward', None),
                                                layer_norm_eps=getattr(conf, 'layer_norm_eps', 1e-5),
                                                norm_first=getattr(conf, 'norm_first', True),
                                                prop_loss_type=getattr(conf, 'prop_loss_type', 'l1'),
                                                prop_use_energy=getattr(conf, 'prop_use_energy', False),
                                                action_loss_type=getattr(conf, 'action_loss_type', 'l1'),
                                                action_use_energy=getattr(conf, 'action_use_energy', True),
                                                energy_noise_dim=getattr(conf, 'energy_noise_dim', 64),
                                                energy_depth=getattr(conf, 'energy_depth', 3),
                                                energy_expand=getattr(conf, 'energy_expand', 2))

    return state_encoder_head


def create_noise_scheduler(conf):
    if conf.name == "DDIM":
        noise_scheduler = DDIMScheduler(
            num_train_timesteps=conf.num_train_timesteps,
            # the choise of beta schedule has big impact on performance, we found squared cosine works the best
            beta_schedule='squaredcos_cap_v2',
            # clip output to [-1,1] to improve stability
            clip_sample=True,
            # our network predicts noise (instead of denoised action)
            prediction_type='epsilon')
        num_inference_steps = conf.num_inference_steps

    elif conf.name == "DDPM":
        noise_scheduler = DDPMScheduler(
            num_train_timesteps=conf.num_train_timesteps,
            beta_schedule='squaredcos_cap_v2',
            clip_sample=True,
            prediction_type='epsilon')
        num_inference_steps = conf.num_train_timesteps

    else:
        raise NotImplementedError
    noise_scheduler.set_timesteps(num_inference_steps=num_inference_steps)

    print(f"noise scheduler name: {conf.name}")
    print(f"noise scheduler train timesteps: {conf.num_train_timesteps}")
    print(f"noise scheduler inference steps: {num_inference_steps}")
    return noise_scheduler


def create_network(conf, train_dataloader_len=0, **kwargs):
    """
    create network
    Parameters:
        conf: config
        train_dataloader_len: train_dataloader_len
        kwargs:
            eval_only Default False
    """
    eval_only = kwargs.get('eval_only', False)

    action_dim = conf.action_dim

    # 视觉网络
    vision_encoder, camera_dim = create_vision_model(conf.image)

    camera_num = conf.dataset.camera_nums
    # 还需要考虑相机的数据，虽然这个值大部分的时候都是1
    noise_pred_net = create_noise_pred_network(conf.noise,
                                               camera_dim=camera_dim,
                                               camera_num=camera_num,
                                               action_dim=action_dim)
    noise_scheduler = create_noise_scheduler(conf.noise_scheduler)

    fusion_model = create_fusion_network(conf,
                                         camera_dim=camera_dim,
                                         camera_num=camera_num)

    # align
    state_action_head = create_state_action_head(conf.align_encoder,
                                                 camera_dim=camera_dim,
                                                 camera_num=camera_num)

    nets = nn.ModuleDict({
        'vision_encoder': vision_encoder,
        'noise_pred_net': noise_pred_net,
        'fusion_model': fusion_model,
        'state_action_head': state_action_head,
    })

    if eval_only:
        return {
            "nets": nets,
            "noise_scheduler": noise_scheduler,
        }

    assert train_dataloader_len > 0

    optimizer_conf = conf.optimizer
    if conf.noise_model == 'unet':
        optimizer = torch.optim.AdamW(params=nets.parameters(),
                                      lr=optimizer_conf.lr,
                                      weight_decay=optimizer_conf.weight_decay)
    elif conf.noise_model == 'transformer':
        # transformer的需要特殊处理
        optim_groups = noise_pred_net.get_optim_groups(weight_decay=optimizer_conf.weight_decay)
        optimizer = torch.optim.AdamW(optim_groups,
                                      lr=optimizer_conf.lr)
        optimizer.add_param_group({"params": vision_encoder.parameters(),
                                   "weight_decay": optimizer_conf.weight_decay})
    else:
        raise NotImplementedError

    lr_scheduler_conf = conf.lr_scheduler
    lr_scheduler = get_scheduler(name=lr_scheduler_conf.name,
                                 optimizer=optimizer,
                                 num_warmup_steps=lr_scheduler_conf.num_warmup_steps,
                                 num_training_steps=train_dataloader_len * conf.epochs)

    return {
        "nets": nets,
        "optimizer": optimizer,
        "lr_scheduler": lr_scheduler,
        "noise_scheduler": noise_scheduler,
    }


def train_network(nets, noise_scheduler, image, prop, action, conf, fixed_timestep=None):
    """
    train model
    Parameters:
        nets: model
        noise_scheduler: noise scheduler
        image: norm image, shape: b*To*camera_number*C*H*W
        prop: norm prop, shape: b*To*dim
        action: norm action, shape: b*Tp*dim
        noise_model_type: noise model type (unet, transformer)
        align_type
        align_params
    """
    noise_model_type = conf.noise_model
    batch_size, to, camera_number, C, H, W = image.shape

    # b*To*N*C*H*W -> B(b*To*N)*dim
    image_features = nets['vision_encoder'](image.flatten(end_dim=2))
    # B(b*To*N)*dim -> b*To*number*image_dim 这里面的image_dim，包含了同一个时刻，所有的图像
    image_features = image_features.reshape(*image.shape[:3], -1)

    # concatenate vision feature and low-dim obs
    obs_features = nets['fusion_model'](image_features=image_features, prop=prop)

    # sample noise to add to actions
    noise = torch.randn(action.shape, device=action.device)

    if noise_model_type == 'unet':
        # sample a diffusion iteration for each data point
        if fixed_timestep is None:
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (batch_size,), device=action.device, dtype=torch.long)
        else:
            timesteps = torch.full((batch_size,), fixed_timestep, device=action.device, dtype=torch.long)

        noisy_actions = noise_scheduler.add_noise(action, noise, timesteps)

        noise_pred = nets["noise_pred_net"](noisy_actions, timesteps, global_cond=obs_features)
    elif noise_model_type == 'transformer':
        raise NotImplementedError
        # sample a diffusion iteration for each data point
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                  (batch_size,), device=action.device).long()

        noisy_actions = noise_scheduler.add_noise(action, noise, timesteps)
        noise_pred = nets["noise_pred_net"](noisy_actions, timesteps, cond=obs_features)
    else:
        raise NotImplementedError

    dp_loss = nn.functional.mse_loss(noise_pred, noise)

    # align loss
    # align_loss = nets['state_action_head'](image_features=image_features.detach(), prop=prop, action=action)
    align_loss = nets['state_action_head'](image_features=image_features, prop=prop, action=action)

    return dp_loss, align_loss


def predict_action(nets, noise_scheduler, image, prop, pred_horizon, action_dim, conf, output_type=None, uncertainty_dict=None):
    """
    predict action
    Parameters:
        nets: model
        noise_scheduler: noise scheduler
        image: norm image, shape: b*To*camera_num*C*H*W
        prop: norm prop, shape: b*To*dim
        pred_horizon: predict a horizon = int, Tp
        action_dim: action dim = int, dim
        noise_model_type: noise model type (unet, transformer)
    Returns:
        naction: predicted action, shape: b*Tp*dim
    """
    noise_model_type = conf.noise_model
    output_type = output_type if output_type else conf.align_encoder.output_type
    num_train_timesteps = conf.noise_scheduler.num_train_timesteps

    with torch.no_grad():
        batch_size = image.shape[0]

        # b*To*N*C*H*W -> B(b*To*N)*dim
        image_features = nets['vision_encoder'](image.flatten(end_dim=2))
        # B(b*To*N)*dim -> b*To*number*image_dim 这里面的image_dim，包含了同一个时刻，所有的图像
        image_features = image_features.reshape(*image.shape[:3], -1)

        # concatenate vision feature and low-dim obs
        obs_features = nets['fusion_model'](image_features=image_features,
                                            prop=prop)

        if output_type == 'diff' or 'weight':
            # initialize action from Guassian noise
            noisy_action = torch.randn((batch_size, pred_horizon, action_dim), device=image.device)
            naction = noisy_action

            for k in noise_scheduler.timesteps:
                # predict noise
                if noise_model_type == 'unet':
                    noise_pred = nets["noise_pred_net"](naction, k, global_cond=obs_features)
                elif noise_model_type == 'transformer':
                    noise_pred = nets["noise_pred_net"](naction, k, cond=obs_features)
                else:
                    raise NotImplementedError

                # inverse diffusion step (remove noise)
                naction = noise_scheduler.step(
                    model_output=noise_pred,
                    timestep=k,
                    sample=naction
                ).prev_sample
            if output_type == 'diff':
                return naction

        mlp_prop, mlp_naction = nets['state_action_head'](image_features=image_features)

        if output_type == 'uncertainty':
            uncertainty = torch.nn.functional.l1_loss(mlp_prop, prop, reduction="none").mean(dim=[1, 2])
            return uncertainty
        elif output_type == 'mlp':
            return mlp_naction
        elif output_type == 'weight':
            weight = conf.align_encoder.output_weight
            return (1 - weight) * naction + weight * mlp_naction
        elif output_type == 'steer':
            noisy_action = torch.randn((batch_size, pred_horizon, action_dim), device=image.device)
            naction = noisy_action

            for k in noise_scheduler.timesteps:
                # predict noise
                if noise_model_type == 'unet':
                    noise_pred = nets["noise_pred_net"](naction, k, global_cond=obs_features)
                elif noise_model_type == 'transformer':
                    noise_pred = nets["noise_pred_net"](naction, k, cond=obs_features)
                else:
                    raise NotImplementedError

                alpha_prod_t = noise_scheduler.alphas_cumprod[k]
                beta_prod_t = 1 - alpha_prod_t
                sqrt_alpha_prod_t = torch.sqrt(alpha_prod_t)
                sqrt_beta_prod_t = torch.sqrt(beta_prod_t)
                # inverse diffusion step (remove noise)
                # x0_pred = noise_scheduler.step(model_output=noise_pred, timestep=k, sample=naction).pred_original_sample
                x0_pred = (naction - sqrt_beta_prod_t * noise_pred) / sqrt_alpha_prod_t

                # 计算引导的权重
                weight_max = 0.01
                k = 10
                u = torch.nn.functional.l1_loss(prop, mlp_prop)
                weight = weight_max * torch.exp(- k * u)
                # weight = weight_max

                grad = (x0_pred - mlp_naction)
                eps_guided = noise_pred + weight * (sqrt_beta_prod_t / sqrt_alpha_prod_t) * grad

                naction = noise_scheduler.step(model_output=eps_guided, timestep=k, sample=naction).prev_sample
            return naction
        elif output_type.startswith('ada'):  # adastart ada-10 ada-20 ada-100
            noisy_action = torch.randn((batch_size, pred_horizon, action_dim), device=image.device)

            if output_type[3] == 's':
                uncertainty = torch.nn.functional.l1_loss(mlp_prop, prop, reduction="none").mean(dim=[1, 2])
                # 推理的时候batch=1
                uncertainty = uncertainty.cpu().numpy()[0]
                uncertainty = np.clip(uncertainty, a_min=uncertainty_dict['low'], a_max=uncertainty_dict['high'])
                # uncertainty = uncertainty[0]

                n_min = 19
                n_max = 99
                time_step = int(round(n_min + (uncertainty - uncertainty_dict['low']) * (n_max - n_min) / (uncertainty_dict['high'] - uncertainty_dict['low'])))

            else:
                time_step = int(output_type[4:])
            state_time_step = torch.tensor(time_step, device=image.device, dtype=torch.int64)
            naction = noise_scheduler.add_noise(mlp_naction, noisy_action, state_time_step)

            for k in noise_scheduler.timesteps:
                if k > state_time_step:
                    continue
                # predict noise
                if noise_model_type == 'unet':
                    noise_pred = nets["noise_pred_net"](naction, k, global_cond=obs_features)
                elif noise_model_type == 'transformer':
                    noise_pred = nets["noise_pred_net"](naction, k, cond=obs_features)
                else:
                    raise NotImplementedError

                naction = noise_scheduler.step(model_output=noise_pred, timestep=k, sample=naction).prev_sample
            return naction, time_step

        else:
            raise NotImplementedError


if __name__ == '__main__':
    import config.config as config

    conf = config.getConfig('../../config/pusht.yaml', postfix='yaml')
    create_network(conf, train_dataloader_len=50)
