import os
import argparse
import copy

import torch
import shutil

from tqdm import tqdm

from diffusers.training_utils import EMAModel

from model.diffusion.diffusion_policy import create_network, train_network, predict_action

import config.config as config
import utils.utils as utils
import utils.TensorBoardLogger as TensorBoardLogger
from utils.TensorBoardLogger import ListLogAndPrint

import utils.normalize_util as normalize_util
from dataset.dataset import load_dataloader


def main(args, conf):
    # 设置seed
    utils.set_seed_everywhere(conf.seed)

    # 设置文件夹
    base_dir = utils.make_file_dir(create_dir=True, prefix=conf.save_path, postfix_name=args.name, time_first=False)
    model_dir = os.path.join(base_dir, 'model')
    tensorboard_dir = os.path.join(base_dir, 'tensorboard')
    config_dir = os.path.join(base_dir, 'config')
    code_dir = os.path.join(base_dir, 'code')
    save_train_model = conf.save_train_model
    save_eval_model = conf.save_eval_model

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)
    os.makedirs(config_dir, exist_ok=True)
    os.makedirs(code_dir, exist_ok=True)

    tb = TensorBoardLogger.SingletonTensorboardLogging(logfile_path=tensorboard_dir)
    # copy config to config dir
    shutil.copy(args.config, config_dir)

    # build dataset, model and optimizer
    if args.device == 'none':
        device = torch.device(conf.device)
    else:
        device = torch.device(args.device)

    train_dataloader, eval_dataloader, norm_dict = load_dataloader(
        conf=conf.dataset,
        norm_dict_save_path=base_dir)

    # save norm dict and args
    utils.pickle_dump(norm_dict, os.path.join(base_dir, 'norm_dict.pkl'))
    utils.dict2json(vars(args), os.path.join(base_dir, 'args.json'))

    network_dict = create_network(conf,
                                  train_dataloader_len=len(train_dataloader))
    nets = network_dict["nets"].to(device)

    # 从预训练上继续训练，效果最好
    if not conf.train_visual_encoder:
        utils.freeze_module(nets['vision_encoder'])
        print("Freeze visual encoder module")

    optimizer = network_dict["optimizer"]
    lr_scheduler = network_dict["lr_scheduler"]
    noise_scheduler = network_dict["noise_scheduler"]
    noise_model_type = conf.noise_model
    align_weight = conf.align_encoder.loss_weight
    align_output_weight = conf.align_encoder.output_weight
    output_type = conf.align_encoder.output_type

    # copy code to code dir
    if conf.copy_code:
        utils.copy_files_with_structure('./', code_dir)
        print("copy code files finished")

    resumed_epoch = None
    if args.load_model:
        model_path = args.load_model
        resumed_epoch, _ = utils.load_model(nets, model_path, device, optimizer=optimizer, lr_scheduler=lr_scheduler)

    if conf.load_pretrained_model:
        model_path = conf.pretrained_model_path
        resumed_epoch, _ = utils.load_model(nets, model_path, device, optimizer=optimizer, lr_scheduler=lr_scheduler)
    start_epoch = resumed_epoch + 1 if resumed_epoch is not None else 1

    # print module parameter numbers
    utils.print_module_parameters(nets)

    # start train
    ema = EMAModel(nets.parameters(), power=0.75)
    epochs = conf.epochs
    eval_interval = conf.eval_interval
    save_interval = conf.save_interval

    train_len = len(train_dataloader)
    val_len = len(eval_dataloader)
    action_dim = conf.action_dim
    pred_horizon = conf.pred_horizon

    eval_loss_mean_list = []

    normalize_image = normalize_util.get_image_normalize()

    for epoch in tqdm(range(start_epoch, epochs + 1)):
        # print(f'Train epoch {epoch}/{epochs}:')
        nets.train()
        dp_loss_list = []
        align_loss_list = []
        with (tqdm(train_dataloader, desc='Batch', leave=False) as tbatch):
            for batch in tbatch:
                torch_image = batch['image'].to(device)
                torch_prop = batch['prop'].to(device)
                torch_action = batch['action'].to(device)

                torch_image = torch_image.view(*torch_image.shape)

                torch_image = normalize_image(torch_image)
                torch_image = torch_image.to(device)

                dp_loss, align_loss = train_network(nets=nets,
                                                    noise_scheduler=noise_scheduler,
                                                    image=torch_image,
                                                    prop=torch_prop,
                                                    action=torch_action,
                                                    conf=conf)
                # optimize
                optimizer.zero_grad()
                loss = dp_loss + align_loss * align_weight
                loss.backward()
                optimizer.step()
                # step lr scheduler every batch, this is different from standard pytorch behavior
                lr_scheduler.step()
                # update Exponential Moving Average of the model weights
                ema.step(nets.parameters())

                dp_loss_list.append(dp_loss.item())
                align_loss_list.append(align_loss.item())
                tbatch.set_postfix(d_loss=dp_loss.item(), a_loss=align_loss.item())

        # log message
        ListLogAndPrint(tb, keyprefix='Train/epoch_dp_loss', dataList=dp_loss_list, step=epoch)
        ListLogAndPrint(tb, keyprefix='Train/epoch_align_loss', dataList=align_loss_list, step=epoch)

        # eval
        if epoch % eval_interval == 0:
            # print(f'Evaluate data with EMA model')
            original_nets_state_dict = copy.deepcopy(nets.state_dict())
            ema.copy_to(nets.parameters())
            nets.eval()

            align_loss_list = []
            dp_loss_list = []
            action_l1_list = []
            mlp_action_l1_list = []
            action_l1_dim_list = []
            action_l2_list = []
            mlp_action_l2_list = []
            action_l2_dim_list = []

            with tqdm(eval_dataloader, desc='Batch', leave=False) as tbatch:
                for batch in tbatch:
                    with torch.no_grad():
                        torch_image = batch['image'].to(device)
                        torch_prop = batch['prop'].to(device)
                        torch_action = batch['action'].to(device)

                        torch_image = normalize_image(torch_image)

                        dp_loss, align_loss = train_network(nets=nets,
                                                            noise_scheduler=noise_scheduler,
                                                            image=torch_image,
                                                            prop=torch_prop,
                                                            action=torch_action,
                                                            conf=conf)
                        action_hat = predict_action(nets=nets,
                                                    noise_scheduler=noise_scheduler,
                                                    image=torch_image,
                                                    prop=torch_prop,
                                                    pred_horizon=pred_horizon,
                                                    action_dim=action_dim,
                                                    conf=conf,
                                                    output_type='diff')
                        mlp_action_hat = predict_action(nets=nets,
                                                        noise_scheduler=noise_scheduler,
                                                        image=torch_image,
                                                        prop=torch_prop,
                                                        pred_horizon=pred_horizon,
                                                        action_dim=action_dim,
                                                        conf=conf,
                                                        output_type='mlp')

                        action_l1 = torch.nn.functional.l1_loss(action_hat, torch_action)
                        action_l2 = torch.nn.functional.mse_loss(action_hat, torch_action)
                        mlp_action_l1 = torch.nn.functional.l1_loss(mlp_action_hat, torch_action)
                        mlp_action_l2 = torch.nn.functional.mse_loss(mlp_action_hat, torch_action)
                        predict_error = (action_hat - torch_action)
                        action_l1_per_dim = torch.mean(torch.abs(predict_error), dim=[0, 1])
                        action_l2_per_dim = torch.mean(torch.pow(predict_error, 2), dim=[0, 1])

                        dp_loss_list.append(dp_loss.item())
                        align_loss_list.append(align_loss.item())
                        action_l1_list.append(action_l1.item())
                        mlp_action_l1_list.append(mlp_action_l1.item())
                        action_l1_dim_list.append(action_l1_per_dim.tolist())
                        action_l2_list.append(action_l2.item())
                        mlp_action_l2_list.append(mlp_action_l2.item())
                        action_l2_dim_list.append(action_l2_per_dim.tolist())

                        tbatch.set_postfix(d_loss=dp_loss.item(), a_loss=align_loss.item())

            # 恢复原来的参数
            nets.load_state_dict(original_nets_state_dict)
            del original_nets_state_dict

            # log message
            loss_mean = ListLogAndPrint(tb, keyprefix='Eval/epoch_dp_loss', dataList=dp_loss_list, step=epoch)
            ListLogAndPrint(tb, keyprefix='Eval/epoch_align_loss', dataList=align_loss_list, step=epoch)
            ListLogAndPrint(tb, keyprefix='Eval/epoch_action_l1', dataList=action_l1_list, step=epoch)
            ListLogAndPrint(tb, keyprefix='Eval/epoch_action_l2', dataList=action_l2_list, step=epoch)
            ListLogAndPrint(tb, keyprefix='Eval/epoch_mlp_action_l1', dataList=mlp_action_l1_list, step=epoch)
            ListLogAndPrint(tb, keyprefix='Eval/epoch_mlp_action_l2', dataList=mlp_action_l2_list, step=epoch)
            for i in range(action_dim):
                ListLogAndPrint(tb, keyprefix=f'Eval/epoch_action_l1_dim{i}',
                                dataList=[t[i] for t in action_l1_dim_list], step=epoch)
                ListLogAndPrint(tb, keyprefix=f'Eval/epoch_action_l2_dim{i}',
                                dataList=[t[i] for t in action_l2_dim_list], step=epoch)

            eval_loss_mean_list.append(loss_mean)
            if save_eval_model and min(eval_loss_mean_list) >= loss_mean:
                original_nets_state_dict = copy.deepcopy(nets.state_dict())
                ema.copy_to(nets.parameters())

                model_save_name = os.path.join(model_dir, f'model_eval_{epoch}.pth')
                utils.save_model(model=nets,
                                 path=model_save_name)

                nets.load_state_dict(original_nets_state_dict)
                del original_nets_state_dict

        # save
        if save_train_model and epoch % save_interval == 0:
            original_nets_state_dict = copy.deepcopy(nets.state_dict())
            ema.copy_to(nets.parameters())

            model_save_name = os.path.join(model_dir, f'model_train_{epoch}.pth')
            utils.save_model(model=nets,
                             optimizer=optimizer,
                             lr_scheduler=lr_scheduler,
                             epoch=epoch,
                             path=model_save_name)

            nets.load_state_dict(original_nets_state_dict)
            del original_nets_state_dict

    # for quickly close the program
    del train_dataloader, eval_dataloader


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./config/pusht.yaml')
    parser.add_argument('--name', type=str, default='')
    parser.add_argument('--load-model', type=str, default='', help="load pretrained model path")
    parser.add_argument('--device', type=str, default='none')

    args = parser.parse_args()
    conf = config.getConfig(args.config, postfix='yaml')

    main(args, conf)
