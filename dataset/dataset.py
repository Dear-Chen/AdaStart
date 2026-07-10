"""
prop: proprioception的缩写，通常表示机器人的本体感知
image: 图像
action: 动作
state: <image, prop> pair

|o|o|                               observations: 2           obs_horizon=2
| |a|a|a|a|a|a|a|a|                 actions executed: 8       action_horizon=8
|p|p|p|p|p|p|p|p|p|p|p|p|p|p|p|p|   actions predicted: 16     pred_horizon=16
"""
from typing import Callable, Dict, Any

from dataset.datasetRobomimic import RobomimicDataset
from dataset.datasetPushT import PushTImageDataset
from dataset.datasetLibero import LiberoDataset

from torch.utils.data import random_split, DataLoader


def load_dataloader(conf, **kwargs):
    """
    conf: conf.dataset
    kwargs:
        norm_dict_save_path: for save state and action norm dict
    """
    norm_dict_save_path = kwargs.get('norm_dict_save_path', None)
    if conf.dataset_name == 'pusht':
        dataset = PushTImageDataset(dataset_path=conf.path,
                                    pred_horizon=conf.pred_horizon,
                                    obs_horizon=conf.obs_horizon,
                                    action_horizon=conf.action_horizon,
                                    padding=True if conf.image_encoder == 'dinov2' else False)
    elif conf.dataset_name == 'robomimic':
        dataset = RobomimicDataset(dataset_path=conf.path,
                                   pred_horizon=conf.pred_horizon,
                                   obs_horizon=conf.obs_horizon,
                                   action_horizon=conf.action_horizon,
                                   task_name=conf.task_name,
                                   task_type=conf.task_type,
                                   use_cache=conf.use_cache,
                                   episode_num=conf.episode_num,
                                   camera_names=conf.camera_names,
                                   use_randcrop=conf.use_randcrop,
                                   randcrop_parameter=conf.randcrop_parameter)
    elif conf.dataset_name == 'libero':
        dataset = LiberoDataset(dataset_path=conf.path,
                                pred_horizon=conf.pred_horizon,
                                obs_horizon=conf.obs_horizon,
                                action_horizon=conf.action_horizon,
                                task_name=conf.task_name,
                                task_type=conf.task_type,
                                use_cache=conf.use_cache,
                                episode_num=conf.episode_num,
                                camera_names=conf.camera_names,
                                use_randcrop=conf.use_randcrop,
                                randcrop_parameter=conf.randcrop_parameter)
    else:
        raise NotImplementedError

    train_size = int(conf.train_ratio * len(dataset))
    eval_size = len(dataset) - train_size
    norm_dict = dataset.stats

    train_dataset, eval_dataset = random_split(dataset, [train_size, eval_size])
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=conf.batch_size,
                                  shuffle=True,
                                  num_workers=8,
                                  pin_memory=True,
                                  persistent_workers=True)
    eval_dataloader = DataLoader(eval_dataset,
                                 batch_size=conf.batch_size,
                                 shuffle=True,
                                 num_workers=8,
                                 pin_memory=True,
                                 persistent_workers=True)

    return train_dataloader, eval_dataloader, norm_dict
