"""
归一化方法，用max-min，不用标准化
所有的旋转动作，用rotation 6d
"""

import os
import numpy as np

import json
import h5py
from tqdm import tqdm

import torch
from torch.utils.data import TensorDataset

from utils.rotation import axis_angle_to_rotation_6d


def numpy_random_crop(images: np.ndarray, randcrop_parameter=[8, 76, 8, 76], use_random_crop=True):
    """
    numpy 格式，[seq_len, camera_num, C,H,W]格式
    """
    original_shape = images.shape
    len_shape = len(original_shape)

    # 全都变成n*c*h*w
    if len_shape == 5:
        images = images.reshape(-1, original_shape[2], original_shape[3], original_shape[4])
    elif len_shape == 3:
        images = images.reshape(-1, original_shape[0], original_shape[1], original_shape[2])
    elif len_shape == 4:
        pass
    else:
        raise NotImplementedError

    img_list = []
    for img in images:
        if use_random_crop:
            randint_1 = np.random.randint(0, randcrop_parameter[0])
            randint_1_end = randint_1 + randcrop_parameter[1]
            randint_2 = np.random.randint(0, randcrop_parameter[2])
            randint_2_end = randint_2 + randcrop_parameter[3]
        else:
            # 裁剪中间部分
            randint_1 = randcrop_parameter[0] // 2
            randint_1_end = randint_1 + randcrop_parameter[1]
            randint_2 = randcrop_parameter[2] // 2
            randint_2_end = randint_2 + randcrop_parameter[3]
        i = img[:, randint_1:randint_1_end, randint_2:randint_2_end]
        img_list.append(i)

    rtn_images = np.array(img_list)

    # n*c*h*w
    modify_shape = rtn_images.shape

    if len_shape == 5:
        return rtn_images.reshape(original_shape[0], -1, modify_shape[1], modify_shape[2], modify_shape[3])
    elif len_shape == 3:
        return rtn_images.reshape(modify_shape[1], modify_shape[2], modify_shape[3])
    elif len_shape == 4:
        return rtn_images
    else:
        raise NotImplementedError


class RobomimicDataset(torch.utils.data.Dataset):
    def __init__(self,
                 dataset_path: str,
                 pred_horizon: int,
                 obs_horizon: int,
                 action_horizon: int,
                 task_name="can",
                 task_type="ph",
                 use_cache=True,
                 episode_num=0,
                 # camera_names=['agentview_image', 'robot0_eye_in_hand_image'],
                 camera_names=None,
                 use_randcrop=True,
                 randcrop_parameter=[8, 76, 8, 76], ):
        super(RobomimicDataset).__init__()
        """
        random crop:
            can 84 -> 76 *2
            lift 84 -> 76 *2
            square 84 -> 76 *2
            transport 84 -> 76 *4
            tool_hang 240 -> 216 *2
        """

        self.dataset_path = dataset_path
        self.pred_horizon = pred_horizon
        self.obs_horizon = obs_horizon
        self.action_horizon = action_horizon  # 为了兼容pusht，实际用不上

        self.task_name = task_name
        self.task_type = task_type

        self.use_cache = use_cache
        assert self.use_cache

        self.episode_num = episode_num
        self.camera_names = camera_names
        self.use_randcrop = use_randcrop
        self.randcrop_parameter = randcrop_parameter

        self.dataset_path = os.path.join(self.dataset_path, f'{self.task_name}/{self.task_type}/image_abs.hdf5')

        self.__load__()

    def __load__(self):
        """
        For each timestep:
            data/demo_0/obs:
                agentview_image:
                    shape: [84, 84, 3]
                    type: rgb
                robot0_eye_in_hand_image:
                    shape: [84, 84, 3]
                    type: rgb
                robot0_eef_pos:
                    shape: [3]
                    # type default: low_dim
                robot0_eef_quat:
                    shape: [4]
                robot0_gripper_qpos:
                    shape: [2]
            data/demo_0/action:
                shape: [7]
        """
        self.prop_cache = []
        self.action_cache = []
        if self.use_cache:
            self.image_cache = []

        self.start_index = [0]
        self.len_index = []

        print(f"Loading from {self.dataset_path}")

        with h5py.File(self.dataset_path, 'r') as root:
            if self.camera_names is None:
                env_args = json.loads(root[r'data'].attrs['env_args'])
                rgbObs = env_args['env_kwargs']['camera_names']
                self.camera_names = [i + "_image" for i in rgbObs]
            self.camera_num = len(self.camera_names)

            if self.episode_num <= 0:
                episode_num = len(root['data'].keys())
            else:
                episode_num = self.episode_num

            with tqdm(range(episode_num), desc='Episode', leave=False) as pbar:
                for episode_id in pbar:
                    pbar.set_postfix(index=episode_id)

                    episode = root[f'data/demo_{episode_id}']

                    action = episode['actions'][:]
                    qpos = episode['obs/robot0_eef_pos'][:]
                    qagl = episode['obs/robot0_eef_quat'][:]
                    qgrip = episode['obs/robot0_gripper_qpos'][:]

                    if self.task_name == "transport":
                        qpos1 = episode['obs/robot1_eef_pos'][:]
                        qagl1 = episode['obs/robot1_eef_quat'][:]
                        qgrip1 = episode['obs/robot1_gripper_qpos'][:]

                    # action = np.array(action)
                    # qpos = np.array(qpos)
                    # qagl = np.array(qagl)
                    # qgrip = np.array(qgrip)

                    # len
                    l = len(action)
                    l = l + self.start_index[-1]
                    self.start_index.append(l)
                    self.len_index.append(l)

                    # action and state
                    if self.task_name == "transport":
                        self.prop_cache.append(np.concatenate((qpos, qagl, qgrip, qpos1, qagl1, qgrip1), axis=-1))
                        action = np.concatenate([action[..., :3],
                                                 axis_angle_to_rotation_6d(action[..., 3:6]),
                                                 action[..., 6:10],
                                                 axis_angle_to_rotation_6d(action[..., 10:13]),
                                                 action[..., 13:]], axis=-1)
                    else:
                        self.prop_cache.append(np.concatenate((qpos, qagl, qgrip), axis=-1))
                        action = np.concatenate([action[..., :3],
                                                 axis_angle_to_rotation_6d(action[..., 3:6]),
                                                 action[..., 6:]], axis=-1)
                    self.action_cache.append(action)

                    # image
                    if self.use_cache:
                        cameras = []
                        for cam_name in self.camera_names:
                            camera = episode[f'obs/{cam_name}']
                            camera = np.array(camera)
                            cameras.append(camera)
                        cameras = np.array(cameras)
                        # 这里能这么干，是因为相机的尺寸都相同
                        # camera_num * seq_len * h * w * c -> seq_len * camera_num * c * h * w
                        cameras = cameras.transpose(1, 0, 4, 2, 3)
                        self.image_cache.append(cameras)

        self.start_index = np.array(self.start_index)
        self.len_index = np.array(self.len_index)

        # 计算均值和方差
        prop_array = np.vstack(self.prop_cache)
        action_array = np.vstack(self.action_cache)

        # normalize state data
        # prop_mean = prop_array.mean(axis=0)
        # prop_std = prop_array.std(axis=0)
        # prop_std = np.clip(prop_std, 1e-2, np.inf)  # clipping
        # normalize action data
        # action_mean = action_array.mean(axis=0)
        # action_std = action_array.std(axis=0)
        # action_std = np.clip(action_std, 1e-2, np.inf)  # clipping

        if self.task_name == "transport":
            action_mean_0, action_std_0 = get_action_norm_stat(action_array[:, :10])
            action_mean_1, action_std_1 = get_action_norm_stat(action_array[:, 10:])
            prop_mean_0, prop_std_0 = get_prop_norm_stat(prop_array[:, :9])
            prop_mean_1, prop_std_1 = get_prop_norm_stat(prop_array[:, 9:])
            action_mean = np.concatenate([action_mean_0, action_mean_1], axis=-1)
            action_std = np.concatenate([action_std_0, action_std_1], axis=-1)
            prop_mean = np.concatenate([prop_mean_0, prop_mean_1], axis=-1)
            prop_std = np.concatenate([prop_std_0, prop_std_1], axis=-1)
        else:
            action_mean, action_std = get_action_norm_stat(action_array)
            prop_mean, prop_std = get_prop_norm_stat(prop_array)

        self.stats = {
            'action': {
                'mean': action_mean,
                'std': action_std,
            },
            'prop': {
                'mean': prop_mean,
                'std': prop_std,
            }
        }

        self.prop_cache = [normalize_data(i, stats=self.stats["prop"]).astype(np.float32) for i in self.prop_cache]
        self.action_cache = [normalize_data(i, stats=self.stats["action"]).astype(np.float32) for i in
                             self.action_cache]

    def __len__(self):
        return self.start_index[-1]

    def __getitem__(self, index):
        """
        return nsample dict:
            nsample['image']:
                shaple: ob_len * camera_number * 3 * H * W
                dtype: np.float32
                range: 0~1
            nsample['action']
            nsample['prop']
        """
        episode_id = np.argmax(self.start_index > index) - 1
        episode_start = self.start_index[episode_id]
        # index的绝对值转化为每一个episode的相对值
        episode_sample_index = index - episode_start

        prop = self.prop_cache[episode_id]
        action = self.action_cache[episode_id]

        max_len = len(action)

        prop_sample_list = [episode_sample_index - i if episode_sample_index - i >= 0 else 0
                            for i in range(self.obs_horizon)]
        prop_sample_list.reverse()

        action_sample_list = prop_sample_list + [
            episode_sample_index + i if episode_sample_index + i < max_len else max_len - 1
            for i in range(1, self.pred_horizon - self.obs_horizon + 1)]

        sample_prop = prop[prop_sample_list]
        sample_action = action[action_sample_list]

        # 想要实现的图像的顺序
        # ..., t-2, t-1, t
        # ob * camera_number * chw
        episode_images = self.image_cache[episode_id]
        origin_use_image_np = episode_images[prop_sample_list]

        """
        图像增强处理顺序：
        1.随机裁剪，不然就裁剪用中间的部分
        """
        sample_image = numpy_random_crop(origin_use_image_np,
                                         randcrop_parameter=self.randcrop_parameter,
                                         use_random_crop=self.use_randcrop)
        sample_image = sample_image / 255.0
        sample_image = sample_image.astype(np.float32)

        nsample = {
            'image': sample_image,
            'prop': sample_prop,
            'action': sample_action,
        }

        return nsample


def get_one_dim_mean_and_std(data, data_max=None, data_min=None, range_eps=1e-5):
    """
    one dimension mean and std.
    """
    if data_max is None:
        data_max = max(data)
    if data_min is None:
        data_min = min(data)

    input_range = data_max - data_min
    if input_range < range_eps:
        return data_min, 1
    else:
        return (data_max + data_min) / 2, (data_max - data_min) / 2


def get_action_norm_stat(action):
    """
    action: [b, 10]
    传入的动作分为10个维度
    0~2: pos            需要归一化
    3~8: rotation 6d    不需要归一化
    9: 夹爪              不需要归一化
    """
    mean = np.zeros(10)
    std = np.ones(10)

    for i in [0, 1, 2]:
        mean[i], std[i] = get_one_dim_mean_and_std(action[:, i])

    return mean, std


def get_prop_norm_stat(prop):
    """
    action: [b, 9]
    传入的动作分为10个维度
    0~2: pos    需要归一化
    3~6 quat    已经是-1~1之间了
    7~8 grip    需要归一化
    """
    mean = np.zeros(9)
    std = np.ones(9)

    for i in [0, 1, 2, 7, 8]:
        mean[i], std[i] = get_one_dim_mean_and_std(prop[:, i])

    for i in [3, 4, 5, 6]:
        mean[i], std[i] = get_one_dim_mean_and_std(prop[:, i], data_max=1, data_min=-1)

    return mean, std


def normalize_data(data, stats):
    """
    Normalize the data
    data: 数据
    stats: 字典
    """
    # nomalize to Normal Distribution
    ndata = (data - stats['mean']) / stats['std']
    return ndata


def unnormalize_ndata(ndata, stats):
    """
    Recover the data from Normal Distribution
    data: 数据
    stats: 字典
    """
    data = ndata * stats['std'] + stats['mean']
    return data


if __name__ == '__main__':
    import utils.utils

    utils.utils.set_seed_everywhere(0)
    dataset_path = "/home/Chen/Workspace/Dataset/robomimic/datasets/"
    dataset = RobomimicDataset(dataset_path=dataset_path,
                               pred_horizon=16,
                               obs_horizon=2,
                               action_horizon=8,
                               use_cache=True,
                               episode_num=3,
                               task_name="can",
                               task_type="ph",
                               # camera_names=['agentview_image', 'robot0_eye_in_hand_image'],
                               camera_names=None,
                               use_randcrop=True,
                               randcrop_parameter=[8, 76, 8, 76], )

    a = dataset.__getitem__(1)
    print(a)
