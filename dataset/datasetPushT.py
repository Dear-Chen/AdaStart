import numpy as np
import torch
import torchvision
import zarr


def random_crop_resize(images, ratio_range=[0.8, 1]):
    """
    Tensor 格式，0~1，[..., C,H,W]格式
    """
    original_shape = images.shape
    len_shape = len(original_shape)

    # 全都变成n*c*h*w
    if len_shape == 5:
        images = images.view(-1, original_shape[2], original_shape[3], original_shape[4])
    elif len_shape == 3:
        images = images.view(-1, original_shape[0], original_shape[1], original_shape[2])
    elif len_shape == 4:
        pass
    else:
        raise NotImplementedError

    t = torchvision.transforms.RandomResizedCrop(images.shape[-2:], scale=(0.64, 1), ratio=(1, 1), antialias=True)
    images = t(images)

    return images.view(*original_shape)


def create_sample_indices(episode_ends: np.ndarray,
                          sequence_length: int,
                          pad_before: int = 0,
                          pad_after: int = 0):
    indices = list()
    for i in range(len(episode_ends)):
        start_idx = 0
        if i > 0:
            start_idx = episode_ends[i - 1]
        end_idx = episode_ends[i]
        episode_length = end_idx - start_idx

        min_start = -pad_before
        max_start = episode_length - sequence_length + pad_after

        # range stops one idx before end
        for idx in range(min_start, max_start + 1):
            buffer_start_idx = max(idx, 0) + start_idx
            buffer_end_idx = min(idx + sequence_length, episode_length) + start_idx
            start_offset = buffer_start_idx - (idx + start_idx)
            end_offset = (idx + sequence_length + start_idx) - buffer_end_idx
            sample_start_idx = 0 + start_offset
            sample_end_idx = sequence_length - end_offset
            indices.append([buffer_start_idx, buffer_end_idx,
                            sample_start_idx, sample_end_idx])
    indices = np.array(indices)
    return indices


def sample_sequence(train_data, sequence_length,
                    buffer_start_idx, buffer_end_idx,
                    sample_start_idx, sample_end_idx):
    result = dict()
    for key, input_arr in train_data.items():
        sample = input_arr[buffer_start_idx:buffer_end_idx]
        data = sample
        if (sample_start_idx > 0) or (sample_end_idx < sequence_length):
            data = np.zeros(
                shape=(sequence_length,) + input_arr.shape[1:],
                dtype=input_arr.dtype)
            if sample_start_idx > 0:
                data[:sample_start_idx] = sample[0]
            if sample_end_idx < sequence_length:
                data[sample_end_idx:] = sample[-1]
            data[sample_start_idx:sample_end_idx] = sample
        result[key] = data
    return result


# normalize data
def get_data_stats(data):
    data = data.reshape(-1, data.shape[-1])
    stats = {
        'min': np.min(data, axis=0),
        'max': np.max(data, axis=0)
    }
    return stats


def normalize_data(data, stats):
    """
    Normalize the data
    data: 数据
    stats: 字典
    """
    # nomalize to [0,1]
    ndata = (data - stats['min']) / (stats['max'] - stats['min'])
    # normalize to [-1, 1]
    ndata = ndata * 2 - 1
    return ndata


def unnormalize_ndata(ndata, stats):
    """
    Normalize the data
    data: 数据
    stats: 字典
    """
    ndata = (ndata + 1) / 2
    data = ndata * (stats['max'] - stats['min']) + stats['min']
    return data


# dataset
class PushTImageDataset(torch.utils.data.Dataset):
    def __init__(self,
                 dataset_path: str,
                 pred_horizon: int,
                 obs_horizon: int,
                 action_horizon: int,
                 padding=False):

        # read from zarr dataset
        dataset_root = zarr.open(dataset_path, 'r')

        # float32, [0,1], (N,96,96,3)
        train_image_data = dataset_root['data']['img'][:]
        train_image_data = np.moveaxis(train_image_data, -1, 1)
        # (N,3,96,96)

        # dino需要padding一下
        if padding:
            # 定义 pad 参数：只在 H 和 W 上下左右各填充 1 个像素
            pad_width = [
                (0, 0),  # N 维不填充
                (0, 0),  # C 维不填充
                (1, 1),  # H 维上下各填1
                (1, 1),  # W 维左右各填1
            ]
            # 执行填充
            train_image_data = np.pad(train_image_data, pad_width=pad_width, mode='constant', constant_values=0)
        train_image_data = train_image_data / 255.0

        # (N, D)
        train_data = {
            # first two dims of state vector are agent (i.e. gripper) locations
            'prop': dataset_root['data']['state'][:, :2],
            'action': dataset_root['data']['action'][:]
        }
        episode_ends = dataset_root['meta']['episode_ends'][:]

        # compute start and end of each state-action sequence
        # also handles padding
        indices = create_sample_indices(
            episode_ends=episode_ends,
            sequence_length=pred_horizon,
            pad_before=obs_horizon - 1,
            pad_after=action_horizon - 1)

        # compute statistics and normalized data to [-1,1]
        stats = dict()
        normalized_train_data = dict()
        for key, data in train_data.items():
            stats[key] = get_data_stats(data)
            normalized_train_data[key] = normalize_data(data, stats[key])

        # images are already normalized
        normalized_train_data['image'] = train_image_data

        self.indices = indices
        self.stats = stats
        self.normalized_train_data = normalized_train_data
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.obs_horizon = obs_horizon

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # get the start/end indices for this datapoint
        buffer_start_idx, buffer_end_idx, \
            sample_start_idx, sample_end_idx = self.indices[idx]

        # get nomralized data using these indices
        nsample = sample_sequence(train_data=self.normalized_train_data,
                                  sequence_length=self.pred_horizon,
                                  buffer_start_idx=buffer_start_idx,
                                  buffer_end_idx=buffer_end_idx,
                                  sample_start_idx=sample_start_idx,
                                  sample_end_idx=sample_end_idx)

        # discard unused observations
        nsample['image'] = np.expand_dims(nsample['image'][:self.obs_horizon, :], axis=1)
        # random crop 96*96->84*84
        x = np.random.randint(0, 12)
        y = np.random.randint(0, 12)
        nsample['image'] = nsample['image'][..., x:x + 84, y:y + 84]
        nsample['prop'] = nsample['prop'][:self.obs_horizon, :]
        return nsample


if __name__ == '__main__':
    d = PushTImageDataset(dataset_path="/home/Chen/Workspace/Dataset/pusht/pusht_cchi_v7_replay.zarr.zip",
                          pred_horizon=16,
                          obs_horizon=2,
                          action_horizon=8,
                          padding=True)
    a = d[0]
    for k, v in a.items():
        print(f"{k = }, {v.shape = }")
