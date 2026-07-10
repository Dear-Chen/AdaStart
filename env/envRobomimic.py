import collections

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils

import h5py
import json


def create_robomimic_env(dataSetPath, rgbObs=None):
    """
    :param dataSetPath:
    :param rgbObs: default None, means using all camera
    :return:
    """
    # observation
    modality_mapping = collections.defaultdict(list)

    with h5py.File(dataSetPath, 'r') as f:
        env_args = json.loads(f[r'data'].attrs['env_args'])
        print(env_args)

    if rgbObs is None:
        rgbObs = env_args['env_kwargs']['camera_names']
        rgbObs = [i + "_image" for i in rgbObs]

    modality_mapping['rgb'] = rgbObs

    ObsUtils.initialize_obs_modality_mapping_from_dict(modality_mapping)
    shape_meta = FileUtils.get_shape_metadata_from_dataset(dataSetPath)

    # env
    env_meta = FileUtils.get_env_metadata_from_dataset(dataSetPath)
    env_meta["env_kwargs"]["use_object_obs"] = False  # 似乎改成True也行，没发现区别
    env_meta["env_kwargs"]["controller_configs"]["control_delta"] = False
    env = EnvUtils.create_env_from_metadata(env_meta=env_meta, render=False, render_offscreen=True, use_image_obs=True)

    return env, rgbObs
    # return env


if __name__ == "__main__":
    data_set_path = r'/home/Chen/Workspace/Dataset/robomimic/datasets/can/ph/image_abs.hdf5'
    env = create_robomimic_env(data_set_path, rgbObs=None)
