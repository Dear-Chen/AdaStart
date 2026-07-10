import argparse
import random

import h5py

import numpy as np
import PIL.Image as Image

import dataset_manage as dm


def main(args):
    file_path = args.file_path
    h5dm = dm.DatasetFileManage(args.file_path, prefix='episode_', postfix='.hdf5')
    imgdm = dm.DatasetFileManage(args.file_path, prefix='goal_', postfix='.jpg')

    file_path_name, _ = h5dm.getRandomFileName()

    with h5py.File(file_path_name, 'r') as root:
        camera = root[f'/observations/images/hk_image']
        camera = np.array(camera)
        camera_len = len(camera)
        choose_list = random.sample(range(int(camera_len * args.last_precent), camera_len), args.goal_nums)
        for i in choose_list:
            image = Image.fromarray(camera[i])
            img_path, _ = imgdm.getNextFileName()
            image.save(img_path)
            imgdm.refreshList()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--file-path', type=str, default='/home/Chen/Workspace/PlayData/NewTask1/')
    parser.add_argument('--goal-nums', type=int, default=3)
    parser.add_argument('--last-precent', type=float, default=0.9)

    args = parser.parse_args()

    main(args)
