import os
import numpy as np

from functools import wraps
import torch
from torch.utils.tensorboard import SummaryWriter
import torchvision


def singleton(cls):
    """
    生成单例的装饰器函数
    :param cls: 变成单例的类对象
    :return:
    """
    instance = {}

    @wraps(cls)
    def get_instance(*args, **kwargs):
        if cls not in instance:
            instance[cls] = cls(*args, **kwargs)
        return instance[cls]

    return get_instance


@singleton
class SingletonTensorboardLogging:
    """
    单例日志类
    """

    def __init__(self, logfile_path=None):
        """
        初始化日志属性
        :param logfile_path: 日志文件夹名称
        """
        self.logfile_path = logfile_path
        if self.logfile_path is None:
            self.writer = None
            return

        os.makedirs(self.logfile_path, exist_ok=True)

        self.writer = SummaryWriter(log_dir=self.logfile_path)

    def get_writer(self):
        return self.writer

    def create_writer(self, logfile_path):
        """
        Only once!
        """
        if self.logfile_path is None:
            os.makedirs(self.logfile_path, exist_ok=True)
            self.writer = SummaryWriter(log_dir=logfile_path)

    def tb_log_scalar(self, key, value, step):
        if self.writer is not None:
            self.writer.add_scalar(key, value, step)

    def tb_log_image(self, key, image, step):
        if self.writer is not None:
            assert image.dim() == 3
            grid = torchvision.utils.make_grid(image.unsqueeze(1))
            self.writer.add_image(key, grid, step)

    def tb_log_video(self, key, frames, step):
        if self.writer is not None:
            frames = torch.from_numpy(np.array(frames))
            frames = frames.unsqueeze(0)
            self.writer.add_video(key, frames, step, fps=30)

    def tb_log_histogram(self, key, histogram, step):
        if self.writer is not None:
            self.writer.add_histogram(key, histogram, step)

    def __del__(self):
        if self.writer is not None:
            self.writer.close()


def ListLogAndPrint(tb: SingletonTensorboardLogging, keyprefix: str, dataList: list, step: int, print_log=True):
    dataNumpyList = np.array(dataList)
    dataMean = np.mean(dataNumpyList)
    tb.tb_log_scalar(key=f'{keyprefix}_mean', value=dataMean, step=step)
    tb.tb_log_histogram(key=f'{keyprefix}_dist', histogram=dataNumpyList, step=step)
    keyprefix = keyprefix.replace('_', ' ')
    keyprefix = keyprefix.replace('/', ' ')
    if print_log:
        print(f'{keyprefix} mean = {dataMean}')
    return dataMean


if __name__ == '__main__':
    logger = SingletonTensorboardLogging(logfile_path="./log_file")
    logger = SingletonTensorboardLogging(logfile_path="./111")
    logger.tb_log_scalar("Test", 1, 1)
    writer = logger.get_writer()
