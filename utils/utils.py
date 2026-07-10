import numpy as np
import random
import os
import re
import json
import pickle
import shutil

import torch
import torch.nn as nn


def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # When running on the CuDNN backend, two further options must be set
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set a fixed value for the hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)


def make_valid_filename(s):
    """
    将给定的字符串转换为有效的文件名。
    删除或替换掉无法保存在文件名中的字符。
    """
    invalid_chars = re.compile(r'[\/\\:*?"<>|\r\n]+')
    return invalid_chars.sub('_', s)


def get_filename_by_time():
    """
    return:
        Example: 20250630-141125
    """
    import datetime
    now = datetime.datetime.now()
    file_dir_name = now.strftime("%Y%m%d-%H%M%S")
    return file_dir_name


def make_file_dir(msg_dict=None, create_dir=False, prefix=None, postfix_name="", time_first=True):
    import datetime
    now = datetime.datetime.now()
    if time_first:
        file_dir = now.strftime("%Y%m%d-%H%M%S") + f"_{postfix_name}" if postfix_name else postfix_name
    else:
        if postfix_name == "":
            file_dir = now.strftime("%Y%m%d-%H%M%S")
        else:
            file_dir = f"{postfix_name}_" + now.strftime("%Y%m%d-%H%M%S")
    if prefix is not None:
        file_dir = os.path.join(prefix, file_dir)

    msg_list = []
    if msg_dict is not None:
        for k, v in msg_dict.items():
            msg_list.append(make_valid_filename(f"{k}_{v}"))

    if msg_list:
        file_dir = file_dir + '_' + "_".join(msg_list)

    if create_dir:
        os.makedirs(file_dir, exist_ok=True)

    return file_dir


def copy_files_with_structure(src_dir, dst_dir, postfix=('.py', '.yaml', '.json', '.md'),
                              exclude_dirs=('.git', '.idle', 'output')):
    def walk_and_exclude(src_dir, exclude_dirs):
        for root, dirs, files in os.walk(src_dir, topdown=True):
            # 修改dirs列表以排除不需要的文件夹
            dirs[:] = [d for d in dirs if d not in exclude_dirs]

            yield root, dirs, files

    for root, dirs, files in walk_and_exclude(src_dir, exclude_dirs):
        for file in files:
            if file.endswith(postfix):
                # 构建完整文件路径
                src_path = os.path.join(root, file)
                # 计算相对路径以保持文件结构
                rel_path = os.path.relpath(root, src_dir)
                dst_subdir = os.path.join(dst_dir, rel_path)
                # 如果目标子目录不存在，则创建它
                if not os.path.exists(dst_subdir):
                    os.makedirs(dst_subdir)
                # 构建目标文件路径
                dst_path = os.path.join(dst_subdir, file)
                # 复制文件到目标目录
                # print(f'Copying {src_path} to {dst_path}')
                shutil.copy2(src_path, dst_path)  # 使用copy2()以保留元数据


def dict2json(msg_dict, filename):
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(msg_dict, f, indent=4)  # 使用indent=4添加缩进


def json2dict(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return json.loads(f)


def pickle_dump(data, filename):
    with open(filename, 'wb') as f:
        pickle.dump(data, f)


def pickle_load(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)


def save_model(model, optimizer=None, lr_scheduler=None, epoch=None, loss=None, path='model.pth'):
    """
    保存模型及其相关的信息到文件中。

    参数:
        model (nn.Module): 需要保存的模型。
        optimizer (torch.optim.Optimizer, optional): 模型的优化器，默认为None。
        scheduler (torch.optim.lr_scheduler._LRScheduler, optional): 学习率调度器，默认为None。
        epoch (int, optional): 当前训练的轮数，默认为None。
        loss (float, optional): 训练过程中的损失值，默认为None。
        path (str): 保存文件的路径，默认为'model.pth'。
    """
    # 创建一个字典来存储需要保存的信息
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict() if optimizer is not None else None,
        'scheduler_state_dict': lr_scheduler.state_dict() if lr_scheduler is not None else None,
        'epoch': epoch,
        'loss': loss
    }

    # 保存checkpoint
    torch.save(checkpoint, path)
    print(f"Model saved to {path}")


def load_model(model, path='model.pth', device='cpu', optimizer=None, lr_scheduler=None):
    """
    从文件中加载模型及其相关信息。

    参数:
        model (nn.Module): 要加载数据的模型实例。
        path (str): 要加载的文件路径，默认为'model.pth'。
        device (str): 加载模型后运行的设备，默认为'cpu'。
        optimizer (torch.optim.Optimizer, optional): 如果提供了优化器，也将恢复其状态，默认为None。
        scheduler (torch.optim.lr_scheduler._LRScheduler, optional): 若提供，将恢复其状态。

    返回:
        tuple: 包含模型状态字典、优化器状态字典（如果有）、训练轮数（如果有）和损失值（如果有）。
    """
    # 加载checkpoint
    checkpoint = torch.load(path, map_location=device)

    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)  # 将模型移动到指定设备上

    # 如果提供了优化器，则加载优化器状态
    if optimizer is not None and checkpoint['optimizer_state_dict'] is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # 如果提供了调度器，则加载调度器状态
    if lr_scheduler is not None and checkpoint.get('scheduler_state_dict') is not None:
        lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # 获取其他信息
    epoch = checkpoint.get('epoch', None)
    loss = checkpoint.get('loss', None)

    print(f"Model loaded from {path} on device {device}")

    return epoch, loss


def freeze_module(module: nn.Module) -> None:
    """
    冻结传入的 nn.Module 的所有参数，使其不参与训练
    """
    for param in module.parameters():
        param.requires_grad = False


def unfreeze_module(model: nn.Module) -> None:
    """
    解冻所有参数
    """
    for param in model.parameters():
        param.requires_grad = True


def print_module_parameters(module: nn.Module) -> (int, int):
    """
    统计并打印一个 PyTorch 模块（模型或子模块）的参数数量和可训练参数数量
    """
    all_parameters = 0
    grad_parameters = 0
    no_grad_parameters = 0
    for p in module.parameters():
        all_parameters += p.numel()
        if p.requires_grad:
            grad_parameters += p.numel()
        else:
            no_grad_parameters += p.numel()

    # grad_parameters = sum(p.numel() for p in module.parameters() if p.requires_grad)
    # no_grad_parameters = sum(p.numel() for p in module.parameters() if p.requires_grad)
    print("number of model parameters: %.6fM" % (all_parameters / 1e6,))
    print("number of model parameters have grad: %.6fM" % (grad_parameters / 1e6,))
    print("number of model parameters don't have grad: %.6fM" % (no_grad_parameters / 1e6,))

    return all_parameters, grad_parameters


def print_module_parameters_by_layer(module: nn.Module, prefix: str = "") -> (int, int):
    total_params = 0
    grad_params = 0

    for name, child in module.named_children():
        if list(child.parameters()):  # 只处理有参数的子模块
            child_total, child_grad = print_module_parameters_by_layer(child, prefix + f"{name}.")
        else:
            child_total = sum(p.numel() for p in child.parameters())
            child_grad = sum(p.numel() for p in child.parameters() if p.requires_grad)

        total_params += child_total
        grad_params += child_grad

    if prefix:  # 如果不是最外层模块
        print(f"{prefix[:-1]:<20} | Total params: {child_total / 1e6:.3f}M | Trainable params: {child_grad / 1e6:.3f}M")

    return total_params, grad_params


def kl_divergence(mu, logvar):
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)

    return total_kld, dimension_wise_kld, mean_kld


def get_last_folder_name(path):
    """
    读取一个文件夹的地址，并返回最后一级文件夹的名字
    :param path:
    :return:
    """
    # 标准化路径
    normalized_path = os.path.normpath(path)

    # 分割路径，获取最后一级目录或文件名
    head, tail = os.path.split(normalized_path)

    # 验证是否为文件夹
    if os.path.isdir(normalized_path):
        return tail or os.path.basename(head)  # 当路径以斜杠结尾时，tail会为空，此时应返回head的basename
    else:
        raise ValueError(f"The path '{path}' does not refer to a directory.")


def compute_shortest_angle_deltas(current_angles: np.ndarray, target_angles: np.ndarray) -> np.ndarray:
    """
    计算从当前角度到目标角度在每个轴上的最短旋转增量（考虑 360° 周期性）。

    该函数将角度差归一化到区间 (-180°, 180°]，确保旋转方向为最短路径。
    例如：从 10° 到 350° 的差值为 -20°（而非 +340°）。

    参数
    ----------
    current_angles : np.ndarray
        当前角度数组，单位为度（°），形状为 (N,)，通常 N=3（如 [roll, pitch, yaw]）。
    target_angles : np.ndarray
        目标角度数组，单位为度（°），形状需与 current_angles 一致。

    返回
    -------
    np.ndarray
        每个角度轴上的最短旋转增量，单位为度（°），形状与输入相同。
        结果范围：(-180, 180]，其中 -180 会被统一修正为 +180 以保持一致性。

    示例
    -------
    >>> cur = np.array([10, 350, -20])
    >>> tgt = np.array([350, 10, 20])
    >>> compute_shortest_angle_deltas(cur, tgt)
    array([-20.,  20.,  40.])
    """
    # 计算原始角度差
    delta = target_angles - current_angles

    # 利用模运算将差值映射到 (-180, 180] 区间
    delta = (delta + 180) % 360 - 180

    # 将 -180 统一转换为 +180，避免符号歧义（可选但推荐）
    delta[delta == -180] = 180

    return delta
