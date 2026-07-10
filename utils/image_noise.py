import argparse

import cv2
import numpy as np
from PIL import Image
from PIL import ImageEnhance
import random


def add_gaussian_noise(image, mean=0, sigma=8):
    """
    给图像添加高斯噪声，并确保输出图像像素值范围在 0~255。

    参数:
        image (numpy.ndarray): 输入图像，形状为 (H, W, C)，像素值范围为 0~255。
        mean (float): 高斯噪声的均值，默认为 0。
        sigma (float): 高斯噪声的标准差，默认为 25。

    返回:
        numpy.ndarray: 添加高斯噪声后的图像，形状为 (H, W, C)，像素值范围为 0~255。
    """
    # 确保输入图像是 float 类型以便进行计算
    image = image.astype(np.float32)

    # 生成与图像形状相同的高斯噪声
    noise = np.random.normal(mean, sigma, image.shape).astype(np.float32)

    # 将噪声添加到图像上
    noisy_image = image + noise

    # 将像素值裁剪到 0~255 范围内
    noisy_image = np.clip(noisy_image, 0, 255)

    # 将图像转换回 uint8 类型
    noisy_image = noisy_image.astype(np.uint8)

    return noisy_image


def add_random_color_jitter(image: np.ndarray, brightness=0.3, contrast=0.3, saturation=0.3) -> np.ndarray:
    """
    对输入图像进行随机颜色抖动。

    参数:
        image: 输入的PIL.Image对象
        brightness: 亮度变化范围 [1 - brightness, 1 + brightness]
        contrast: 对比度变化范围 [1 - contrast, 1 + contrast]
        saturation: 饱和度变化范围 [1 - saturation, 1 + saturation]

    返回:
        色彩增强后的图像 (PIL.Image对象)
    """
    # 随机生成亮度、对比度和饱和度的变化因子
    image = Image.fromarray(image)
    rand_brightness = random.uniform(1 - brightness, 1 + brightness)
    rand_contrast = random.uniform(1 - contrast, 1 + contrast)
    rand_saturation = random.uniform(1 - saturation, 1 + saturation)

    # 应用亮度变化
    enhancer_brightness = ImageEnhance.Brightness(image)
    image = enhancer_brightness.enhance(rand_brightness)

    # 应用饱和度变化
    enhancer_saturation = ImageEnhance.Color(image)
    image = enhancer_saturation.enhance(rand_saturation)

    # 应用对比度变化
    enhancer_contrast = ImageEnhance.Contrast(image)
    image = enhancer_contrast.enhance(rand_contrast)

    return np.array(image)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 添加两个互斥的参数
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--gauss', action='store_true')
    group.add_argument('--jitter', action='store_true')

    args = parser.parse_args()

    # 相机服务器IP和端口
    hk_camera_server_ip = '172.16.11.148'
    hk_camera_server_port = 8334

    gauss = args.gauss
    jitter = args.jitter

    import camera

    cam = camera.Camera(hk_camera_server_ip, hk_camera_server_port)


    def getImage():
        img = cam.getColorImage()
        return img


    while True:
        img = getImage()
        if gauss:
            img = add_gaussian_noise(img)
        elif jitter:
            img = add_random_color_jitter(img)

        cv2.imshow('img', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.waitKey(50)
