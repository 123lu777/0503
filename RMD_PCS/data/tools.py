from tkinter.messagebox import NO
import cv2
import numpy as np
import math
from skimage import metrics
import skimage
import pickle
import os
import copy


def save_obj(obj, name: str, save_root=None):
    if save_root==None:
        save_root = './'
    with open(save_root + name + '.pkl', 'wb') as f:
        pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)


def load_obj(name: str, load_root=None):
    if load_root==None:
        load_root = './'
    with open(load_root + name + '.pkl', 'rb') as f:
        return pickle.load(f)


extension_list = ['bmp', 'png', 'jpg', 'pkl', 'npy']
def scan_file(root=None):
    data_list = []
    for sub, dirs, files in os.walk(root):
        if not dirs:
            file_list = []
            for f in files:
                if f.split('.')[-1] in extension_list:
                    file_list.append(os.path.join(sub, f))
            data_list += file_list

    return data_list


def get_sny_path_list_model_error(data_root, mode='train'):
    datasets = {}
    # /data1/hunnzi/DataSets/BSDS500/ftf_v4/test/blur/3096_Interval0.18_step28_theta5.04.bmp
    train_step = [28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56]
    test_step = [28, 34, 40, 44, 50, 56]
    step_list = test_step
    img_list = scan_file(os.path.join(data_root, mode, 'blur'))

    for step in step_list:
        tmp_list = []
        for path in img_list:
            if (str(step) == path.split('step')[-1].split('_theta')[0]):
                tmp_list.append(path)
        datasets[step] = tmp_list

    return datasets


def get_sny_path_list(data_root, mode='train'):
    datasets = {}
    # /data1/hunnzi/DataSets/BSDS500/ftf_v5/test/blur/3096start_0_to_70_total_70_theta_5.04.bmp
    train_step = [70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140]
    test_step = [70, 85, 100, 110, 125, 140]
    step_list = test_step
    img_list = scan_file(os.path.join(data_root, mode, 'blur'))

    for step in step_list:
        tmp_list = []
        for path in img_list:
            if (str(step) == path.split('total_')[-1].split('_theta')[0]):
                tmp_list.append(path)
        datasets[step] = tmp_list

    return datasets


def get_real_path_list(data_root, mode='train'):
    datasets = {}
    # /data1/hunnzi/DataSets/rotary_real/real_s/test/blur/bucket1/Theta5.04_start1_to71_total_70.bmp
    train_step = [70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140]
    test_step = [70, 85, 100, 110, 125, 140]
    step_list = test_step
    img_list = scan_file(os.path.join(data_root, mode, 'blur'))

    for step in step_list:
        tmp_list = []
        for path in img_list:
            if(int(path.split('total_')[-1].split('.b')[0])==step):
                if '_start1_' in path:
                    tmp_list.append(path)
        datasets[step] = tmp_list

    return datasets

def add_noise(image, std=0.01, rgb_range=255.0, peak=256, mode='gaussian'):
    if mode == 'gaussian':
        image = image.astype(np.float) / rgb_range
        noisy = image + np.random.normal(0, std, image.shape)
        noisy = (noisy * rgb_range).clip(0, rgb_range).astype(np.uint8)
    elif mode == 'poisson':
        image = image.astype(np.float) / rgb_range
        noisy = np.random.poisson(image * peak) / peak
        noisy = (noisy * rgb_range).clip(0, rgb_range).astype(np.uint8)
    else:
        print('Not implement {} noise'.format(mode))
    return noisy


def get_containedpoints(size):

    containedpoints = np.zeros(size)
    r = int(size[0] / 2) - 1

    for y in range(containedpoints.shape[0]):
        for x in range(containedpoints.shape[1]):
            if math.sqrt((y - int(size[0] / 2))**2 + (x - int(size[0] / 2))**2) < r:
                containedpoints[y, x] = 1.0

    return containedpoints


def get_metric(image, target):
    img_psnr = metrics.peak_signal_noise_ratio(image, target)
    img_ssim = metrics.structural_similarity(image, target, multichannel=True, \
                                            gaussian_weights=True, use_sample_covariance=False, channel_axis=2)
    return [img_psnr, img_ssim]


def add_gaussnoise(image, mean=0, std=0.1, rgb_range=255.0):
    # noise level : std -> var ** 0.5

    image = image.astype(np.float) / rgb_range
    noisy = skimage.util.random_noise(image, mode='gaussian', mean=mean, var=std ** 2)
    noisy = (noisy * rgb_range).clip(0, rgb_range).astype(np.uint8)

    return noisy