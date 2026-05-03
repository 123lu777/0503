import os
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import torch
torch.cuda.set_device(0)
from data.tools import get_containedpoints, get_real_path_list, get_metric
from data.tools import get_sny_path_list_model_error
import cv2, argparse
from option import args, setup
from model.pcsnet import build_model
import numpy as np
from data.common import np2tensor_evl
from tqdm import tqdm


np.random.seed(1234)
def add_noise(image, std=0.01, rgb_range=255.0, peak=256, mode='gaussian'):
    if mode == 'gaussian':
        image = image.astype(np.float64) / rgb_range
        noisy = image + np.random.normal(0, std, image.shape)
        noisy = (noisy * rgb_range).clip(0, rgb_range).astype(np.uint8)
    elif mode == 'poisson':
        image = image.astype(np.float64) / rgb_range
        noisy = np.random.poisson(image * peak) / peak
        noisy = (noisy * rgb_range).clip(0, rgb_range).astype(np.uint8)
    else:
        print('Not implement {} noise'.format(mode))
    return noisy


class evl():
    def __init__(self, path_model='', img_length=320, is_rfft=True, args=args):

        self.img_length = img_length
        self.max_radius = self.img_length//2
        self.is_rfft = is_rfft
        self.pc_mask = np.load('./pkl/pc_mask320.npy')

        self.model = build_model(args=args)
        self.model.load_state_dict(torch.load(path_model)['G'])
        self.model.eval()
        self.model.cuda()

        self.containedpoints = get_containedpoints((img_length, img_length))

        return None

    def Get_kernel_frequency(self, blur_theta, channels=3, height=510):
        blur_path = int(height * blur_theta / (2*np.pi))
        kernel = torch.as_tensor(torch.zeros((1, height), device=torch.device('cpu')), dtype=torch.float32)
        # kernel[0, 0:blur_path] = 1 / float(blur_path)
        kernel[0, -blur_path:] = 1 / float(blur_path)
        kernel = torch.fft.rfft(kernel) if self.is_rfft else torch.fft.fft(kernel)
        kernel = kernel.unsqueeze(0).repeat(channels, self.max_radius, 1).permute(0, 2, 1)

        return kernel


    def __call__(self, img, theta=10.08):
        blur =  img.astype(np.float64)
        ker_fft = self.Get_kernel_frequency(blur_theta=theta/180*np.pi, height=args.height)
        ker_fft = ker_fft.unsqueeze(0)
        kernel_real, kernel_imag = ker_fft.real, ker_fft.imag
        kernel_real, kernel_imag = kernel_real.cuda(), kernel_imag.cuda()
        [blur] = np2tensor_evl(*[blur])

        input_x = [blur, kernel_real, kernel_imag]
        res = self.model(input_x)

        res = res.cpu().detach().squeeze(0).numpy()
        res = np.transpose(res, (1, 2, 0))
        res[self.containedpoints==0] = 128
        res = res.clip(0, 255.0).astype(np.uint8)
        return res


def deblur_sny(path_model='', path_data='', noise_level=0.01):
    global args
    args = setup(args)
    args.noise_level = -1 if 'unknown' in path_model else noise_level

    data_dic = get_sny_path_list_model_error(path_data, mode='test')
    deblurer = evl(path_model=path_model, args=args)
    for step, data_path_list in data_dic.items():

        p, s = 0, 0
        for i in tqdm(range(len(data_path_list))):
            blur_path = data_path_list[i]
            sharp_path = blur_path.replace('/blur/', '/sharp/')

            blur = cv2.imread(blur_path, -1)
            sharp = cv2.imread(sharp_path, -1)
            sharp[deblurer.containedpoints==0] = 128
            blur = add_noise(blur, std=noise_level)

            estimation = deblurer(blur, theta=step*0.18)
            [psnr, ssim] = get_metric(estimation, sharp)

            p = (p * i + psnr) / (i + 1)
            s = (s * i + ssim) / (i + 1)

        res_step = '{}/{} step is {}\n'.format(round(p, 2), round(s, 4), step)
        print(res_step)

    return None


def deblur_real(path_model='', path_data=''):
    global args
    args = setup(args)
    args.noise_level = -1

    data_dic = get_real_path_list(path_data, mode='test')
    deblurer = evl(path_model=path_model, args=args)
    for step, data_path_list in data_dic.items():

        p, s = 0, 0
        for i in tqdm(range(len(data_path_list))):
            blur_path = data_path_list[i]
            sharp_path = blur_path.replace('/blur/', '/sharp/')

            blur = cv2.imread(blur_path, -1)
            sharp = cv2.imread(sharp_path, -1)
            sharp[deblurer.containedpoints==0] = 128

            estimation = deblurer(blur, theta=(step * 0.072))
            [psnr, ssim] = get_metric(estimation, sharp)

            p = (p * i + psnr) / (i + 1)
            s = (s * i + ssim) / (i + 1)

        res_step = '\n{}/{} step {}\n'.format(round(p, 2), round(s, 4), round(step * 0.072 / 0.18))
        print(res_step)

    return None


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='syn')
    parser.add_argument('--path_data', type=str, default='')
    parser.add_argument('--noise_level', type=float, default=0.01)
    parser.add_argument('--path_model', type=str, default='')
    opt = parser.parse_args()

    if opt.dataset=='syn':
        deblur_sny(path_model=opt.path_model, path_data=opt.path_data, noise_level=opt.noise_level)
    elif opt.dataset=='real':
        deblur_real(path_model=opt.path_model, path_data=opt.path_data)
    else:
        print('--dataset should be syn or real!')