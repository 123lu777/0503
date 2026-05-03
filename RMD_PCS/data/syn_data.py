import os, cv2, random, torch
import torch.utils.data as data
from data import common
import numpy as np


class syn_data(data.Dataset):
    def __init__(self, args, mode='train'):
        self.args = args
        self.mode = mode
        self.data_root = self.args.data_root
        self.train_step = [28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56]
        self.test_step = [28, 34, 40, 44, 50, 56]
        self.extension_list = ['bmp', 'png', 'jpg', 'pkl', 'npy']
        self.save_dir = os.path.join(args.save_dir, 'result_images', mode)
        self.testangle = 28
        self.noise_level = args.noise_level

        self.img_length = 320
        self.max_radius = self.img_length//2
        self.transformed_width = args.height
        self.is_rfft = args.is_rfft

        self.pc_mask = np.load('./pkl/pc_mask320.npy')

        self.datasets = {}
        if mode == 'train':
            self.init_train_datasets()
        if mode == 'test':
            self.init_test_datasets()

    def set_teststep(self, testangle):
        self.testangle = testangle
        return None

    def scan_file(self, root=None):
        data_list = []
        for sub, dirs, files in os.walk(root):
            if not dirs:
                file_list = []
                for f in files:
                    if f.split('.')[-1] in self.extension_list:
                        file_list.append(os.path.join(sub, f))
                data_list += file_list

        return data_list

    def init_train_datasets(self):
        img_list = self.scan_file(os.path.join(self.data_root, self.mode, 'blur'))
        train_list = []
        for path in img_list:
            step = int(path.split('step')[-1].split('_theta')[0])
            if step in self.train_step:
                train_list.append(path)
        self.datasets[self.mode] = train_list
        return None

    def init_test_datasets(self):
        img_list = self.scan_file(os.path.join(self.data_root, self.mode, 'blur'))
        for step in self.test_step:
            tmp_list = []
            for path in img_list:
                if (str(step) == path.split('step')[-1].split('_theta')[0]):
                    tmp_list.append(path)
            self.datasets[step] = tmp_list
        return None

    def Get_kernel_frequency(self, blur_theta, width=None, channels=3):
        width = self.transformed_width if width is None else width
        blur_path = int(width * blur_theta / (2*np.pi))
        kernel = torch.as_tensor(torch.zeros((1, width), device=torch.device('cpu')), dtype=torch.float32)
        kernel[0, -blur_path:] = 1 / float(blur_path)
        kernel = torch.fft.rfft(kernel) if self.is_rfft else torch.fft.fft(kernel)
        kernel = kernel.unsqueeze(0).repeat(channels, self.max_radius, 1).permute(0, 2, 1)

        return kernel

    def get_train_item(self, idx):
        # load train data
        blur_path = self.datasets['train'][idx]
        step = int(blur_path.split('step')[-1].split('_theta')[0])
        name = blur_path.split('/')[-1].split('_Interval')[0]
        sharp_path = blur_path.replace('/blur/', '/sharp/')

        blur = cv2.imread(blur_path, -1)
        sharp = cv2.imread(sharp_path, -1)
        ker_fft = self.Get_kernel_frequency(blur_theta=0.18*step*np.pi/180)

        [blur, sharp] = common.augment(*[blur, sharp])
        nl = random.uniform(0.005, 0.045) if self.noise_level<0 else self.noise_level
        blur = common.add_noise(blur, std=nl)
        sharp = sharp*self.pc_mask
        [blur, sharp] = common.np2tensor(*[blur, sharp])

        # save path
        relpath = name + '_step{}'.format(step) + '.bmp'
        sd = os.path.join(self.save_dir, 'theta_{}'.format(self.testangle))
        os.makedirs(sd, exist_ok=True)
        relpath = os.path.join(sd, relpath)
        return blur, sharp, 0, ker_fft, idx, relpath

    def get_test_item(self, idx):
        # load test data
        step = self.testangle
        blur_path = self.datasets[step][idx]
        name = blur_path.split('/')[-1].split('_Interval')[0]
        sharp_path = blur_path.replace('/blur/', '/sharp/')

        blur = cv2.imread(blur_path, -1)
        sharp = cv2.imread(sharp_path, -1)
        ker_fft = self.Get_kernel_frequency(blur_theta=0.18*step*np.pi/180)

        nl = 0.01 if self.noise_level<0 else self.noise_level
        blur = common.add_noise(blur, std=nl)
        sharp = sharp*self.pc_mask
        [blur, sharp] = common.np2tensor(*[blur, sharp])

        # save path
        relpath = name + '_step{}'.format(step) + '.bmp'
        sd = os.path.join(self.save_dir, 'theta_{}'.format(self.testangle))
        os.makedirs(sd, exist_ok=True)
        relpath = os.path.join(sd, relpath)
        return blur, sharp, 0, ker_fft, idx, relpath

    def __getitem__(self, idx):
        
        if self.mode == 'train':
            blur, sharp, not_used, kernel, idx, relpath = self.get_train_item(idx=idx)
        if self.mode == 'test':
            blur, sharp, not_used, kernel, idx, relpath = self.get_test_item(idx=idx)

        return blur, sharp, not_used, kernel, idx, relpath

    def __len__(self):
        if self.mode == 'train':
            return len(self.datasets[self.mode])
        if self.mode == 'test':
            return len(self.datasets[self.test_step[0]])

