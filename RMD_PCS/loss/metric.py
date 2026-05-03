# from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import torch
from torch import nn
import numpy as np
from torch.autograd import Variable

def _expand(img):
    if img.ndim < 4:
        img = img.expand([1] * (4-img.ndim) + list(img.shape))

    return img


class PSNR(nn.Module):
    def __init__(self):
        super(PSNR, self).__init__()

    def forward(self, im1, im2, data_range=None):
        # tensor input, constant output
        if isinstance(im2, (list, tuple)): # loss for list output
            im2 = im2[0]

        if data_range is None:
            data_range = 255 if im1.max() > 1 else 1

        se = (im1-im2)**2
        se = _expand(se)

        mse = se.mean(dim=list(range(1, se.ndim)))
        psnr = 10 * (data_range**2/mse).log10().mean()

        return psnr


class SSIM(nn.Module):
    def __init__(self, device_type='cpu', dtype=torch.float32):
        super(SSIM, self).__init__()

        self.device_type = device_type
        self.dtype = dtype      # SSIM in half precision could be inaccurate

        def _get_ssim_weight():
            truncate = 3.5
            sigma = 1.5
            r = int(truncate * sigma + 0.5)  # radius as in ndimage
            win_size = 2 * r + 1
            nch = 3

            weight = torch.Tensor([-(x - win_size//2)**2/float(2*sigma**2) for x in range(win_size)]).exp().unsqueeze(1)
            weight = weight.mm(weight.t())
            weight /= weight.sum()
            weight = weight.repeat(nch, 1, 1, 1)

            return weight

        self.weight = _get_ssim_weight().to(self.device_type, dtype=self.dtype, non_blocking=True)

    def forward(self, im1, im2, data_range=None):
        """Implementation adopted from skimage.metrics.structural_similarity
        Default arguments set to multichannel=True, gaussian_weight=True, use_sample_covariance=False
        """
        if isinstance(im2, (list, tuple)): # loss for list output
            im2 = im2[0]
        im1 = im1.to(self.device_type, dtype=self.dtype, non_blocking=True)
        im2 = im2.to(self.device_type, dtype=self.dtype, non_blocking=True)

        K1 = 0.01
        K2 = 0.03
        sigma = 1.5

        truncate = 3.5
        r = int(truncate * sigma + 0.5)  # radius as in ndimage
        win_size = 2 * r + 1

        im1 = _expand(im1)
        im2 = _expand(im2)

        nch = im1.shape[1]

        if im1.shape[2] < win_size or im1.shape[3] < win_size:
            raise ValueError(
                "win_size exceeds image extent.  If the input is a multichannel "
                "(color) image, set multichannel=True.")

        if data_range is None:
            data_range = 255 if im1.max() > 1 else 1

        def filter_func(img):   # no padding
            return nn.functional.conv2d(img, self.weight, groups=nch).to(self.dtype)
            # return torch.conv2d(img, self.weight, groups=nch).to(self.dtype)

        # compute (weighted) means
        ux = filter_func(im1)
        uy = filter_func(im2)

        # compute (weighted) variances and covariances
        uxx = filter_func(im1 * im1)
        uyy = filter_func(im2 * im2)
        uxy = filter_func(im1 * im2)
        vx = (uxx - ux * ux)
        vy = (uyy - uy * uy)
        vxy = (uxy - ux * uy)

        R = data_range
        C1 = (K1 * R) ** 2
        C2 = (K2 * R) ** 2

        A1, A2, B1, B2 = ((2 * ux * uy + C1,
                        2 * vxy + C2,
                        ux ** 2 + uy ** 2 + C1,
                        vx + vy + C2))
        D = B1 * B2
        S = (A1 * A2) / D

        # compute (weighted) mean of ssim
        mssim = S.mean()

        return mssim


class ssim_loss(nn.modules.loss._Loss):
    def __init__(self, device_type='cpu', dtype=torch.float32):
        super(ssim_loss, self).__init__()
        self.ssim = SSIM(device_type=device_type, dtype=dtype)

    def forward(self, input, target):
        return 1.0 - self.ssim(input, target)


class F_L2(nn.Module):
    def __init__(self):
        super(F_L2, self).__init__()

    def forward(self, blur, sharp):
        # blur_real, blur_imag = blur.real, blur.imag
        # sharp_real, sharp_imag = sharp.real, sharp.imag

        blur_real, blur_imag = blur[0], blur[1]
        sharp_real, sharp_imag = sharp[0], sharp[1]
        real_loss = (blur_real - sharp_real) ** 2
        imag_loss = (blur_imag - sharp_imag) ** 2

        loss = real_loss + imag_loss

        return torch.mean(loss)


class BE_L1(nn.Module):
    def __init__(self):
        super(BE_L1, self).__init__()

    def forward(self, blur, sharp):
        if isinstance(sharp, (list, tuple)): # loss for list output
            return torch.mean(torch.abs(blur-sharp[0])*sharp[1])
        else:
            return torch.mean(torch.abs(blur-sharp))


class FSL_1(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, sat=0.5):
        super(FSL_1, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.sat = sat

    def forward(self, blur, sharp):

        if isinstance(sharp, (list, tuple)): # loss for list output
            sharp = sharp[0]

        matrix_tmp = torch.sqrt((blur - sharp) ** 2) ** self.alpha
        matrix_tmp = matrix_tmp / matrix_tmp.max(-1).values.max(-1).values[:, :, None, None]

        matrix_tmp[torch.isnan(matrix_tmp)] = 0.0
        matrix_tmp = torch.clamp(matrix_tmp, min=0.0, max=1.0)
        matrix_tmp[matrix_tmp>=self.sat] = self.sat
        matrix_tmp = matrix_tmp / self.sat
        weight_matrix = matrix_tmp.clone().detach()

        assert weight_matrix.min().item() >= 0 and weight_matrix.max().item() <= 1, (
            'The values of space weight matrix should be in the range [0, 1], '
            'but got Min: %.10f Max: %.10f' % (weight_matrix.min().item(), weight_matrix.max().item()))

        distance = torch.abs(blur-sharp)
        loss = weight_matrix * distance * self.beta
        return torch.mean(loss)


class LFSL1(nn.Module):
    '''
    locally focal space loss; if ps<=0, return FSL_1
    '''
    def __init__(self, alpha=1.0, beta=1.0, sat=0.5, ps=8):
        super(LFSL1, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.sat = sat
        self.ps = int(ps)

    def forward(self, blur, sharp):

        if isinstance(sharp, (list, tuple)): # loss for list output
            sharp = sharp[0]

        if self.ps > 0:
            assert sharp.shape[-1]%self.ps==0 and sharp.shape[-2]%self.ps==0
            b, c, w, h = sharp.shape
            sharp = sharp.view(b, c, self.ps, int(w/self.ps), self.ps, int(h/self.ps)).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, int(w/self.ps), int(h/self.ps))
            blur = blur.view(b, c, self.ps, int(w/self.ps), self.ps, int(h/self.ps)).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, int(w/self.ps), int(h/self.ps))

        matrix_tmp = torch.sqrt((blur - sharp) ** 2) ** self.alpha
        matrix_tmp = matrix_tmp / matrix_tmp.max(-1).values.max(-1).values[:, :, None, None]

        matrix_tmp[torch.isnan(matrix_tmp)] = 0.0
        matrix_tmp = torch.clamp(matrix_tmp, min=0.0, max=1.0)
        matrix_tmp[matrix_tmp>=self.sat] = self.sat
        matrix_tmp = matrix_tmp / self.sat
        weight_matrix = matrix_tmp.clone().detach()

        assert weight_matrix.min().item() >= 0 and weight_matrix.max().item() <= 1, (
            'The values of space weight matrix should be in the range [0, 1], '
            'but got Min: %.10f Max: %.10f' % (weight_matrix.min().item(), weight_matrix.max().item()))

        distance = torch.abs(blur-sharp)
        loss = weight_matrix * distance * self.beta
        return torch.mean(loss)



class MSL_L1(nn.Module):
    def __init__(self):
        super(MSL_L1, self).__init__()

    def forward(self, blur_list, sharp_list, weight_list):
        loss = torch.mean(torch.abs(blur_list[0]-sharp_list[0])) * weight_list[0]
        for i in range(1, range(len(blur_list))):
            loss += torch.mean(torch.abs(blur_list[i]-sharp_list[i])) * weight_list[i]
        return loss