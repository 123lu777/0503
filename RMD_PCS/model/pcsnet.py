import torch, kornia, cv2
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, activation=None, padding=None):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2 if padding==None else padding

        layers = list()
        layers.append(nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        if activation is not None:
            layers.append(activation)
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class ResBlock(nn.Module):
    def __init__(self, in_channel, out_channel, activation=nn.ReLU(inplace=True), norm=True):
        super(ResBlock, self).__init__()
        self.main = nn.Sequential(
            BasicConv(in_channel, out_channel, kernel_size=3, stride=1, activation=activation, norm=norm),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1)
        )

    def forward(self, x):
        return self.main(x) + x


class ResBlock_fft(nn.Module):
    def __init__(self, n_feats, activation=nn.ReLU(inplace=True), norm_fft='backward'):
        super(ResBlock_fft, self).__init__()
        self.norm_fft = norm_fft

        self.main = ResBlock(in_channel=n_feats, out_channel=n_feats, activation=activation)
        self.real = nn.Sequential(
            BasicConv(n_feats, n_feats, kernel_size=1, stride=1, activation=activation),
            BasicConv(n_feats, n_feats, kernel_size=1, stride=1)
        )
        self.imag = nn.Sequential(
            BasicConv(n_feats, n_feats, kernel_size=1, stride=1, activation=activation),
            BasicConv(n_feats, n_feats, kernel_size=1, stride=1)
        )

    def forward(self, x):
        x = self.main(x)
        y = torch.fft.rfft2(x, norm=self.norm_fft)
        y_real, y_imag = y.real, y.imag
        y_real, y_imag = self.real(y_real), self.imag(y_imag)
        y_ri = torch.complex(y_real, y_imag)
        y_ri = torch.fft.irfft2(y_ri, s=(x.shape[2], x.shape[3]), norm=self.norm_fft)
        return y_ri


class Up_conv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3, ratio=2):
        super(Up_conv, self).__init__()

        modules = [
            BasicConv(in_channel, out_channel*ratio*ratio, kernel_size=kernel_size, stride=1),
            nn.PixelShuffle(ratio)
        ]

        self.main = nn.Sequential(*modules)

    def forward(self, x):
        return self.main(x)


class scale_layers(nn.Module):
    def __init__(self, n_feats, activation=nn.ReLU(inplace=True), num_basic=3):
        super(scale_layers, self).__init__()
        self.main = nn.ModuleList([
            ResBlock(n_feats,n_feats,activation=activation) for _ in range(num_basic-1)
            ])
        self.main.append(ResBlock_fft(n_feats,activation=activation))
    
    def forward(self, x):
        for i in range(len(self.main)):
            x = self.main[i](x)
        return x

class Denoise_module(nn.Module):
    def __init__(self,in_channel, out_channel, n_feats, num_basic=3, activation=nn.ReLU(inplace=True), norm=True):
        super(Denoise_module, self).__init__()

        inner_ch1 = n_feats
        inner_ch2 = n_feats

        self.strade_layers = nn.ModuleList([
            BasicConv(n_feats, inner_ch1, kernel_size=3, activation=activation, stride=2),
            Up_conv(inner_ch1, n_feats, kernel_size=3, ratio=2),
            BasicConv(inner_ch1, inner_ch2, kernel_size=3, activation=activation, stride=2),
            Up_conv(inner_ch2, inner_ch1, kernel_size=3, ratio=2)
        ])

        self.layers0 = BasicConv(in_channel, n_feats, kernel_size=3, activation=activation, stride=1)
        self.layers_1 = BasicConv(n_feats, out_channel, kernel_size=3, activation=None, stride=1)

        self.layers1 = scale_layers(n_feats=n_feats, activation=activation, num_basic=num_basic)
        self.layers2 = scale_layers(n_feats=n_feats, activation=activation, num_basic=num_basic)
        self.layers3 = scale_layers(n_feats=n_feats, activation=activation, num_basic=num_basic)
        self.layers4 = scale_layers(n_feats=n_feats, activation=activation, num_basic=num_basic)
        self.layers5 = scale_layers(n_feats=n_feats, activation=activation, num_basic=num_basic)
        self.layers6 = scale_layers(n_feats=n_feats, activation=activation, num_basic=num_basic)

    def forward(self, x):
        x = self.layers0(x)
        x = self.layers1(x)
        x_1 = self.strade_layers[0](x)
        x_1 = self.layers2(x_1)
        x_2 = self.strade_layers[2](x_1)
        x_2 = self.layers3(x_2)

        out = self.layers4(x_2)
        out = self.strade_layers[3](out)
        out = self.layers5(out + x_1)
        out = self.strade_layers[1](out)
        out = self.layers6(out + x)
        out = self.layers_1(out)
        return out


class Cpt_correction(nn.Module):
    def __init__(self, in_channel, out_channel, n_feats, num_basic=3, activation=nn.ReLU(inplace=True), norm=True):
        super(Cpt_correction, self).__init__()

        self.layers0 = BasicConv(in_channel, n_feats, kernel_size=3, activation=activation, stride=1)
        self.layers1 = BasicConv(n_feats, out_channel, kernel_size=3, activation=None, stride=1)
        self.main = nn.Sequential(*[ResBlock(n_feats,n_feats,activation=activation,norm=norm) for _ in range(num_basic)])

    def forward(self, x):
        x0 = self.layers0(x)
        x0 = self.main(x0)
        return  self.layers1(x0)+ x


class Pct_correction(nn.Module):
    def __init__(self, in_channel, out_channel, n_feats, num_basic=3, activation=nn.ReLU(inplace=True)):
        super(Pct_correction, self).__init__()

        self.layers0 = BasicConv(in_channel, n_feats, kernel_size=3, activation=activation, stride=1)
        self.layers_1 = BasicConv(n_feats, out_channel, kernel_size=3, activation=None, stride=1)
        self.main = nn.Sequential(*[ResBlock(n_feats,n_feats,activation=activation,norm=False) for _ in range(num_basic)])

    def forward(self, x):
        x0 = self.layers0(x)
        x0 = self.main(x0)
        return self.layers_1(x0) + x


class ftfcnn(nn.Module):
    def __init__(self, args):
        super(ftfcnn, self).__init__()

        self.device=torch.device(args.device_type)
        self.stage_num = args.pfv2_stage_num
        n_feats = 32
        self.transformed_width = args.height
        self.is_rfft = args.is_rfft
        self.ftf_version = args.save_dir
        self.padding = args.padding_z
        self.noise_level = args.noise_level

        self.img_length = 320
        self.img_size = (self.img_length, self.img_length)
        self.center = (int(self.img_length / 2),  int(self.img_length / 2))
        self.max_radius = self.img_length//2

        para = 0.3 if self.noise_level<0 else self.noise_level * 10
        self.para_list = [0.05] + [para] * self.stage_num
        self.data_type = torch.float32
        self.mapx, self.mapy = self.build_map()
        self.mapx_tensor = torch.tensor(self.mapx, device=self.device, dtype=self.data_type).unsqueeze(0)
        self.mapy_tensor = torch.tensor(self.mapy, device=self.device, dtype=self.data_type).unsqueeze(0)

        self.imapx, self.imapy = self.ibuild_map()
        self.imapx_tensor = torch.tensor(self.imapx, device=self.device, dtype=self.data_type).unsqueeze(0)
        self.imapy_tensor = torch.tensor(self.imapy, device=self.device, dtype=self.data_type).unsqueeze(0)

        # main body
        self.denoise_list = nn.ModuleList([
            Denoise_module(in_channel=3*(i + 1), out_channel=3, n_feats=n_feats) for i in range( self.stage_num)
            ])

        self.cpt_list = nn.ModuleList([
            Cpt_correction(in_channel=3, out_channel=3, n_feats=n_feats) for i in range( self.stage_num)
            ])

        self.offset = Pct_correction(in_channel=3, out_channel=3, n_feats=n_feats, num_basic=6)

    def build_map(self, center=None, max_radius=None, height=None):

        center = self.center if center is None else center
        max_radius = self.max_radius if max_radius is None else max_radius
        h = self.transformed_width if height is None else height
        w = max_radius
        dsize = (h, w)

        mapx = np.zeros(dsize, dtype=np.float32)
        mapy = np.zeros(dsize, dtype=np.float32)

        Kangle = (2 * np.pi) / h
        
        rhos = np.zeros((w,))
        Kmag = max_radius / w
        for rho in range(0, w):
            rhos[rho] = rho * Kmag

        for phi in range(0, h):
            KKy = Kangle * phi
            cp = np.cos(KKy)
            sp = np.sin(KKy)
            for rho in range(0, w):
                x = rhos[rho] * cp + center[1]
                y = rhos[rho] * sp + center[0]
                mapx[phi, rho] = x
                mapy[phi, rho] = y
        return mapx, mapy

    def ibuild_map(self, dsize=None, max_radius=None, center=None, src_size=None):

        center = self.center if center is None else center
        max_radius = self.max_radius if max_radius is None else max_radius
        dsize = self.img_size if dsize is None else dsize
        src_size = (self.transformed_width, self.max_radius) if src_size is None else src_size
        w = dsize[1]
        h = dsize[0]

        angle_border = 1

        ssize_w = src_size[1]
        ssize_h = src_size[0]

        mapx = np.zeros(dsize, dtype=np.float32)
        mapy = np.zeros(dsize, dtype=np.float32)

        Kangle = 2 * np.pi / ssize_h
        Kmag = max_radius / ssize_w

        bufx = np.zeros(w, dtype=np.float32)
        bufy = np.zeros(w, dtype=np.float32)

        for x in range(0, w):
            bufx[x] = x - center[1]
        
        for y in range(0, h):
            for x in range(0, w):
                bufy[x] = y - center[0]
            bufp, bufa = cv2.cartToPolar(bufx, bufy, angleInDegrees=False)
            for x in range(0, w):
                rho = bufp[x] / Kmag
                phi = bufa[x] / Kangle
                mapx[y, x] = rho
                mapy[y, x] = phi + angle_border
        return mapx, mapy

    def Cart2PolarTensor(self, img_tensor):
        img_tensor = img_tensor.type(self.data_type).to(device=self.device)
        return kornia.geometry.transform.remap(img_tensor, self.mapx_tensor, self.mapy_tensor, align_corners=True)

    def Polar2CartTensor(self, img_tensor):
        img_tensor = img_tensor.type(self.data_type).to(device=self.device)
        img_tensor = F.pad(img_tensor, pad=[0, 0, 1, 1], mode='circular')
        return kornia.geometry.transform.remap(img_tensor, self.imapx_tensor, self.imapy_tensor, align_corners=True)

    def inv_module(self, G_fft, H_fft, p_mu, z_polar=None, q_polar=None):

        Z_fft = 0 if z_polar is None else torch.fft.rfft(z_polar, dim=-2)
        Q_fft = 0 if q_polar is None else torch.fft.rfft(q_polar, dim=-2)

        F_fft = (torch.conj(H_fft) * (G_fft + Q_fft) + Z_fft * p_mu) / (torch.pow(torch.abs(H_fft), 2) + p_mu)
        F_ifft = torch.fft.irfft(F_fft, dim=-2) if self.is_rfft else torch.fft.fft(F_fft, dim=-2)
        return torch.abs(F_ifft)

    def get_qinput(self, G_fft, H_fft, f_polar):
        F_fft = torch.fft.rfft(f_polar, dim=-2) if self.is_rfft else torch.fft.fft(f_polar, dim=-2)
        q_ifft = torch.fft.irfft(H_fft * F_fft - G_fft, dim=-2) if self.is_rfft else torch.fft.fft(H_fft * F_fft - G_fft, dim=-2)
        return torch.abs(q_ifft)

    def forward(self, data):
        blur, H_real, H_imag = data[0], data[1], data[2]
        blur = blur / 255.0
        g_polar = self.Cart2PolarTensor(img_tensor=blur)
        G_fft = torch.fft.rfft(g_polar, dim=-2) if self.is_rfft else torch.fft.fft(g_polar, dim=-2)
        H_fft = torch.complex(H_real, H_imag)
        z_padding = 12

        # stage 0
        z, q = None, None
        f = self.inv_module(G_fft=G_fft, H_fft=H_fft, p_mu=self.para_list[0], z_polar=z, q_polar=q)
        f_skip = f

        # main updata
        for i in range(self.stage_num):

            # denoising
            if self.padding:
                z = F.pad(f_skip, pad=[0, 0, z_padding, z_padding], mode='circular')
                z = self.denoise_list[i](z)
                z = F.pad(z, pad=[0, 0, -z_padding, -z_padding])
            else:
                z = self.denoise_list[i](f_skip)

            # updata q
            q = self.get_qinput(G_fft=G_fft, H_fft=H_fft, f_polar=f)
            q = self.cpt_list[i](q)

            # inversion module
            f = self.inv_module(G_fft=G_fft, H_fft=H_fft, p_mu=self.para_list[i+1], z_polar=z, q_polar=q)
            f = torch.clip(f, 0.0, 1.0)
            f_skip = torch.cat((f_skip, f), dim=1)

        f_real = self.Polar2CartTensor(f)

        # offet module
        f_real = self.offset(f_real)

        return f_real * 255.0


def build_model(args):
    return ftfcnn(args)
