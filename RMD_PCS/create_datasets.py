import argparse, cv2, os, copy, torch, random, math
import numpy as np
from tqdm import tqdm
from torch.nn import functional as F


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


def verify_img_shape(img):

    if img.shape[0] == img.shape[1]:
        return img

    new_axis = True if len(img.shape) == 2 else False
    img = np.expand_dims(img, 2) if new_axis else img

    height, width = img.shape[0], img.shape[1]
    margin = int(np.abs(height - width) / 2)
    if height > width:
        res = img[margin: width + margin - 1, 0: width - 1, :]
    else:
        res = img[0 : height - 1, margin: height + margin - 1, :]

    res = np.squeeze(res, 2) if new_axis else res
    return res


def rotate_img(sharp, angle=0.1, shift_x=0, shift_y=0, use_cuda=False):

    batch_size = 1
    device = torch.device('cuda') if use_cuda else torch.device('cpu')
    transform_matrix = torch.tensor([
        [math.cos(angle), math.sin(-angle), shift_x / sharp.shape[-1]],
        [math.sin(angle), math.cos(angle), shift_y / sharp.shape[-1]]], device=device)
    transform_matrix = transform_matrix.unsqueeze(0).repeat(batch_size, 1, 1)
    grid = F.affine_grid(transform_matrix, sharp.shape, align_corners=True)
    output = F.grid_sample(sharp, grid, mode='bilinear', align_corners=True)

    return output


def rotary_motion_blurring(sharp, blur_angle_min=5.0, blur_angle_max=11.0, use_cuda=False, interval_blur_angle=-1,
        save_sharp_root='./rotary_sharp/', save_blur_root='./rotary_blur/', blur_angle_resolution_scale=1.0,
        img_name='123', shift=-1, shift_frequency=5):

    os.makedirs(save_sharp_root, exist_ok=True)
    os.makedirs(save_blur_root, exist_ok=True)

    sharp = verify_img_shape(sharp)
    assert sharp.shape[0] == sharp.shape[1]
    length_side = sharp.shape[0]

    sharp_save = copy.deepcopy(sharp)
    padding_size = int(sharp.shape[0] * (math.sqrt(2) - 1) / 2)
    new_axis = True if len(sharp.shape) == 2 else False
    sharp = np.expand_dims(sharp, 2) if new_axis else sharp

    sharp = torch.tensor(sharp, dtype=torch.float32).unsqueeze(0)
    sharp = sharp.cuda() if use_cuda else sharp
    sharp = sharp.permute(0, 3, 1, 2)
    sharp = F.pad(input=sharp, pad=[padding_size] * 4, mode='constant', value=0)

    interval = round(360 / ( length_side * math.pi ) * blur_angle_resolution_scale, 2)
    interval_blur_angle = interval_blur_angle if interval_blur_angle>0 else interval
    angle_sample_number = int(blur_angle_max / interval_blur_angle + 1)

    res = rotate_img(sharp=sharp, angle=0, shift_x=0, shift_y=0, use_cuda=use_cuda)
    for id in range(1, angle_sample_number + 1):

        # the shake of the rotating platform
        if (shift > 0) and (id % shift_frequency == 0):
            shift_x = random.randint(-1 * shift, shift)
            shift_y = random.randint(-1 * shift, shift)
            # print('shift_x is {}; shift_y is {}'.format(shift_x, shift_y))
        else:
            shift_x = 0
            shift_y = 0

        # rotate
        rotary_tmp = rotate_img(sharp=sharp, angle=(id * interval_blur_angle) / 180 * math.pi, 
                                    shift_x=shift_x, shift_y=shift_y, use_cuda=use_cuda)
        res = (res * id + rotary_tmp) / (id + 1)

        # save
        if id * interval_blur_angle >= blur_angle_min:
            res_save = F.pad(input=res, pad=[-1 * padding_size] * 4, mode='constant', value=0) # remove padding
            res_save = res_save[0, :, :, :].permute(1, 2, 0)
            res_save = torch.squeeze(res_save, dim=2) if new_axis else res_save
            res_save = res_save.detach().cpu().float().numpy() if use_cuda else res_save.numpy()
            save_name = '{}_Interval{}_step{}_theta{}.bmp'.format(img_name, interval_blur_angle, id, 
                                round(id * interval_blur_angle, 2))
            blur_save_name = os.path.join(save_blur_root, save_name)
            sharp_save_name = os.path.join(save_sharp_root, save_name)
            cv2.imwrite(blur_save_name, res_save.clip(0, 255).astype(np.uint8))
            cv2.imwrite(sharp_save_name, sharp_save.clip(0, 255).astype(np.uint8))

    return None


def rotary_motion_sigle_blurring(sharp, blur_angle=5.04, use_cuda=False, interval_blur_angle=-1,
        blur_angle_resolution_scale=1.0, shift=-1, shift_frequency=5):

    sharp = verify_img_shape(sharp)
    assert sharp.shape[0] == sharp.shape[1]
    length_side = sharp.shape[0]

    sharp_save = copy.deepcopy(sharp)
    padding_size = int(sharp.shape[0] * (math.sqrt(2) - 1) / 2)
    new_axis = True if len(sharp.shape) == 2 else False
    sharp = np.expand_dims(sharp, 2) if new_axis else sharp

    sharp = torch.tensor(sharp, dtype=torch.float32).unsqueeze(0)
    sharp = sharp.cuda() if use_cuda else sharp
    sharp = sharp.permute(0, 3, 1, 2)
    sharp = F.pad(input=sharp, pad=[padding_size] * 4, mode='constant', value=0)

    interval = round(360 / ( length_side * math.pi ) * blur_angle_resolution_scale, 2)
    interval_blur_angle = interval_blur_angle if interval_blur_angle>0 else interval
    angle_sample_number = int(blur_angle / interval_blur_angle + 1)

    res = rotate_img(sharp=sharp, angle=0, shift_x=0, shift_y=0, use_cuda=use_cuda)
    for id in range(1, angle_sample_number + 1):

        # the shake of the rotating platform
        if (shift > 0) and (id % shift_frequency == 0):
            shift_x = random.randint(-1 * shift, shift)
            shift_y = random.randint(-1 * shift, shift)
            # print('shift_x is {}; shift_y is {}'.format(shift_x, shift_y))
        else:
            shift_x = 0
            shift_y = 0

        # rotate
        rotary_tmp = rotate_img(sharp=sharp, angle=(id * interval_blur_angle) / 180 * math.pi, 
                                    shift_x=shift_x, shift_y=shift_y, use_cuda=use_cuda)
        res = (res * id + rotary_tmp) / (id + 1)

        # save
        if id * interval_blur_angle >= blur_angle:
            res_save = F.pad(input=res, pad=[-1 * padding_size] * 4, mode='constant', value=0) # remove padding
            res_save = res_save[0, :, :, :].permute(1, 2, 0)
            res_save = torch.squeeze(res_save, dim=2) if new_axis else res_save
            res_save = res_save.detach().cpu().float().numpy() if use_cuda else res_save.numpy()
            res_save = res_save.clip(0, 255).astype(np.uint8)
            break

    return res_save, id * interval_blur_angle



def create_BSDS(data_root, save_root, mode ='train', img_size=330):

    use_cuda = False
    sigle_channel = False

    save_root = os.path.join(save_root, mode)
    save_blur_root = os.path.join(save_root, 'blur')
    save_sharp_root = os.path.join(save_root, 'sharp')

    bsds_list = scan_file(os.path.join(data_root, mode))

    for i in tqdm(range(len(bsds_list))):
        img_path = bsds_list[i]
        img_name = img_path.split('/')[-1].split('.')[0]

        sharp = cv2.imread(img_path, -1)
        sharp = sharp[:, :, 0] if sigle_channel else sharp

        if sharp.shape[0] == 481:
            sharp = sharp[81:401, 1:] if sigle_channel else sharp[81:401, 1:, :]
        else:
            sharp = sharp[1:, 81:401] if sigle_channel else sharp[1:, 81:401, :]

        sharp = cv2.resize(sharp, (img_size, img_size)) if img_size>0 else sharp

        rotary_motion_blurring(sharp=sharp, blur_angle_min=5.04, blur_angle_max=10.08, interval_blur_angle=0.18,
            use_cuda=use_cuda, blur_angle_resolution_scale=0.5, save_sharp_root=save_sharp_root,
            save_blur_root=save_blur_root, img_name=img_name)

    return None


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='')
    parser.add_argument('--save_root', type=str, default='')
    opt = parser.parse_args()

    print('---------- Creating synthetic rotary motion blur datasets ----------\n')
    print('---------- Creating training datasets ----------\n')
    create_BSDS(data_root=opt.data_root, save_root=opt.save_root, mode='train', img_size=320)
    print('---------- Creating testing datasets ----------\n')
    create_BSDS(data_root=opt.data_root, save_root=opt.save_root, mode='test', img_size=320)
