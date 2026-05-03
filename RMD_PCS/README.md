# An End-to-end Network for Rotary Motion Deblurring in The Polar Coordinate System


## Overview
Non-blind rotary motion deblurring (RMD) aims to restore a latent image from its blurred one. Since the integration path of rotary motion blurring (RMB) is a circle, RMD is modeled as a usual motion deblurring in the polar coordinate system (PCS). However, existing PCS-based methods use hand-designed image priors and are limited by transformation errors, including Cartesian-to-Polar transformation (CPT) error and Polar-to-Cartesian transformation (PCT) error. In this paper, we analyze the impact of transformation errors and propose a novel end-to-end network, which introduces the convolutional neural network (CNN) to learn image priors. Specifically, taking CPT error into consideration, we construct the degradation model and solve it in an unrolling way, effectively reducing the ringing artifacts. As for PCT error, we develop a PCT error Correction Module (PCM) to reconstruct the lost details and textures.
## Datasets
### Synthetic rotary motion blur datasets
We use BSDS500 ([Baidu Netdisk](https://pan.baidu.com/s/1MGoNMQJd2auIfLObrT9YTQ?pwd=rmbd) or [Google drive](https://drive.google.com/file/d/1fZIkxHV_DB0ZZ-D3u7RtNzahkPwD76Ua/view?usp=sharing))  datasets as the ground truth images to generate synthetic rotary motion burring datasets (S-RMBD). Run the following code:
```
python create_datasets.py --data_root /path/to/BSDS500 --save_root /path/to/S-RMBD/
```
### Real-world rotary motion blur datasets
Real-world rotary motion blur datasets (R-RMBD) can be downloaded from [Baidu Netdisk](https://pan.baidu.com/s/1XSLMNu6mA_UNeEb6manJpg?pwd=rmbd) or [Google drive](https://drive.google.com/file/d/1W_W2z86UBhrS7-a-GWnSMpB6jF5StRgF/view?usp=sharing).

### Training
To train S-RMBD, run the following code:
```
python main.py --data_root /path/to/S-RMBD/ --dataset syn_data
```
To train R-RMBD, run the following code:
```
python main.py --data_root /path/to/R-RMBD/ --dataset real_data
```
### Evaluation
Models can be downloaded from [Baidu Netdisk](https://pan.baidu.com/s/1Dy_pi4ODsx0ePboaFJrNKA?pwd=rmbd) or [Google drive](https://drive.google.com/file/d/1D-BOFcCjwQI0sA3SVC_VkCVgd9UJMmcS/view?usp=sharing).
To evaluate a synthetic rotary motion bur image, run the following code:
```
python evl.py --dataset syn --path_model /path/to/model.pt
```
To evaluate a real-world rotary motion bur image, run the following code:
```
python evl.py --dataset real --path_model /path/to/real.pt
```

### Acknowledgements
https://github.com/SeungjunNah/DeepDeblur-PyTorch