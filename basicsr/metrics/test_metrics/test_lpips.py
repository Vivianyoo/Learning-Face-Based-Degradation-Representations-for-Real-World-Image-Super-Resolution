import torch
import numpy as np
import lpips
from torchvision.transforms.functional import gaussian_blur

# 参数设置
batch_size = 4    # 批次大小
channels = 3      # 图像通道数（RGB）
height = 256      # 图像高度
width = 256       # 图像宽度

# 生成模拟数据
def generate_mock_data(noise_level=0.1, blur_radius=1.0):
    # 生成真实高清图像（hr）：随机噪声 + 高斯模糊模拟自然图像
    hr = torch.rand(batch_size, channels, height, width)  # [0,1]范围
    hr = gaussian_blur(hr, kernel_size=5, sigma=blur_radius)  # 高斯模糊

    # 生成超分辨率结果（sr）：
    # 方案1：添加噪声模拟低质量重建
    sr_noise = hr + noise_level * torch.randn_like(hr)
    sr_noise = torch.clamp(sr_noise, 0, 1)  # 限制到[0,1]

    # 方案2：更模糊的版本模拟细节丢失
    sr_blur = gaussian_blur(hr, kernel_size=9, sigma=blur_radius*2)

    # 方案3：完美重建（用于验证LPIPS=0）
    sr_perfect = hr.clone()

    return sr_noise, sr_blur, sr_perfect, hr

# 生成数据（选择噪声和模糊程度）
sr_noise, sr_blur, sr_perfect, hr = generate_mock_data(noise_level=0.2, blur_radius=1.5)



# 初始化LPIPS模型
loss_fn = lpips.LPIPS(net='alex', version='0.1')

# 数据归一化到[-1,1]
def normalize(x):
    return (x * 2) - 1

sr_noise = normalize(sr_noise)
sr_blur = normalize(sr_blur)
sr_perfect = normalize(sr_perfect)
hr = normalize(hr)

# 计算三种情况的LPIPS
distance_noise = loss_fn(sr_noise, hr)
distance_blur = loss_fn(sr_blur, hr)
distance_perfect = loss_fn(sr_perfect, hr)

print(f"Noisy SR LPIPS: {distance_noise.mean().item():.4f}")  # 预期值 ~0.3-0.6
print(f"Blurry SR LPIPS: {distance_blur.mean().item():.4f}")   # 预期值 ~0.2-0.4
print(f"Perfect SR LPIPS: {distance_perfect.mean().item():.4f}")  # 预期值 ~0.000X
