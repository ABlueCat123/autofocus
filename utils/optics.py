"""
光学物理计算工具：OTF解析公式、PSF生成、物理距离计算
"""
import numpy as np
import torch
import torch.nn.functional as F


def defocus_otf(fx: np.ndarray, fy: np.ndarray, dz: float,
                wavelength: float = 0.55, NA: float = 0.75,
                n: float = 1.0) -> np.ndarray:
    """
    计算离焦光学传递函数 (OTF) 的解析近似
    基于Hopkins离焦模型：OTF(f; Δz) ≈ OTF_infocus(f) · sinc(π·W20·ρ²)
    其中 W20 = Δz·n·(1 - sqrt(1 - (NA/n)²)) ≈ Δz·NA²/(2n) 为离焦像差系数

    参数:
        fx, fy: 空间频率网格 (cycles/μm)
        dz: 离焦量 (μm)
        wavelength: 波长 (μm)
        NA: 数值孔径
        n: 介质折射率
    返回:
        otf: 复数OTF数组
    """
    # 截止频率
    f_cutoff = 2.0 * NA / wavelength
    rho = np.sqrt(fx ** 2 + fy ** 2) / f_cutoff  # 归一化频率
    rho = np.clip(rho, 0, 1)

    # 在焦OTF（衍射极限，圆形孔径近似）
    # H_infocus(ρ) = (2/π)(arccos(ρ) - ρ√(1-ρ²))，ρ ∈ [0,1]
    otf_infocus = np.where(
        rho < 1.0,
        (2.0 / np.pi) * (np.arccos(rho) - rho * np.sqrt(1.0 - rho ** 2)),
        0.0
    )

    # 离焦像差系数 W20 (波长单位)
    W20 = dz * n * (1.0 - np.sqrt(1.0 - (NA / n) ** 2)) / wavelength

    # 离焦调制：sinc衰减
    phase_arg = np.pi * W20 * rho ** 2
    defocus_mod = np.sinc(W20 * rho ** 2)  # np.sinc(x) = sin(πx)/(πx)

    otf = otf_infocus * defocus_mod
    return otf


def generate_psf(size: int, dz: float, pixel_size: float = 0.1,
                 wavelength: float = 0.55, NA: float = 0.75,
                 n: float = 1.0) -> np.ndarray:
    """
    通过OTF的逆傅里叶变换生成点扩散函数 (PSF)

    参数:
        size: PSF图像尺寸（像素）
        dz: 离焦量 (μm)
        pixel_size: 像素尺寸 (μm)
        wavelength, NA, n: 光学参数
    返回:
        psf: 归一化的PSF数组，形状 (size, size)
    """
    # 空间频率网格
    freq = np.fft.fftfreq(size, d=pixel_size)
    fx, fy = np.meshgrid(freq, freq)

    # 计算OTF
    otf = defocus_otf(fx, fy, dz, wavelength, NA, n)

    # 逆FFT得到PSF
    psf = np.fft.ifft2(np.fft.ifftshift(otf)).real
    psf = np.fft.fftshift(psf)

    # 确保非负并归一化
    psf = np.maximum(psf, 0)
    psf_sum = psf.sum()
    if psf_sum > 0:
        psf /= psf_sum

    return psf


def apply_psf_blur(image: np.ndarray, dz: float, pixel_size: float = 0.1,
                   wavelength: float = 0.55, NA: float = 0.75,
                   n: float = 1.0) -> np.ndarray:
    """
    用PSF卷积模拟离焦模糊（频域实现）

    参数:
        image: 清晰图像 (H, W)，值域[0,1]
        dz: 离焦量 (μm)
        其余为光学参数
    返回:
        blurred: 模糊后图像
    """
    H, W = image.shape
    size = max(H, W)

    # 频域卷积
    freq_x = np.fft.fftfreq(W, d=pixel_size)
    freq_y = np.fft.fftfreq(H, d=pixel_size)
    fx, fy = np.meshgrid(freq_x, freq_y)

    otf = defocus_otf(fx, fy, dz, wavelength, NA, n)

    # 频域相乘
    img_fft = np.fft.fft2(image)
    blurred_fft = img_fft * otf
    blurred = np.fft.ifft2(blurred_fft).real

    # 裁剪到有效值范围
    blurred = np.clip(blurred, 0, 1)
    return blurred


def apply_psf_blur_torch(image: torch.Tensor, dz: float,
                         pixel_size: float = 0.1, wavelength: float = 0.55,
                         NA: float = 0.75, n: float = 1.0) -> torch.Tensor:
    """
    PyTorch版本的PSF模糊（支持batch和GPU）

    参数:
        image: (B, 1, H, W) 或 (1, H, W) 张量
        dz: 离焦量 (μm)
    返回:
        blurred: 同shape张量
    """
    squeeze = False
    if image.dim() == 3:
        image = image.unsqueeze(0)
        squeeze = True

    B, C, H, W = image.shape

    # 生成PSF并转为卷积核
    psf = generate_psf(max(H, W), dz, pixel_size, wavelength, NA, n)

    # 裁剪PSF到合理kernel size（取中心区域）
    ksize = min(31, max(H, W))
    center = max(H, W) // 2
    half_k = ksize // 2
    psf_crop = psf[center - half_k:center + half_k + 1,
                    center - half_k:center + half_k + 1]
    psf_crop = psf_crop / (psf_crop.sum() + 1e-10)

    kernel = torch.from_numpy(psf_crop).float().to(image.device)
    kernel = kernel.unsqueeze(0).unsqueeze(0)  # (1, 1, kH, kW)

    # 逐通道卷积
    pad = half_k
    blurred = F.conv2d(image, kernel.expand(C, -1, -1, -1),
                       padding=pad, groups=C)
    blurred = torch.clamp(blurred, 0, 1)

    if squeeze:
        blurred = blurred.squeeze(0)
    return blurred


def compute_otf_energy(dz: float, wavelength: float = 0.55,
                       NA: float = 0.75, n: float = 1.0,
                       num_samples: int = 100) -> float:
    """
    计算给定离焦量下的OTF能量（用于物理损失L_OTF的target）
    E(Δz) = ∫∫ |OTF(fx,fy; Δz)|² dfx dfy

    参数:
        dz: 离焦量 (μm)
        num_samples: 频率采样点数
    返回:
        energy: OTF能量（标量）
    """
    f_cutoff = 2.0 * NA / wavelength
    freq = np.linspace(-f_cutoff, f_cutoff, num_samples)
    fx, fy = np.meshgrid(freq, freq)

    otf = defocus_otf(fx, fy, dz, wavelength, NA, n)
    energy = np.sum(np.abs(otf) ** 2) * (2 * f_cutoff / num_samples) ** 2
    return float(energy)


def physical_distance(z1: float, z2: float) -> float:
    """计算Z轴物理距离 |Δz|"""
    return abs(z1 - z2)


def z_to_otf_energy_curve(z_positions: np.ndarray, wavelength: float = 0.55,
                          NA: float = 0.75, n: float = 1.0) -> np.ndarray:
    """
    计算一组z位置对应的OTF能量曲线（用于可视化和target生成）

    参数:
        z_positions: z位置数组 (μm)
    返回:
        energies: 对应的OTF能量数组
    """
    energies = np.array([compute_otf_energy(z, wavelength, NA, n)
                         for z in z_positions])
    return energies
