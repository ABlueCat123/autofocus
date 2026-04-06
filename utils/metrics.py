"""
评价指标计算：清晰度指标和RL评估指标
"""
import numpy as np
import torch


# ============================================================
# 图像清晰度指标（Focus Measure）
# ============================================================

def brenner_gradient(image: np.ndarray) -> float:
    """
    Brenner梯度清晰度指标
    FM = Σ (I(x+2,y) - I(x,y))²

    参数:
        image: 灰度图像 (H, W)，值域任意
    返回:
        清晰度分数（越大越清晰）
    """
    if image.ndim == 3:
        image = image.mean(axis=-1)
    diff = image[:, 2:] - image[:, :-2]
    return float(np.sum(diff ** 2))


def laplacian_variance(image: np.ndarray) -> float:
    """
    拉普拉斯方差清晰度指标
    使用3×3拉普拉斯核卷积后取方差

    参数:
        image: 灰度图像 (H, W)
    返回:
        清晰度分数
    """
    if image.ndim == 3:
        image = image.mean(axis=-1)

    # 3×3 拉普拉斯核
    kernel = np.array([[0, 1, 0],
                       [1, -4, 1],
                       [0, 1, 0]], dtype=np.float64)

    from scipy.signal import convolve2d
    lap = convolve2d(image, kernel, mode='valid')
    return float(np.var(lap))


def normalized_variance(image: np.ndarray) -> float:
    """
    归一化方差清晰度指标
    FM = Var(I) / Mean(I)

    参数:
        image: 灰度图像 (H, W)
    返回:
        清晰度分数
    """
    if image.ndim == 3:
        image = image.mean(axis=-1)
    mean_val = image.mean()
    if mean_val < 1e-10:
        return 0.0
    return float(np.var(image) / mean_val)


def tenengrad(image: np.ndarray) -> float:
    """
    Tenengrad清晰度指标（Sobel梯度幅值的平方和）

    参数:
        image: 灰度图像 (H, W)
    返回:
        清晰度分数
    """
    if image.ndim == 3:
        image = image.mean(axis=-1)

    from scipy.ndimage import sobel
    gx = sobel(image, axis=1)
    gy = sobel(image, axis=0)
    return float(np.sum(gx ** 2 + gy ** 2))


def brenner_gradient_torch(image: torch.Tensor) -> torch.Tensor:
    """
    Brenner梯度的PyTorch版本（可微分）

    参数:
        image: (B, 1, H, W) 张量
    返回:
        (B,) 清晰度分数张量
    """
    diff = image[:, :, :, 2:] - image[:, :, :, :-2]
    return (diff ** 2).sum(dim=(1, 2, 3))


# ============================================================
# RL评估指标
# ============================================================

def success_rate(final_errors: np.ndarray, threshold: float = 2.0) -> float:
    """
    成功率 SR: 最终对焦误差 < threshold 的比例

    参数:
        final_errors: 各episode最终对焦误差 (μm)
        threshold: 成功阈值 (μm)
    返回:
        SR ∈ [0, 1]
    """
    return float(np.mean(np.abs(final_errors) < threshold))


def precision_rate(final_errors: np.ndarray, threshold: float = 1.0) -> float:
    """
    精确率 PR: 最终对焦误差 < precision_threshold 的比例

    参数:
        final_errors: 各episode最终对焦误差 (μm)
        threshold: 精确阈值 (μm)
    返回:
        PR ∈ [0, 1]
    """
    return float(np.mean(np.abs(final_errors) < threshold))


def average_steps(step_counts: np.ndarray) -> float:
    """
    平均步数 AS: 所有episode的平均对焦步数

    参数:
        step_counts: 各episode步数
    返回:
        AS
    """
    return float(np.mean(step_counts))


def cumulative_success_rate(errors_per_step: np.ndarray,
                            threshold: float = 2.0) -> np.ndarray:
    """
    累积成功率 CSR(k): 在第k步时已成功的episode比例

    参数:
        errors_per_step: (num_episodes, max_steps) 每步的对焦误差
        threshold: 成功阈值 (μm)
    返回:
        csr: (max_steps,) 累积成功率曲线
    """
    success_matrix = np.abs(errors_per_step) < threshold
    # 一旦成功就保持成功（取累积最大值）
    cumulative = np.maximum.accumulate(success_matrix, axis=1)
    csr = cumulative.mean(axis=0)
    return csr


def rmse(final_errors: np.ndarray) -> float:
    """
    均方根误差 RMSE

    参数:
        final_errors: 各episode最终对焦误差 (μm)
    返回:
        RMSE (μm)
    """
    return float(np.sqrt(np.mean(final_errors ** 2)))


def compute_all_metrics(final_errors: np.ndarray, step_counts: np.ndarray,
                        success_threshold: float = 2.0,
                        precision_threshold: float = 1.0) -> dict:
    """
    计算所有评估指标

    参数:
        final_errors: 各episode最终对焦误差 (μm)
        step_counts: 各episode步数
        success_threshold: 成功阈值 (μm)
        precision_threshold: 精确阈值 (μm)
    返回:
        metrics字典
    """
    return {
        'SR': success_rate(final_errors, success_threshold),
        'PR': precision_rate(final_errors, precision_threshold),
        'AS': average_steps(step_counts),
        'RMSE': rmse(final_errors),
    }


# ============================================================
# 双层对焦指标（不平表面）
# ============================================================

def local_sharpness_map(image: np.ndarray, grid_size: int = 4,
                        metric_fn=None) -> np.ndarray:
    """
    计算局部清晰度网格图

    将图像划分为 grid_size × grid_size 的网格，
    计算每个网格区域的清晰度分数

    参数:
        image: (H, W) 灰度图像
        grid_size: 网格划分数（每边）
        metric_fn: 清晰度计算函数，默认 brenner_gradient
    返回:
        sharpness_map: (grid_size, grid_size) 各区域清晰度分数
    """
    if image.ndim == 3:
        image = image.mean(axis=-1)
    if metric_fn is None:
        metric_fn = brenner_gradient

    H, W = image.shape
    cell_h = H // grid_size
    cell_w = W // grid_size
    sharpness_map = np.zeros((grid_size, grid_size), dtype=np.float64)

    for i in range(grid_size):
        for j in range(grid_size):
            patch = image[i * cell_h:(i + 1) * cell_h,
                          j * cell_w:(j + 1) * cell_w]
            sharpness_map[i, j] = metric_fn(patch)

    return sharpness_map


def sharpness_spatial_variance(image: np.ndarray, grid_size: int = 4,
                                metric_fn=None,
                                min_brightness: float = 0.05) -> float:
    """
    清晰度空间方差 (SSV)

    SSV高 → 部分清晰部分模糊（不平表面最高点附近）
    SSV低 → 均匀清晰或均匀模糊

    参数:
        image: (H, W) 灰度图像
        grid_size: 网格划分数
        metric_fn: 清晰度函数
        min_brightness: 最低亮度阈值，低于此值的区域不参与计算
    返回:
        ssv: 清晰度空间方差（标量）
    """
    if image.ndim == 3:
        image = image.mean(axis=-1)

    smap = local_sharpness_map(image, grid_size, metric_fn)

    # 过滤低亮度区域（无组织的空白区）
    H, W = image.shape
    cell_h, cell_w = H // grid_size, W // grid_size
    valid_mask = np.ones((grid_size, grid_size), dtype=bool)
    for i in range(grid_size):
        for j in range(grid_size):
            patch = image[i * cell_h:(i + 1) * cell_h,
                          j * cell_w:(j + 1) * cell_w]
            if patch.mean() < min_brightness:
                valid_mask[i, j] = False

    valid_scores = smap[valid_mask]
    if len(valid_scores) < 2:
        return 0.0

    # 归一化后取方差（消除全局亮度差异）
    max_val = valid_scores.max()
    if max_val > 0:
        valid_scores = valid_scores / max_val

    return float(np.var(valid_scores))


def find_dual_focus_planes(images: np.ndarray, z_positions: np.ndarray,
                           grid_size: int = 4,
                           ssv_threshold: float = 0.01,
                           depth_below_flat: float = 20.0) -> dict:
    """
    从Z-stack中找到 Z_flat（完全清晰层）和 Z_top（组织最高点）

    算法:
        1. 计算每个z位置的全局清晰度 → Z_flat = argmax
        2. 计算每个z位置的SSV
        3. 在 z > Z_flat 范围内找SSV峰值 → Z_top
        4. 如果 max(SSV) < ssv_threshold → 平坦表面

    参数:
        images: (N_z, H, W) Z-stack
        z_positions: (N_z,) z坐标
        grid_size: SSV网格大小
        ssv_threshold: SSV峰值阈值
        depth_below_flat: 灌注深度偏移 (μm)
    返回:
        结果字典
    """
    n_z = len(z_positions)

    from scipy.ndimage import gaussian_filter
    # 计算全局清晰度和SSV曲线
    # 在计算全局清晰度寻找Z_flat时引入高斯滤波（sigma=2.0），消除明场/相差非均匀噪点的“伪高频”
    # 使真正的细胞大片贴壁区（低中频轮廓）能从背景中稳定胜出
    global_sharpness = np.array([brenner_gradient(gaussian_filter(images[i], sigma=2.0))
                                  for i in range(n_z)])
    ssv_curve = np.array([sharpness_spatial_variance(images[i], grid_size)
                           for i in range(n_z)])

    # Z_flat: 全局清晰度最大
    flat_idx = int(np.argmax(global_sharpness))
    z_flat = float(z_positions[flat_idx])

    # Z_top: 在 z > Z_flat 范围内的SSV峰值
    above_mask = z_positions > z_flat
    if above_mask.any():
        ssv_above = ssv_curve.copy()
        ssv_above[~above_mask] = -1
        top_idx = int(np.argmax(ssv_above))
        ssv_peak = ssv_curve[top_idx]
    else:
        top_idx = flat_idx
        ssv_peak = 0.0

    is_flat = ssv_peak < ssv_threshold
    z_top = z_flat if is_flat else float(z_positions[top_idx])

    return {
        'z_flat': z_flat,
        'z_top': z_top,
        'z_inject': z_flat - depth_below_flat,
        'height_range': z_top - z_flat,
        'is_flat': is_flat,
        'focus_index_flat': flat_idx,
        'focus_index_top': top_idx,
        'global_sharpness': global_sharpness,
        'ssv_curve': ssv_curve,
    }
