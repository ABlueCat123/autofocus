"""
课程学习调度器
三阶段课程: 简单→中等→困难，逐步扩大初始离焦范围
支持平滑过渡：阶段切换时线性混合新旧难度的采样概率
"""
import numpy as np


class CurriculumScheduler:
    """
    三阶段课程学习调度器

    阶段1 (Easy):    初始z范围 ±10μm
    阶段2 (Medium):  初始z范围 ±30μm
    阶段3 (Hard):    初始z范围 ±50μm（完整范围）

    平滑过渡机制:
        在阶段边界处，使用线性混合窗口（默认前后各200 episodes）。
        过渡期内，以线性变化的概率在新旧阶段范围之间随机选择。
    """

    def __init__(self, stage1_episodes: int = 2000,
                 stage2_episodes: int = 4000,
                 stage3_episodes: int = 10000,
                 stage1_range: tuple = (-10, 10),
                 stage2_range: tuple = (-30, 30),
                 stage3_range: tuple = (-50, 50),
                 promotion_threshold: float = 0.8,
                 transition_window: int = 200):
        """
        参数:
            stage1_episodes: 阶段1结束的episode数
            stage2_episodes: 阶段2结束的episode数
            stage3_episodes: 阶段3结束的episode数（总训练量）
            stage*_range: 各阶段的初始z范围 (μm)
            promotion_threshold: 性能晋级阈值（成功率）
            transition_window: 平滑过渡窗口大小（每侧episodes数）
        """
        self.stages = [
            {'name': 'Easy', 'end_episode': stage1_episodes,
             'range': stage1_range},
            {'name': 'Medium', 'end_episode': stage2_episodes,
             'range': stage2_range},
            {'name': 'Hard', 'end_episode': stage3_episodes,
             'range': stage3_range},
        ]
        self.promotion_threshold = promotion_threshold
        self.transition_window = transition_window
        self.current_stage = 0
        self.recent_successes = []  # 最近100个episode的成功记录
        self.rng = np.random.default_rng()

    def get_current_range(self, episode: int) -> tuple:
        """
        获取当前episode应使用的z范围（含平滑过渡）

        在阶段切换边界的过渡窗口内，以线性概率混合相邻阶段的范围。

        参数:
            episode: 当前episode序号
        返回:
            (z_min, z_max) 范围 (μm)
        """
        # 确定主阶段
        main_stage = len(self.stages) - 1
        for i, stage in enumerate(self.stages):
            if episode < stage['end_episode']:
                main_stage = i
                break

        self.current_stage = main_stage
        main_range = tuple(self.stages[main_stage]['range'])

        # 检查是否在过渡窗口内
        if main_stage > 0:
            prev_boundary = self.stages[main_stage - 1]['end_episode']
            if episode < prev_boundary + self.transition_window:
                # 距离前一个阶段边界不远，做平滑过渡
                prev_range = tuple(self.stages[main_stage - 1]['range'])
                # 过渡进度 0→1（0=全用旧范围，1=全用新范围）
                progress = (episode - prev_boundary) / max(self.transition_window, 1)
                progress = np.clip(progress, 0.0, 1.0)

                if self.rng.random() < progress:
                    return main_range
                else:
                    return prev_range

        return main_range

    def get_stage_name(self) -> str:
        """获取当前阶段名称"""
        return self.stages[self.current_stage]['name']

    def report_result(self, success: bool):
        """
        报告一个episode的结果

        参数:
            success: 是否成功对焦
        """
        self.recent_successes.append(success)
        if len(self.recent_successes) > 100:
            self.recent_successes.pop(0)

    def should_promote(self) -> bool:
        """检查是否应该提前晋级到下一阶段"""
        if len(self.recent_successes) < 50:
            return False
        success_rate = sum(self.recent_successes[-50:]) / 50
        return success_rate >= self.promotion_threshold

    def get_epsilon_scale(self, episode: int) -> float:
        """
        根据课程阶段调整ε缩放因子
        早期阶段允许更多探索

        参数:
            episode: 当前episode
        返回:
            epsilon缩放因子 ∈ [0.5, 1.0]
        """
        stage = self.current_stage
        # 阶段切换时稍微增加探索
        if stage == 0:
            return 1.0
        elif stage == 1:
            return 0.8  # 中等阶段适度探索
        else:
            return 0.6  # 困难阶段减少探索
