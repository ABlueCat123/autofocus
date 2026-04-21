"""
评估脚本：评估 PI-CL + Mamba RL 在 newdata 上的表现
"""
import sys, yaml, numpy as np, torch
from pathlib import Path

from models.encoder import PICLEncoder
from envs.autofocus_env import AutoFocusEnv
from agents.dqn_agent import DQNAgent
from data.zstack_dataset import ZStackSequenceDataset

# ===== 配置 =====
with open('config/newdata_train.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

rl_cfg = config['rl']
picl_cfg = config['picl']
mamba_cfg = rl_cfg['mamba']
eval_cfg = config['eval']
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(config['seed'])
np.random.seed(config['seed'])

ckpt_dir = Path(config['paths']['checkpoint_dir'])
fig_dir = Path(config['paths']['figure_dir'])
fig_dir.mkdir(parents=True, exist_ok=True)

# ===== 加载编码器 =====
encoder = PICLEncoder(
    backbone=picl_cfg['backbone'], feature_dim=picl_cfg['feature_dim'],
    proj_dims=picl_cfg['proj_dims'], pretrained=False
).to(device)
ckpt = torch.load(ckpt_dir / 'picl_best.pth', map_location=device, weights_only=False)
encoder.load_state_dict(ckpt['encoder_state_dict'])
encoder.eval()
for p in encoder.parameters():
    p.requires_grad = False
print(f"PI-CL encoder: epoch={ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f}")

# ===== 加载Agent =====
agent = DQNAgent(
    obs_dim=picl_cfg['feature_dim'], num_actions=len(rl_cfg['actions']),
    d_model=mamba_cfg['d_model'], d_state=mamba_cfg['d_state'],
    d_conv=mamba_cfg['d_conv'], expand=mamba_cfg['expand'],
    num_layers=mamba_cfg['num_layers'], device=str(device)
)
rl_ckpt = ckpt_dir / 'rl_best.pth'
if rl_ckpt.exists():
    agent.load(str(rl_ckpt))
    print(f"Loaded RL model: {rl_ckpt}")
else:
    agent.load(str(ckpt_dir / 'rl_final.pth'))
    print("Using rl_final.pth")

# ===== 数据 =====
print("Loading data...")
dataset = ZStackSequenceDataset(config['paths']['synthetic_dir'], patch_size=config['data']['patch_size'])
print(f"Dataset: {len(dataset)} Z-stacks")

# ===== 评估: RL Agent =====
num_episodes = min(eval_cfg['num_episodes'], len(dataset) * 5)
print(f"\nEvaluating RL Agent, {num_episodes} episodes...")

final_errors_rl = []
step_counts_rl = []
trajectories = []
errors_per_step = []

for ep in range(num_episodes):
    sample_idx = ep % len(dataset)
    sample = dataset[sample_idx]

    env = AutoFocusEnv(
        z_stack_images=sample['images'].numpy(),
        z_positions=sample['z_positions'].numpy(),
        focus_index=sample['focus_index'],
        encoder=encoder,
        feature_dim=picl_cfg['feature_dim'],
        actions_um=rl_cfg['actions'],
        reward_weights=rl_cfg['reward'],
        max_steps=rl_cfg['max_steps_per_episode'],
        device=str(device)
    )

    obs, info = env.reset()
    obs_history = [obs]
    action_history = []
    trajectory = [info['z_position']]
    ep_errors = [info['error']]
    done = False
    steps = 0

    while not done:
        action = agent.select_action(obs_history, action_history, epsilon=0.0)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        obs_history.append(next_obs)
        action_history.append(action)
        trajectory.append(info['z_position'])
        ep_errors.append(info['error'])
        steps += 1
        obs = next_obs

    final_errors_rl.append(info['error'])
    step_counts_rl.append(steps)
    trajectories.append(trajectory)

    max_steps = rl_cfg['max_steps_per_episode']
    padded = ep_errors + [ep_errors[-1]] * (max_steps + 1 - len(ep_errors))
    errors_per_step.append(padded[:max_steps + 1])

    if (ep + 1) % 100 == 0:
        print(f"  {ep+1}/{num_episodes} done")

final_errors_rl = np.array(final_errors_rl)
step_counts_rl = np.array(step_counts_rl)
errors_per_step = np.array(errors_per_step)

# ===== 评估: 随机基线 =====
print(f"Evaluating random baseline, {min(200, num_episodes)} episodes...")
final_errors_rand = []
step_counts_rand = []

for ep in range(min(200, num_episodes)):
    sample_idx = ep % len(dataset)
    sample = dataset[sample_idx]
    env = AutoFocusEnv(
        z_stack_images=sample['images'].numpy(),
        z_positions=sample['z_positions'].numpy(),
        focus_index=sample['focus_index'],
        encoder=encoder,
        feature_dim=picl_cfg['feature_dim'],
        actions_um=rl_cfg['actions'],
        reward_weights=rl_cfg['reward'],
        max_steps=rl_cfg['max_steps_per_episode'],
        device=str(device)
    )
    obs, info = env.reset()
    done = False
    steps = 0
    while not done:
        action = np.random.randint(0, len(rl_cfg['actions']))
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
    final_errors_rand.append(info['error'])
    step_counts_rand.append(steps)

final_errors_rand = np.array(final_errors_rand)
step_counts_rand = np.array(step_counts_rand)

# ===== 计算指标 =====
thresh_s = eval_cfg['success_threshold']   # 20um
thresh_p = eval_cfg['precision_threshold'] # 10um

sr_rl = np.mean(final_errors_rl < thresh_s)
pr_rl = np.mean(final_errors_rl < thresh_p)
as_rl = np.mean(step_counts_rl)
rmse_rl = np.sqrt(np.mean(final_errors_rl**2))

sr_rand = np.mean(final_errors_rand < thresh_s)
pr_rand = np.mean(final_errors_rand < thresh_p)
as_rand = np.mean(step_counts_rand)
rmse_rand = np.sqrt(np.mean(final_errors_rand**2))

# CSR
success_matrix = np.abs(errors_per_step) < thresh_s
cumulative = np.maximum.accumulate(success_matrix, axis=1)
csr = cumulative.mean(axis=0)

print("\n" + "=" * 60)
print("                    Evaluation Results")
print("=" * 60)
print(f"  Metric                   RL Agent      Random")
print(f"  ------                   --------      ------")
print(f"  Success Rate (@{thresh_s:.0f}um):    {sr_rl:6.1%}        {sr_rand:6.1%}")
print(f"  Precision Rate (@{thresh_p:.0f}um):  {pr_rl:6.1%}        {pr_rand:6.1%}")
print(f"  Avg Steps:                {as_rl:6.2f}        {as_rand:6.2f}")
print(f"  RMSE (um):              {rmse_rl:6.1f}        {rmse_rand:6.1f}")
print(f"  CSR@3 steps:            {csr[min(3,len(csr)-1)]:6.1%}")
print(f"  CSR@5 steps:            {csr[min(5,len(csr)-1)]:6.1%}")
print(f"  CSR@10 steps:           {csr[min(10,len(csr)-1)]:6.1%}")
print("=" * 60)

# ===== 保存结果 =====
np.savez(fig_dir / 'eval_results.npz',
         final_errors_rl=final_errors_rl, step_counts_rl=step_counts_rl,
         final_errors_rand=final_errors_rand, step_counts_rand=step_counts_rand,
         csr=csr, errors_per_step=errors_per_step)

# ===== 可视化 =====
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# --- Fig 1: Error distribution + Step distribution + CSR ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].hist(final_errors_rl, bins=40, color='steelblue', alpha=0.7, edgecolor='black', label='RL Agent')
axes[0].hist(final_errors_rand, bins=40, color='coral', alpha=0.5, edgecolor='black', label='Random')
axes[0].axvline(x=thresh_s, color='red', linestyle='--', label=f'Threshold ({thresh_s}um)')
axes[0].set_xlabel('Final focus error (um)')
axes[0].set_ylabel('Count')
axes[0].set_title('Focus Error Distribution')
axes[0].legend(fontsize=8)

axes[1].hist(step_counts_rl, bins=15, color='steelblue', alpha=0.7, edgecolor='black', label='RL Agent')
axes[1].hist(step_counts_rand, bins=15, color='coral', alpha=0.5, edgecolor='black', label='Random')
axes[1].set_xlabel('Steps')
axes[1].set_ylabel('Count')
axes[1].set_title('Step Count Distribution')
axes[1].legend(fontsize=8)

axes[2].plot(range(len(csr)), csr, 'b-', linewidth=2)
axes[2].set_xlabel('Step')
axes[2].set_ylabel('Cumulative Success Rate')
axes[2].set_title(f'CSR Curve (threshold={thresh_s}um)')
axes[2].set_ylim([0, 1.05])
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(fig_dir / 'eval_results.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Eval results figure: {fig_dir / 'eval_results.png'}")

# --- Fig 2: Feature distance vs Z position ---
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i in range(min(6, len(dataset))):
    sample = dataset[i]
    images = sample['images']
    z_pos = sample['z_positions'].numpy()
    focus_idx = sample['focus_index']

    features = []
    with torch.no_grad():
        for j in range(len(images)):
            img = images[j:j+1].to(device)
            feat = encoder.extract_features(img).cpu().numpy().squeeze()
            features.append(feat)
    features = np.stack(features)

    focus_feat = features[focus_idx]
    distances = np.linalg.norm(features - focus_feat, axis=1)

    axes[i].plot(z_pos, distances, 'b-o', markersize=4, linewidth=1.5)
    axes[i].axvline(x=z_pos[focus_idx], color='red', linestyle='--', alpha=0.7,
                    label=f'Focus (z={z_pos[focus_idx]:.0f})')
    axes[i].set_xlabel('Z position (um)')
    axes[i].set_ylabel('Feature distance to focus')
    axes[i].set_title(f'Sample {i} (focus_idx={focus_idx})')
    axes[i].legend(fontsize=8)
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(fig_dir / 'feature_distance_vs_z.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Feature distance figure: {fig_dir / 'feature_distance_vs_z.png'}")

# --- Fig 3: Focus trajectories ---
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()
rng = np.random.default_rng(42)
traj_indices = rng.choice(len(trajectories), min(6, len(trajectories)), replace=False)

for i, ti in enumerate(traj_indices):
    traj = trajectories[ti]
    sample = dataset[ti % len(dataset)]
    focus_z = sample['z_positions'][sample['focus_index']].item()

    axes[i].plot(range(len(traj)), traj, 'b-o', markersize=5, linewidth=1.5)
    axes[i].axhline(y=focus_z, color='red', linestyle='--', alpha=0.7, label=f'Focus={focus_z:.0f}um')
    axes[i].set_xlabel('Step')
    axes[i].set_ylabel('Z position (um)')
    axes[i].set_title(f'Episode {ti} | Error={final_errors_rl[ti]:.1f}um')
    axes[i].legend(fontsize=8)
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(fig_dir / 'focus_trajectories.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Focus trajectories figure: {fig_dir / 'focus_trajectories.png'}")

print(f"\nAll figures saved to: {fig_dir}")
