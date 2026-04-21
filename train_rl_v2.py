"""
RL训练 v2: 改进奖励设计，鼓励多步搜索
"""
import sys, time, yaml, numpy as np, torch
from pathlib import Path

from models.encoder import PICLEncoder
from envs.autofocus_env import AutoFocusEnv
from agents.dqn_agent import DQNAgent
from agents.curriculum import CurriculumScheduler
from data.zstack_dataset import ZStackSequenceDataset

with open('config/newdata_train.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# 修改关键参数
rl_cfg = config['rl']
rl_cfg['reward']['w_stop'] = 15.0
rl_cfg['reward']['w_boundary'] = -8.0
rl_cfg['reward']['w_step'] = -0.05
rl_cfg['reward']['w_feature'] = 2.0
rl_cfg['epsilon_decay'] = 5000
rl_cfg['max_episodes'] = 8000
rl_cfg['max_steps_per_episode'] = 20

cur_cfg = rl_cfg['curriculum']
cur_cfg['stage1_episodes'] = 2000
cur_cfg['stage2_episodes'] = 5000
cur_cfg['stage3_episodes'] = 8000
cur_cfg['stage1_range'] = [-60, 60]
cur_cfg['stage2_range'] = [-120, 120]
cur_cfg['stage3_range'] = [-200, 200]

picl_cfg = config['picl']
mamba_cfg = rl_cfg['mamba']
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(config['seed'])
np.random.seed(config['seed'])
ckpt_dir = Path(config['paths']['checkpoint_dir'])

print(f"Device: {device}")

# 加载PI-CL编码器
encoder = PICLEncoder(backbone=picl_cfg['backbone'], feature_dim=picl_cfg['feature_dim'],
    proj_dims=picl_cfg['proj_dims'], pretrained=False).to(device)
ckpt = torch.load(ckpt_dir / 'picl_best.pth', map_location=device, weights_only=False)
encoder.load_state_dict(ckpt['encoder_state_dict'])
encoder.eval()
for p in encoder.parameters():
    p.requires_grad = False
print(f"PI-CL loaded: epoch={ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f}")

# 数据
print("Loading data...")
dataset = ZStackSequenceDataset(config['paths']['synthetic_dir'], patch_size=config['data']['patch_size'])
print(f"Dataset: {len(dataset)} Z-stacks")

# Agent
agent = DQNAgent(
    obs_dim=picl_cfg['feature_dim'], num_actions=len(rl_cfg['actions']),
    d_model=mamba_cfg['d_model'], d_state=mamba_cfg['d_state'],
    d_conv=mamba_cfg['d_conv'], expand=mamba_cfg['expand'],
    num_layers=mamba_cfg['num_layers'],
    gamma=rl_cfg['gamma'], lr=rl_cfg['lr'],
    buffer_size=rl_cfg['buffer_size'], seq_len=rl_cfg['seq_len'],
    batch_size=rl_cfg['batch_size'],
    target_update_freq=rl_cfg['target_update_freq'],
    epsilon_start=rl_cfg['epsilon_start'], epsilon_end=rl_cfg['epsilon_end'],
    epsilon_decay=rl_cfg['epsilon_decay'],
    device=str(device)
)

scheduler = CurriculumScheduler(
    stage1_episodes=cur_cfg['stage1_episodes'],
    stage2_episodes=cur_cfg['stage2_episodes'],
    stage3_episodes=cur_cfg['stage3_episodes'],
    stage1_range=tuple(cur_cfg['stage1_range']),
    stage2_range=tuple(cur_cfg['stage2_range']),
    stage3_range=tuple(cur_cfg['stage3_range'])
)

total_episodes = rl_cfg['max_episodes']
episode_rewards, episode_errors = [], []
best_avg_reward = -float('inf')

print(f"\nRL training v2: {total_episodes} episodes")
print(f"Actions: {rl_cfg['actions']} um")
print(f"Reward: w_feature={rl_cfg['reward']['w_feature']}, w_stop={rl_cfg['reward']['w_stop']}, w_step={rl_cfg['reward']['w_step']}")

for ep in range(total_episodes):
    init_range = scheduler.get_current_range(ep)
    sample = dataset[np.random.randint(0, len(dataset))]

    env = AutoFocusEnv(
        z_stack_images=sample['images'].numpy(),
        z_positions=sample['z_positions'].numpy(),
        focus_index=sample['focus_index'],
        encoder=encoder, feature_dim=picl_cfg['feature_dim'],
        actions_um=rl_cfg['actions'], reward_weights=rl_cfg['reward'],
        focus_threshold=rl_cfg['reward']['focus_threshold'],
        max_steps=rl_cfg['max_steps_per_episode'],
        device=str(device), init_range=init_range
    )

    obs, info = env.reset()
    agent.begin_episode(obs)
    obs_history, action_history = [obs], []
    total_reward = 0
    done = False

    while not done:
        epsilon = agent.get_epsilon() * scheduler.get_epsilon_scale(ep)
        action = agent.select_action(obs_history, action_history, epsilon)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        agent.step_record(next_obs, action, reward, done)
        obs_history.append(next_obs)
        action_history.append(action)
        total_reward += reward
        obs = next_obs

    agent.end_episode()
    update_info = agent.update()
    success = info['error'] < rl_cfg['reward']['focus_threshold']
    scheduler.report_result(success)
    episode_rewards.append(total_reward)
    episode_errors.append(info['error'])

    if (ep + 1) % 500 == 0:
        avg_r = np.mean(episode_rewards[-500:])
        avg_e = np.mean(episode_errors[-500:])
        sr = np.mean([e < rl_cfg['reward']['focus_threshold'] for e in episode_errors[-500:]])
        print(f"Ep {ep+1:5d}/{total_episodes} | {scheduler.get_stage_name():6s} | "
              f"R:{avg_r:7.2f} | Error:{avg_e:5.1f}um | SR:{sr:.1%} | "
              f"e:{agent.get_epsilon():.3f} | L:{update_info['loss']:.4f}")
        sys.stdout.flush()

        if avg_r > best_avg_reward:
            best_avg_reward = avg_r
            agent.save(str(ckpt_dir / 'rl_best_v2.pth'))

    if (ep + 1) % 2000 == 0:
        agent.save(str(ckpt_dir / f'rl_v2_ep{ep+1}.pth'))

agent.save(str(ckpt_dir / 'rl_v2_final.pth'))
print(f"\nRL v2 done! Best avg reward: {best_avg_reward:.2f}")
