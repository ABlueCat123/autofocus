"""
使用 E:\newdata_npz_all 数据运行完整训练流程
步骤: PI-CL预训练 → RL训练 → 评估可视化
"""
import os, sys, time, yaml, argparse
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

CONFIG_PATH = Path(__file__).parent / 'config' / 'newdata.yaml'

def load_config():
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def step1_picl_train(config, epochs=None):
    """PI-CL 预训练"""
    print("\n" + "=" * 60)
    print("Step 1: PI-CL Pre-training")
    print("=" * 60)

    from models.encoder import PICLEncoder
    from models.residual_net import ResidualNet
    from losses.picl_loss import PICLLoss
    from data.zstack_dataset import ZStackDataset
    from torch.utils.data import DataLoader

    picl_cfg = config['picl']
    optics_cfg = config['optics']
    data_cfg = config['data']
    if epochs is not None:
        picl_cfg['epochs'] = epochs

    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    ckpt_dir = Path(config['paths']['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data_dir = config['paths']['synthetic_dir']
    print(f"Data dir: {data_dir}")

    train_dataset = ZStackDataset(
        data_dir=data_dir, patch_size=data_cfg['patch_size'],
        patches_per_image=data_cfg['patches_per_image'],
        delta_z_pos=picl_cfg['delta_z_pos'],
        delta_z_neg_min=picl_cfg['delta_z_neg_min'],
        split='train', train_ratio=data_cfg['train_ratio'], seed=config['seed']
    )
    val_dataset = ZStackDataset(
        data_dir=data_dir, patch_size=data_cfg['patch_size'],
        patches_per_image=data_cfg['patches_per_image'],
        delta_z_pos=picl_cfg['delta_z_pos'],
        delta_z_neg_min=picl_cfg['delta_z_neg_min'],
        split='val', train_ratio=data_cfg['train_ratio'], seed=config['seed']
    )
    train_loader = DataLoader(train_dataset, batch_size=picl_cfg['batch_size'],
                              shuffle=True, num_workers=data_cfg['num_workers'],
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=picl_cfg['batch_size'],
                            shuffle=False, num_workers=data_cfg['num_workers'],
                            pin_memory=True)
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    encoder = PICLEncoder(
        backbone=picl_cfg['backbone'], feature_dim=picl_cfg['feature_dim'],
        proj_dims=picl_cfg['proj_dims'], pretrained=True
    ).to(device)

    residual_net = ResidualNet(hidden_dim=picl_cfg['residual_hidden']).to(device)

    criterion = PICLLoss(
        residual_net=residual_net, alpha1=picl_cfg['alpha1'],
        alpha2=picl_cfg['alpha2'], alpha3=picl_cfg['alpha3'],
        temperature=picl_cfg['temperature'],
        mono_margin=picl_cfg['mono_margin'], order_margin=picl_cfg['order_margin'],
        wavelength=optics_cfg['wavelength'], NA=optics_cfg['NA'], n=optics_cfg['n']
    ).to(device)

    params = list(encoder.parameters()) + list(residual_net.parameters())
    optimizer = torch.optim.AdamW(params, lr=picl_cfg['lr'],
                                  weight_decay=picl_cfg['weight_decay'])

    best_val_loss = float('inf')
    total_epochs = picl_cfg['epochs']
    print(f"\nTraining {total_epochs} epochs...")

    for epoch in range(total_epochs):
        t0 = time.time()
        # LR schedule
        if epoch < picl_cfg['warmup_epochs']:
            lr = picl_cfg['lr'] * (epoch + 1) / picl_cfg['warmup_epochs']
        else:
            progress = (epoch - picl_cfg['warmup_epochs']) / max(1, total_epochs - picl_cfg['warmup_epochs'])
            lr = picl_cfg['min_lr'] + 0.5 * (picl_cfg['lr'] - picl_cfg['min_lr']) * (1 + np.cos(np.pi * progress))
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        # Train
        encoder.train()
        train_loss = 0; n_batches = 0
        comp = {'contrast': 0, 'mono': 0, 'otf': 0, 'order': 0}
        for batch in train_loader:
            anchor = batch['anchor'].to(device)
            positive = batch['positive'].to(device)
            negative = batch['negative'].to(device)
            z_anchor = batch['z_anchor'].to(device)
            z_pos = batch['z_pos'].to(device)
            z_neg = batch['z_neg'].to(device)
            dz_pos = batch['dz_pos'].to(device)
            dz_neg = batch['dz_neg'].to(device)

            feat_a, proj_a = encoder(anchor)
            feat_p, proj_p = encoder(positive)
            feat_n, proj_n = encoder(negative)

            loss, loss_dict = criterion(
                proj_a, proj_p, proj_n, feat_a, feat_p, feat_n,
                z_anchor, z_pos, z_neg, dz_pos, dz_neg
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item(); n_batches += 1
            for k in comp:
                comp[k] += loss_dict.get(k, 0)

        train_loss /= max(n_batches, 1)

        # Val
        encoder.eval()
        val_loss = 0; val_n = 0
        with torch.no_grad():
            for batch in val_loader:
                anchor = batch['anchor'].to(device)
                positive = batch['positive'].to(device)
                negative = batch['negative'].to(device)
                feat_a, proj_a = encoder(anchor)
                feat_p, proj_p = encoder(positive)
                feat_n, proj_n = encoder(negative)
                loss, _ = criterion(
                    proj_a, proj_p, proj_n, feat_a, feat_p, feat_n,
                    batch['z_anchor'].to(device), batch['z_pos'].to(device),
                    batch['z_neg'].to(device), batch['dz_pos'].to(device),
                    batch['dz_neg'].to(device)
                )
                val_loss += loss.item(); val_n += 1
        val_loss /= max(val_n, 1)
        elapsed = time.time() - t0

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'encoder_state_dict': encoder.state_dict(),
                'residual_net_state_dict': residual_net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss, 'config': config
            }, ckpt_dir / 'picl_best.pth')

        if (epoch + 1) % 5 == 0 or epoch == 0:
            avg_comp = {k: v / max(n_batches, 1) for k, v in comp.items()}
            print(f"Epoch {epoch+1:3d}/{total_epochs} | "
                  f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                  f"LR: {lr:.6f} | {elapsed:.1f}s")
            print(f"  con:{avg_comp['contrast']:.4f} mono:{avg_comp['mono']:.4f} "
                  f"otf:{avg_comp['otf']:.4f} ord:{avg_comp['order']:.4f}")

    print(f"\nPI-CL done! Best val loss: {best_val_loss:.4f}")


def step2_rl_train(config, max_episodes=None):
    """RL training"""
    print("\n" + "=" * 60)
    print("Step 2: Mamba RL Training")
    print("=" * 60)

    from models.encoder import PICLEncoder
    from envs.autofocus_env import AutoFocusEnv
    from agents.dqn_agent import DQNAgent
    from agents.curriculum import CurriculumScheduler
    from data.zstack_dataset import ZStackSequenceDataset

    rl_cfg = config['rl']
    picl_cfg = config['picl']
    cur_cfg = rl_cfg['curriculum']
    mamba_cfg = rl_cfg['mamba']
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(config['seed']); np.random.seed(config['seed'])

    ckpt_dir = Path(config['paths']['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Load encoder
    encoder = PICLEncoder(backbone=picl_cfg['backbone'], feature_dim=picl_cfg['feature_dim'],
                          proj_dims=picl_cfg['proj_dims'], pretrained=False).to(device)
    ckpt_path = ckpt_dir / 'picl_best.pth'
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        encoder.load_state_dict(ckpt['encoder_state_dict'])
        print(f"Loaded encoder: {ckpt_path}")
    else:
        print("WARNING: No pretrained encoder found!")
    encoder.eval()
    for p in encoder.parameters(): p.requires_grad = False

    dataset = ZStackSequenceDataset(config['paths']['synthetic_dir'],
                                     patch_size=config['data']['patch_size'])
    print(f"Loaded {len(dataset)} Z-stack samples")

    agent = DQNAgent(
        obs_dim=picl_cfg['feature_dim'], num_actions=len(rl_cfg['actions']),
        d_model=mamba_cfg['d_model'], d_state=mamba_cfg['d_state'],
        d_conv=mamba_cfg['d_conv'], expand=mamba_cfg['expand'],
        num_layers=mamba_cfg['num_layers'], gamma=rl_cfg['gamma'],
        lr=rl_cfg['lr'], buffer_size=rl_cfg['buffer_size'],
        seq_len=rl_cfg['seq_len'], batch_size=rl_cfg['batch_size'],
        target_update_freq=rl_cfg['target_update_freq'],
        epsilon_start=rl_cfg['epsilon_start'], epsilon_end=rl_cfg['epsilon_end'],
        epsilon_decay=rl_cfg['epsilon_decay'], device=str(device)
    )

    scheduler = CurriculumScheduler(
        cur_cfg['stage1_episodes'], cur_cfg['stage2_episodes'], cur_cfg['stage3_episodes'],
        tuple(cur_cfg['stage1_range']), tuple(cur_cfg['stage2_range']), tuple(cur_cfg['stage3_range'])
    )

    total_episodes = max_episodes or rl_cfg['max_episodes']
    ep_rewards = []; ep_errors = []
    best_avg_reward = -float('inf')
    print(f"\nTraining {total_episodes} episodes...")
    print(f"Actions: {rl_cfg['actions']} um")

    for ep in range(total_episodes):
        init_range = scheduler.get_current_range(ep)
        sample = dataset[np.random.randint(len(dataset))]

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
        obs_history = [obs]; action_history = []
        total_reward = 0; done = False

        while not done:
            epsilon = agent.get_epsilon() * scheduler.get_epsilon_scale(ep)
            action = agent.select_action(obs_history, action_history, epsilon)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.step_record(next_obs, action, reward, done)
            obs_history.append(next_obs); action_history.append(action)
            total_reward += reward; obs = next_obs

        agent.end_episode()
        update_info = agent.update()

        success = info['error'] < rl_cfg['reward']['focus_threshold']
        scheduler.report_result(success)
        ep_rewards.append(total_reward); ep_errors.append(info['error'])

        if (ep + 1) % 100 == 0:
            avg_r = np.mean(ep_rewards[-100:])
            avg_e = np.mean(ep_errors[-100:])
            sr = np.mean([e < rl_cfg['reward']['focus_threshold'] for e in ep_errors[-100:]])
            print(f"Ep {ep+1:5d}/{total_episodes} | {scheduler.get_stage_name():6s} | "
                  f"R:{avg_r:7.2f} | Err:{avg_e:6.1f}um | SR:{sr:.0%} | "
                  f"e:{agent.get_epsilon():.3f} | loss:{update_info['loss']:.4f}")
            if avg_r > best_avg_reward:
                best_avg_reward = avg_r
                agent.save(str(ckpt_dir / 'rl_best.pth'))

    agent.save(str(ckpt_dir / 'rl_final.pth'))
    print(f"\nRL done! Best avg reward: {best_avg_reward:.2f}")


def step3_evaluate(config):
    """Evaluation + visualization"""
    print("\n" + "=" * 60)
    print("Step 3: Evaluation")
    print("=" * 60)

    from models.encoder import PICLEncoder
    from data.zstack_dataset import ZStackSequenceDataset
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    ckpt_dir = Path(config['paths']['checkpoint_dir'])
    fig_dir = Path(config['paths']['figure_dir'])
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not (ckpt_dir / 'picl_best.pth').exists():
        print("No trained model found. Run step 1 first.")
        return

    encoder = PICLEncoder(backbone=config['picl']['backbone'],
                          feature_dim=config['picl']['feature_dim'],
                          proj_dims=config['picl']['proj_dims'], pretrained=False).to(device)
    ckpt = torch.load(ckpt_dir / 'picl_best.pth', map_location=device, weights_only=False)
    encoder.load_state_dict(ckpt['encoder_state_dict'])
    encoder.eval()
    print(f"Loaded encoder (epoch={ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f})")

    # Feature distance curve for first sample
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = np.load(sorted(Path(config['paths']['real_data_dir']).glob('*.npz'))[0])
    images = data['images']; z_pos = data['z_positions']
    focus_idx = int(data['focus_index'])
    patch_size = config['data']['patch_size']
    _, H, W = images.shape
    top = max(0, (H - patch_size) // 2); left = max(0, (W - patch_size) // 2)

    features = []
    with torch.no_grad():
        for i in range(len(images)):
            patch = images[i, top:top+patch_size, left:left+patch_size]
            t = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(device)
            feat = encoder.extract_features(t).cpu().numpy().squeeze()
            features.append(feat)
    features = np.stack(features)
    focus_feat = features[focus_idx]
    distances = np.linalg.norm(features - focus_feat, axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(z_pos, distances, 'b-o', markersize=5, linewidth=2)
    ax.axvline(x=z_pos[focus_idx], color='red', linestyle='--',
               label=f'Focus ({z_pos[focus_idx]:.1f}um)')
    ax.set_xlabel('Relative Z (um)'); ax.set_ylabel('Feature distance to focus')
    ax.set_title('PI-CL Feature Distance vs Z Position'); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / 'feature_distance_newdata.png', dpi=150)
    plt.close()
    print(f"Saved: {fig_dir / 'feature_distance_newdata.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=str, default="all")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()

    config = load_config()
    steps = [1, 2, 3] if args.step == 'all' else [int(s) for s in args.step.split(',')]

    print("=" * 60)
    print(f"Autofocus Training Pipeline | Steps: {steps}")
    print(f"Data: {config['paths']['synthetic_dir']}")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)

    t0 = time.time()
    if 1 in steps: step1_picl_train(config, args.epochs)
    if 2 in steps: step2_rl_train(config, args.episodes)
    if 3 in steps: step3_evaluate(config)
    print(f"\nTotal time: {time.time()-t0:.1f}s")
