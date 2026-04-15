# NPZ文件制作与读取详解

## 📋 一、NPZ文件包含什么内容？

以 `sample_0000.npz` 为例：

```
NPZ文件内容:
  images:      shape=(41, 1024, 1376), dtype=float32   # 41张Z-stack图像
  z_positions: shape=(41,),            dtype=float32   # 每张图的Z轴位置
  focus_index: shape=(),               dtype=int64     # 最佳焦面索引
  focus_z:     shape=(),               dtype=float64   # 焦面Z坐标
  is_flat:     shape=(),               dtype=bool      # 是否为平坦表面
```

### 详细说明：

| 字段 | 含义 | 示例值 |
|------|------|--------|
| `images` | 41张灰度图(1024×1376) | `[0,1]`范围的float32数组 |
| `z_positions` | 每张图的Z轴位置(μm) | `[0, 20, 40, ..., 800]` (相对焦面) |
| `focus_index` | 最清晰帧的索引 | `25` (第25张最清晰) |
| `focus_z` | 焦面Z坐标 | `0.0` (已相对化) |
| `is_flat` | 是否平坦表面 | `True` |

---

## 🔧 二、NPZ文件是怎么制作的？

### 制作流程（prepare_real_data.py）：

```
步骤1: 从文件夹加载PNG
   ├─ 读取 mc0/ 文件夹
   ├─ 找到所有 *.png 文件
   ├─ 解析文件名: scan_000000_x12558.5_y-6953.3_z-6847.8.png
   │   ├─ scan编号: 000000 (Z-stack序列号)
   │   ├─ X坐标: 12558.5 μm
   │   ├─ Y坐标: -6953.3 μm  
   │   └─ Z坐标: -6847.8 μm (绝对位置)
   └─ 按scan排序，加载所有PNG

步骤2: 图像预处理
   ├─ 转为灰度图 (如果是彩色)
   ├─ 归一化到 [0,1]
   └─ 堆叠为 (N_z, H, W) 数组

步骤3: 估计焦面
   ├─ 计算每张图的Brenner梯度(清晰度)
   ├─ 找到清晰度最高的帧 → focus_index
   └─ 将Z位置相对化(焦面=0)

步骤4: 保存为NPZ
   └─ np.savez_compressed(
         'sample_0000.npz',
         images=images,           # (41, 1024, 1376)
         z_positions=z_positions, # (41,)
         focus_index=focus_index, # 标量
         focus_z=focus_z,         # 标量
         is_flat=True             # 标量
       )
```

### 关键代码：

```python
# 1. 从文件名解析Z坐标
def parse_filename(filename):
    # scan_000000_x12558.5_y-6953.3_z-6847.8.png
    idx = extract_scan_number(filename)  # → 0
    z = extract_z_position(filename)     # → -6847.8
    return {'idx': idx, 'z': z}

# 2. 加载图像并预处理
images = []
z_positions = []
for png_file in sorted(folder.glob("*.png")):
    img = Image.open(png_file)
    arr = np.array(img, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)  # 转灰度
    arr = arr / arr.max()        # 归一化
    images.append(arr)
    z_positions.append(parsed['z'])

images = np.stack(images, axis=0)  # (41, 1024, 1376)

# 3. 找焦面（Brenner梯度最大处）
brenner_scores = [brenner_gradient(img) for img in images]
focus_index = np.argmax(brenner_scores)

# 4. Z位置相对化
z_positions = z_positions - z_positions[focus_index]

# 5. 保存
np.savez_compressed(
    'sample_0000.npz',
    images=images,
    z_positions=z_positions,
    focus_index=focus_index,
    focus_z=0.0,
    is_flat=True
)
```

---

## 📖 三、NPZ文件是怎么读取的？

### 训练时的读取流程：

```
训练脚本(train_picl.py)
  ↓
create_dataloaders()
  ↓
ZStackDataset(data_dir='data/real')
  ↓
_preload_metadata()
  ├─ 遍历 data/real/*.npz
  ├─ np.load(f) 加载每个文件
  └─ 提取元数据: z_positions, focus_index
  ↓
__getitem__(idx)
  ├─ 随机选一个NPZ文件
  ├─ 采样anchor图像 (某个Z位置)
  ├─ 采样positive图像 (Δz < 2μm的相近帧)
  ├─ 采样negative图像 (Δz > 5μm的远帧)
  ├─ 随机裁剪224×224 patches
  └─ 返回三元组:
     {
       'anchor': (1, 224, 224),     # 锚点图像
       'positive': (1, 224, 224),   # 正样本(相近Z)
       'negative': (1, 224, 224),   # 负样本(远Z)
       'z_anchor': -280.0,          # Z坐标
       'z_pos': -300.0,
       'z_neg': 20.0,
       'dz_pos': 20.0,              # Z差异
       'dz_neg': 300.0
     }
  ↓
DataLoader批处理
  └─ 返回batch: (16, 1, 224, 224)
```

### 关键代码：

```python
# 数据加载器
class ZStackDataset(Dataset):
    def _preload_metadata(self):
        for f in self.files:
            data = np.load(f)  # 加载NPZ
            self.metadata.append({
                'z_positions': data['z_positions'],
                'focus_index': int(data['focus_index']),
                'n_z': len(data['z_positions']),
                'path': f
            })
    
    def __getitem__(self, idx):
        # 随机选文件
        file_idx = random.randint(0, len(self.files))
        meta = self.metadata[file_idx]
        data = np.load(meta['path'])  # 再次加载
        
        images = data['images']       # (41, 1024, 1376)
        z_pos = data['z_positions']   # (41,)
        
        # 采样三元组
        anchor_idx = random.randint(0, n_z)
        pos_idx = find_close_z(anchor_idx, delta<2)
        neg_idx = find_far_z(anchor_idx, delta>5)
        
        # 裁剪patch
        patch = images[idx, top:top+224, left:left+224]
        
        return {
            'anchor': torch.from_numpy(anchor_patch),
            'positive': torch.from_numpy(pos_patch),
            'negative': torch.from_numpy(neg_patch),
            ...
        }
```

---

## ❓ 四、为什么300组数据只有几十组？

### 问题原因：

**数据预处理脚本(prepare_real_data.py)没有完成运行！**

```
预期：处理300个mc文件夹(mc0~mc299)
实际：只处理了约90个就被中断了
```

### 中断原因：

1. **运行时间过长**：每个文件夹要加载41张1024×1376的图
2. **手动停止或超时**：之前运行时多次超时/中断
3. **进程被杀死**：多次用taskkill停止了预处理进程

### 解决方案：

```bash
# 完成剩余数据预处理
cd C:\Users\dengyu\Desktop\科研\autofocus
python prepare_real_data.py
```

这会将所有300个mc文件夹转换为NPZ格式。

### 验证数据量：

```bash
# 查看已处理数量
dir "autofocus\data\real" /b | find /c /v ""

# 应该看到约300个(或接近)
```

---

## 💡 总结

| 问题 | 答案 |
|------|------|
| **NPZ怎么制作？** | 从PNG加载 → 灰度化 → 归一化 → 找焦面 → 保存 |
| **包含什么内容？** | images(41张图) + z_positions + focus_index等 |
| **怎么读取？** | np.load()加载，返回字典访问各字段 |
| **为什么只有几十组？** | 预处理脚本没运行完，需要重新执行 |
