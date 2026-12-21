# 双仓库 GitHub 上传与新电脑完整复刻指南

本指南同时适用于你手上的 **两个遥操作仓库**：
1. **仓库 1（新版 · 主力开发版）**：`hand_teleop_rejshand` / `third_party/vr_teleop/github_release`
   - 包含 `v0` → `v0.2.20` 全部调优成果：3D 世界坐标标定、单指/手背识别优化（`v0.2.13`）、左手镜像仿真（`v0.2.18`）、RM65 网口直连左手实物控制与 `70..1000` 安全限位（`v0.2.19`）以及低延迟自适应滤波（`v0.2.20 / 做了第一版滤波`）。
2. **仓库 2（原始参考版 · 完整实验历史）**：`/home/ljl/project/lingqiaoshou/vr_teleop-master/github_release`
   - 完整保留早期探索阶段的 **30 个提交与 12 个分支**（`good/idxfix-diag`、`good/tip-push-3f`、`good/middle-push`、`diag/*`、`backup/before-rollback` 等），内置精简运行时资产（`03_runtime_assets/`，约 `16M`）。

---

## 第一部分：先从当前电脑上传到 GitHub

> 建议在 GitHub 上分别创建两个仓库，例如：`vr-teleop-inspire-release`（仓库 1）和 `vr-teleop-legacy-history`（仓库 2）。

### 1. 上传仓库 1（新版）

仓库 1 有两种上传方式，按需二选一：

- **方式 A（只上传最新完整可运行版 `v0.2.20 / 做了第一版滤波`，分类最清晰，体积约 `17M`）**：
  ```bash
  cd /home/ljl/project/hand_teleop_rejshand/third_party/vr_teleop/github_release
  git init -b master
  git add .
  git commit -m "release: vr_teleop v0.2.20 (做了第一版滤波) 分类完整可运行归档"
  git tag -a v0.2.20 -m "做了第一版滤波 (v0.2.20)"
  git remote add origin <你的仓库1 GitHub SSH 或 HTTPS 地址>
  git push -u origin master --tags
  ```
- **方式 B（若你还想在 GitHub 上对新版仓库直接 `git checkout` 回退全部 `v0` ~ `v0.2.20` 的 36 个历史版本）**：
  外层仓库 `/home/ljl/project/hand_teleop_rejshand` 的 `.git` 只有 `2.6M`，包含全部 36 个提交与 12 个标签；可将外层仓库推至 GitHub：
  ```bash
  cd /home/ljl/project/hand_teleop_rejshand
  git remote add origin <你的仓库1历史库 GitHub 地址>
  git push -u origin master --tags
  ```
  *(注意：外层仓库的 `.gitignore` 默认屏蔽了模型 STL 与 OpenNI Redist，因此新电脑若克隆外层仓库回退历史版本，仍需配合方式 A 里的 `03_vr_teleop/third_party/` 与 `OpenNI-Linux-x64-2.3/Redist` 使用。)*

### 2. 上传仓库 2（原始历史版，保留全部 30 提交 + 12 分支）

`vr_teleop-master/github_release` 已经是打包干净的完整 Git 仓库（`.git` 仅 `8.3M`），直接关联远程并全分支+全标签推送即可：

```bash
cd /home/ljl/project/lingqiaoshou/vr_teleop-master/github_release
git remote add origin <你的仓库2 GitHub SSH 或 HTTPS 地址>
git push -u origin --all
git push origin --tags
```

---

## 第二部分：在新电脑上从零复刻（Ubuntu 22.04 x86_64）

### 步骤 1：安装基础系统工具与 Conda

```bash
# 1. 基础命令行与 OpenGL / USB / 相机依赖
sudo apt update
sudo apt install -y git curl wget libusb-1.0-0 libgl1-mesa-glx libglib2.0-0 net-tools

# 2. 若新电脑没有 Miniconda，下载并安装：
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda3"
"$HOME/miniconda3/bin/conda" init bash
source ~/.bashrc
```

### 步骤 2：在 GitHub 拉取并复刻【仓库 1（新版）】

```bash
# 1. 克隆仓库
git clone <你的仓库1 GitHub 地址> vr_teleop_v2
cd vr_teleop_v2

# 2. 重建 vr_teleop Python 3.12 Conda 环境
conda env create -f 02_environment/environment_vr_teleop.yml
conda activate vr_teleop

# 3. 安装仓内自带的可编辑依赖 AnyDexRetarget
pip install --no-deps -e ./03_vr_teleop/third_party/AnyDexRetarget
```

#### 验证与运行仓库 1：

```bash
# (A) 纯仿真运行（右手对着摄像头，MuJoCo 镜像显示左手）
python 03_vr_teleop/example/teleop_sim_camera.py --hand-side left

# (B) 原右手 MuJoCo 仿真
python 03_vr_teleop/example/teleop_sim_camera.py --hand-side right

# (C) 无深度设备或仅普通 USB 摄像头时加 --no-depth
python 03_vr_teleop/example/teleop_sim_camera.py --hand-side left --no-depth

# (D) 录制片段 / 同屏录制 / 离线评测
python 04_scripts/record_hand_clip.py
python 04_scripts/record_live_teleop.py
python 04_scripts/eval_vr_teleop_clip.py --clip-dir ./outputs/recorded_clip --out-dir ./outputs/eval_vis
```

#### 新电脑连接 RM65 + 左手因时灵巧手实物步骤（仅仓库 1 支持）：

1. 网线连接电脑网口（或 Type-C 转网口）与 RM65 控制器，配置同网段 IP（示例网卡名 `enx00e04c680888`）：
   ```bash
   sudo ip addr add 192.168.1.100/24 dev <你的有线网卡名>
   ping -c 3 192.168.1.18
   nc -zv 192.168.1.18 8080
   ```
2. 浏览器打开 RM65 网页示教器 `http://192.168.1.18`，确保 **扩展 -> 末端控制 -> 工具端电源输出 = `12V`**。
3. 执行只读查询与真机遥控：
   ```bash
   python 03_vr_teleop/real_control/test_hand_ethernet.py --ip 192.168.1.18 --query-only
   python 03_vr_teleop/example/teleop_sim_camera.py --hand-side left --rm65-ip 192.168.1.18
   python 03_vr_teleop/real_control/teleop_real_camera_hand.py --ip 192.168.1.18
   ```

---

### 步骤 3：在 GitHub 拉取并复刻【仓库 2（原始历史版）】

```bash
# 1. 克隆完整历史仓库（含全部分支和标签）
git clone <你的仓库2 GitHub 地址> vr_teleop_master_legacy
cd vr_teleop_master_legacy

# 2. 若前面还没装过 vr_teleop 环境，执行下面这句；若已建好可跳过
# conda env create -f 02_environment/environment_vr_teleop.yml
conda activate vr_teleop

# 3. 一键展开 03_runtime_assets/ 到 .gitignore 忽略目录并安装 AnyDexRetarget
bash 02_environment/setup_runtime.sh
```

#### 运行与回退仓库 2 任意历史版本：

```bash
# 运行最新归档版 master
python example/teleop_sim_camera.py

# 查看全部 12 个分支与 30 个提交
git log --graph --oneline --decorate --all

# 回退/切换到任意历史版本并直接运行（模型与 OpenNI Redist 不会被删除）
git checkout good/idxfix-diag
git checkout orig/master
git checkout 953f4e8

# 如果在历史旧提交中使用 Astra Pro 深度流（旧提交曾写死 /home/ljl/project/lingqiaoshou/vr_teleop-master 路径）：
sudo mkdir -p /home/ljl/project/lingqiaoshou
ln -s "$(pwd)" /home/ljl/project/lingqiaoshou/vr_teleop-master

# 用完切回 master
git checkout master
```

---

## 第三部分：新电脑常见硬件/环境排错速查

1. **Astra Pro 摄像头设备权限不足 / OpenNI2 打不开深度**：
   - 将当前用户加入 `video` 和 `plugdev` 组并注销重登：`sudo usermod -aG video,plugdev "$USER"`；
   - 若插拔强退后 OpenNI2 卡死，拔插一下 Astra Pro USB 线，或在仓库 1 中加 `--no-depth` 以纯 RGB 运行。
2. **摄像头编号不对（`--camera-id`）**：
   - 用 `ls /dev/video*` 或 `v4l2-ctl --list-devices` 查看设备号后通过 `--camera-id <编号>` 指定。
3. **无显示器 / 无头验证报错 OpenGL / GLFW**：
   - 加环境变量 `MUJOCO_GL=egl`。

---

## 第四部分：各仓库历史版本详细清单文档位置

- **仓库 2（`vr_teleop-master` 原始版）**：[`历史版本与回退指南.md`](./历史版本与回退指南.md)
- **仓库 1（`hand_teleop_rejshand` 新版）**：位于 `/home/ljl/project/hand_teleop_rejshand/third_party/vr_teleop/github_release/01_docs/版本清单与回退指南.md`
