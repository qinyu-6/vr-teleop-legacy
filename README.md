# VR Teleop（原始开发版归档发布包 · 含完整 Git 版本历史）

本仓库由 `/home/ljl/project/lingqiaoshou/vr_teleop-master` 整理生成，**完整保留全部 29 个原始提交与 12 个分支**（已清理原 `.git` 中约 264 MB 悬空临时对象，当前 `.git` 仅几百 KB），并补充了分类目录与最小运行时依赖（约 **16 MB**）。

推送到 GitHub 后，在新电脑上只需重建一次 Conda 环境与本地运行时资产，即可：
1. **开箱运行**摄像头手势识别 + MuJoCo RM65/Inspire Hand 仿真遥操作；
2. **随时 `git checkout` 回退并运行任意历史分支或提交版本**（`good/idxfix-diag`、`good/tip-push-3f`、`orig/master`、`diag/*`、`backup/before-rollback` 等）。

---

## 一、分类目录结构

```text
.
├── README.md                          # 本说明文档
├── .gitignore                         # 保持 third_party/ 与 OpenNI2 运行目录被忽略（切版本不误删），仅放行 03_runtime_assets/
├── 01_docs/                           # 【文档分类】历史版本对照表、新电脑复刻指南与原始文档
│   ├── 新电脑复刻与GitHub迁移完整指南.md # 双仓库从零复刻、硬件联调与 GitHub 推送总指南
│   ├── 历史版本与回退指南.md           # 全部 12 个分支 / 30 个提交清单与回退运行操作指南
│   ├── 原始_README.md                 # 原仓库根目录 README.md 备份
│   └── model_notes.txt                # 原 learn_model/model.txt 学习笔记
├── 02_environment/                    # 【环境分类】Conda / pip / uv 清单与一键初始化脚本
│   ├── environment_vr_teleop.yml      # Conda 环境配置（已移除本机 prefix 与本地路径绑定）
│   ├── requirements_vr_teleop.txt     # pip 精确版本清单
│   ├── setup_runtime.sh               # 一键部署 03_runtime_assets/ 并可编辑安装 AnyDexRetarget
│   ├── pyproject.toml / uv.lock / .python-version
├── 03_runtime_assets/                 # 【运行资产分类】约 16 MB，仅保留实际运行必需文件
│   ├── OpenNI-Linux-x64-2.3/Redist/   # Astra Pro OpenNI2 动态库与驱动
│   ├── AnyDexRetarget/                # 手部重定向源码、YAML 配置与 assets/inspire_hand/
│   ├── rm_models/                     # RM65-6F 机械臂 7 个 STL 模型
│   └── rm65_inspire_dual_assets/      # 双臂/左手 Inspire Hand STL 模型
└── [源码根目录]                       # camera_input/ config/ example/ util/ copy/ learn_model/ viz/
                                       # 保留在根目录以 100% 兼容所有 29 个历史 Git 版本的相对路径与回退
```

---

## 二、在新电脑上从零配置并运行（3 步）

```bash
# 1. 克隆仓库（完整拉取全部分支与标签）
git clone <你的GitHub仓库地址> vr_teleop-master
cd vr_teleop-master

# 2. 重建 vr_teleop Conda 环境
conda env create -f 02_environment/environment_vr_teleop.yml
conda activate vr_teleop

# 3. 部署运行时模型与 OpenNI2 Redist，并安装本地 AnyDexRetarget
bash 02_environment/setup_runtime.sh
```

运行主仿真程序：

```bash
python example/teleop_sim_camera.py
```

---

## 三、回退或对比任意历史版本

```bash
# 查看全部分支与提交历史
git log --graph --oneline --decorate --all

# 切换到任意历史分支或提交（运行时资产会自动保留在忽略目录中，不会被 Git 删除）
git checkout good/idxfix-diag      # 最新实验分支（领先 orig/master 3 个提交）
git checkout orig/master           # 原仓库 master 提交点（e58b8f9）
git checkout good/tip-push-3f      # 3 指掌心推版本
git checkout backup/before-rollback

# 切回包含分类归档与环境脚本的最新版 master
git checkout master
```

更多细节（包括历史提交中 `REDIST_PATH` 硬编码路径在新电脑上的软链接兼容办法）请参阅：
- **全部版本清单与回退指南**：[`01_docs/历史版本与回退指南.md`](./01_docs/%E5%8E%86%E5%8F%B2%E7%89%88%E6%9C%AC%E4%B8%8E%E5%9B%9E%E9%80%80%E6%8C%87%E5%8D%97.md)
- **新电脑完整复刻与双仓库迁移指南**：[`01_docs/新电脑复刻与GitHub迁移完整指南.md`](./01_docs/%E6%96%B0%E7%94%B5%E8%84%91%E5%A4%8D%E5%88%BB%E4%B8%8EGitHub%E8%BF%81%E7%A7%BB%E5%AE%8C%E6%95%B4%E6%8C%87%E5%8D%97.md)
