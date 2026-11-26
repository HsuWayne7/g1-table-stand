# G1 走到桌前站好（人形機器人課程期末專題）

Unitree G1 在 Isaac Lab 裡，從房間任意位置與朝向出發，走到固定桌子前的固定站位點、面向桌子、停下並回到穩定站姿。
之後（第二階段）用 IK 讓手伸到桌上的方塊，研究「停止誤差」對「手能不能碰到方塊」的影響。

目前做的是 **方法 3：端到端 PPO**（RSL-RL），只控制腿部 12 個關節，手臂固定在預設姿勢。

- 實驗紀錄（每一版改了什麼、結果、問題）：[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
- 程式：`src/humanoid_table/`（不修改任何 Isaac Lab 官方檔案）

## 環境
- Isaac Lab 3.0.0（`/home/wayne/IsaacLab`）、Isaac Sim 6.0.1、RSL-RL 5.0.1
- venv：`/home/wayne/env_isaaclab3`
- GPU：RTX 4060 8 GB（2048 環境約 5 GB）

## 怎麼執行
所有指令都在 `/home/wayne/IsaacLab` 下執行，而且要先啟用 venv：

```bash
source /home/wayne/env_isaaclab3/bin/activate
cd /home/wayne/IsaacLab
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=/home/wayne/hunanoid_ws/src
```

訓練：
```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-G1-TableStand-v0 \
  --external_callback humanoid_table.register --num_envs 2048 --max_iterations 3000 --run_name <名稱> --headless
# 從舊模型繼續：加 --resume --load_run <資料夾名> --checkpoint model_XXXX.pt
```

開視窗看（`--checkpoint` 要給完整路徑）：
```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-G1-TableStand-Play-v0 \
  --external_callback humanoid_table.register --checkpoint <完整路徑>/model_XXXX.pt --viz kit
```

診斷（不開視窗，128 個起點，印出成功率、距離分布、姿勢等；需要 play 先匯出 `exported/policy.pt`）：
```bash
./isaaclab.sh -p /home/wayne/hunanoid_ws/src/humanoid_table/scripts/diag_policy.py \
  --policy <run 資料夾>/exported/policy.pt --headless
```

## 檔案
| 檔案 | 內容 |
|---|---|
| `src/humanoid_table/__init__.py` | 註冊任務 `Isaac-G1-TableStand-v0` / `-Play-v0` |
| `src/humanoid_table/scene_cfg.py` | 桌子、方塊、站位點、撞桌感測器 |
| `src/humanoid_table/table_stand_env_cfg.py` | 環境設定：觀測、動作、獎勵、結束條件、課程、隨機化 |
| `src/humanoid_table/mdp/` | 自訂的獎勵、觀測、事件、課程、結束條件 |
| `src/humanoid_table/agents/rsl_rl_ppo_cfg.py` | PPO 設定（非對稱 actor-critic） |
| `src/humanoid_table/scripts/test_scene.py` | 場景與撞桌偵測測試 |
| `src/humanoid_table/scripts/diag_policy.py` | 策略診斷 |
