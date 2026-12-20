# 程式導讀：G1 找球、碰球（ball29b）

2026-12-12 整理。行號對應 commit d6e3566，之後改程式行號會變，請用函式名稱找。
檔案都在 `src/humanoid_table/` 底下。實驗結果看 `docs/EXPERIMENTS.md`。

## 目前最好的版本
> 2026-12-20 更新：最好的組合改成 ball29b model_3498 + 倒裝雷達找球（`mdp/lidar_search.py`）+ 碰到就出下一顆，
> 任務 `Isaac-G1-29-Ball-d-Play-v0`：5 顆全完成 99 %，每顆 4.9 秒，5 顆平均 24.4 秒（最快 10.4 秒），跌倒 1 %。
> 實機 MID-360 是倒裝（URDF 寫正裝，不要照 URDF）。下面是 2026-12-12 的 ball29b 說明（相機 + 往右轉）。

- 模型：`/home/wayne/IsaacLab/logs/rsl_rl/g1_ball29/2026-12-11_20-20-46_ball29b/model_3498.pt`
- 備份：`assets/policies/ball29b_policy.pt`（.pt 被 .gitignore 排除，只在這台電腦上）
- 要搭配：`Isaac-G1-29-Ball-b` 環境裡的找球規則 + 走路模型 walk29f（`assets/policies/walk29f_policy.pt`）
- 成績（200 隻，5 顆球，任何方向，45 秒）：全碰到 86 %，每顆 7.5 秒，5 顆平均 36.5 秒、最快 25 秒，跌倒 3 %

看畫面：
```bash
cd /home/wayne/IsaacLab && source /home/wayne/env_isaaclab3/bin/activate
export PYTHONPATH=/home/wayne/humanoid_ws/src OMNI_KIT_ACCEPT_EULA=YES
R=$PWD/logs/rsl_rl/g1_ball29/2026-12-11_20-20-46_ball29b
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-G1-29-Ball-b-Play-v0 \
  --external_callback humanoid_table.register --num_envs 4 --viz kit --enable_cameras --checkpoint $R/model_3498.pt
```
測成績：
```bash
./isaaclab.sh -p /home/wayne/humanoid_ws/src/humanoid_table/scripts/eval_ball.py --headless --enable_cameras \
  --module ball29_env_cfg --cfg G1Ball29bEnvCfg_PLAY --num_envs 200 --policy $R/exported/policy.pt
```

## 一、重點：系統怎麼串起來
```
深度相機影像 -> 上層策略（10 Hz） -> 找球規則 -> 走路模型 walk29f（50 Hz） -> 關節
```

| 檔案 | 做什麼 |
|---|---|
| `ball29_env_cfg.py` | 總設定：場景、相機、球、觀測、獎勵、結束條件。ball29b 從第 267 行開始 |
| `mdp/walker_action.py` | 把上層的 3 個數字（前進、側移、轉向）交給凍結的 walk29f 執行 |
| `mdp/search_rule.py` | 「看不到球就原地右轉」規則、找球每秒扣分 |
| `mdp/ball.py` | 球的規則：放在哪、怎樣算碰到、等待 1 秒、算分 |
| `mdp/observations.py` | 深度影像處理：雜訊、破洞 |
| `walk29_env_cfg.py` | 走路模型的訓練設定（第一階段） |
| `agents/rsl_rl_ppo_cfg.py` | PPO 和 CNN 設定（`G1Ball29PPORunnerCfg`，第 188 行） |
| `scripts/eval_ball.py` | 評估程式 |
| `__init__.py` | 任務名稱註冊 |
| `robots.py` | 機器人模型（USD）設定 |

## 二、關鍵：改錯會壞掉
1. **走路模型的輸入要和它訓練時一模一樣**（`walker_action.py` 的 `_walker_obs`，第 66 行）
   - 順序、縮放（角速度 x0.2、關節速度 x0.05）、5 步歷史、重置後歷史要填滿，都要一致。錯了不一定會報錯，只會走壞。
   - 每 4 個物理步跑一次（50 Hz），輸出 x0.25 加上預設角度才是關節目標（第 85-89 行）。
2. **指令範圍**（`ball29_env_cfg.py` 第 47 行 `WALKER_RANGES`）
   - 上層輸出 -1~1，線性換成：前進 -0.5~1.5 m/s、側移 -0.3~0.3 m/s、轉向 -1~1 rad/s。
   - 輸出 0 不是停止，而是前進 0.5 m/s。前進要停，輸出要是 -0.5。
   - 改了範圍，舊的上層模型就不能直接用。
3. **找球規則**（`search_rule.py` 的 `SearchTurnRule`）
   - 看過的球離開畫面超過 1 秒才開始右轉；新球不在畫面裡就馬上轉。
   - 轉到球進入畫面寬度中間 30 % 才停（`stop_center`）。看到邊緣就停的話，成功率只有 6 %（中間 30 % 是 66 %）。
   - 碰到球後的等待期間，規則不介入。
4. **上層看到的「上一個指令」必須是實際送出的指令**（`ball29_env_cfg.py` 的 `_obs_actual_command`，第 282 行）
   - 用 ball29a 測：看自己的輸出 54.5 %，看實際指令 65.5 %。
5. **找球每秒扣 1 分**（`ball29_env_cfg.py` 第 278 行 `seek_time`，權重 -10）
   - 「靠近球」的獎勵加起來約等於距離，走快走慢分數差不多，所以要另外給快的壓力。
   - ball29b 同時改了三件事（規則進環境、扣分、全方向），沒有分開測，所以不確定變快有多少是來自扣分。
6. **用 model_3498，不要用 model_3499**
   - 3499 是自動接續多練 1 輪，已經壞掉。原因不確定。

## 三、容易忽略的細節
1. **獎勵要乘 0.1 秒**：每步分數 = 權重 x 數值 x 0.1。權重 300 實際是 +30，-400 實際是 -40。
2. **註解和實際不一致**（`ball29_env_cfg.py` 第 186 行）
   - 註解寫等待結束時「站著」才給 +30，但 `ball_success_after_wait`（`ball.py` 第 397 行）只看等待期間有沒有跌倒，動來動去也給。
   - 站著不動只有 `wait_still` 獎勵，每顆最多 3 分。這可能是它碰到後不停的原因。
3. **碰到球不需要停**（第 102 行 `still_lin=1.0e3`，等於關掉速度條件）。離球表面 5 cm 內就算碰到。
4. **不只手算碰到**（第 52 行 `TOUCH_PROXIES_29`）：手、手肘、腹部、胸口、頭都算。
5. **球沒有碰撞**：球只給相機看，機器人會穿過去。
6. **相機和真機不同**：模擬往下 20 度（`ball_touch_env_cfg.py` 第 45 行），真機 D435 是 47.6 度。相機也只看得到地面和球，看不到自己的手。
7. **找球規則用了模擬的正確答案**：`ball_in_view` 用球的真實位置判斷看不看得到。上真機要換成深度影像的球偵測。上層策略本身只看深度影像、角速度、重力方向、上一個指令。
8. **新球的位置**（`ball.py` 的 `place_ball`）：以機器人當下的位置和朝向為準，1~5 m，而且要在場地中心 4 m 內；找不到位置時往場地中心放。
9. **深度影像的 0 有三種意思**：太近（< 0.3 m）、沒打到東西、隨機破洞（2 %）。超過 6 m 的算 6 m。
10. **GPU 記憶體**：每次收集 24 步、分 4 批。48 步會超過 8 GB。
11. **課程等級只存在記憶體**：ball29b 沒用課程。再用 ball29a 的課程時，暫停後接續會從等級 0 開始。
12. **測試用平均動作，訓練有隨機雜訊**：model_3498 在訓練環境測是 2.37 顆 / 20 秒，跟訓練紀錄一樣，所以影響很小。

## 四、想自己調，先看這些
| 想改什麼 | 在哪裡 |
|---|---|
| 更快碰到球 | `ball29_env_cfg.py` 第 278 行 `seek_time` 權重（要重新訓練） |
| 碰到後停下來 | `ball29_env_cfg.py` 第 189 行 `wait_still` 權重（要重新訓練） |
| 找球轉速 | `search_rule.py` 第 132 行 `search_wz`（超過 -1 會被截掉，walk29f 實際約 0.9 rad/s） |
| 轉到多中間才停 | `search_rule.py` 第 134 行 `stop_center` |
| 球離開畫面多久才轉 | `search_rule.py` 第 135 行 `memory_s` |
