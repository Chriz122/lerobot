# ACT + IBVS 瓶子夾取（`ibvs_assist`）

## 免示教 XYZ 夾取（預設）

從 repo 根目錄執行下方的 [YOLOE-26-seg rollout](#yoloe-26-seg-rollout)。ACT 負責接近與決定手腕姿態，腕部 IBVS 接手 XYZ 微調、前進、閉爪和抬高。每臂最多接手一次，之後由 ACT 搬運與放置。

1. 腕部 D405 以同一影格的彩色影像和對齊深度進行偵測。SAM 3.1 和 YOLOE 使用瓶身遮罩質心及其附近的有效遮罩深度中位數。OWLv2 使用框中心。左右邊被裁切時略過該次量測。
2. 將質心反投影到相機座標，再用手眼外參轉到夾爪座標。假設瓶子直立、瓶身近似圓柱，用框寬、深度與焦距估算半徑，沿水平視線從近側表面推估瓶軸。上下被裁切時維持接手時的高度。
3. 預抓點位於兩指抓取中心沿夾爪 +Z 軸前方 10 cm。連續三次看到同一瓶、深度在 35 cm 內、距預抓點投影 120 px 內、位置誤差不超過 8 cm 才接手。保持手腕姿態，修正瓶軸相對預抓點的三維誤差。
4. 連續三次有效偵測誤差小於 3 mm 後，沿夾爪軸前進預抓距離，閉爪並抬高 5 cm。最後前進段以運動學執行。接手時可見到瓶身並不代表已成功夾住。

預設相機相對抓取中心的名義安裝值為 RPY `[-35, 0, 90]°`、平移 `[0.04, 0, -0.08] m`。可透過 `--strategy.handeye_left`、`--strategy.handeye_right` 分別指定 JSON，僅讀取 `r_tcp_cam`（3×3 旋轉矩陣）及 `cam_p_tcp`（三維平移，公尺）。平移以兩指抓取中心為原點，軸向與手腕 TCP 一致。安裝偏差會直接影響抓取位置。

## 檔案

| 檔案 | 內容 |
|---|---|
| `ibvs_assist.py` | lerobot-rollout 策略 `--strategy.type=ibvs_assist`；`rollout_home.py` 會自動註冊 |
| `servo.py` | 單臂狀態機：等待觸發 → 伺服 → 下降 → 夾取 → 提起 → 交回 |
| `detector.py` | OWLv2、YOLOE-26-seg、SAM 3.1 的背景偵測行程 |
| `kinematics.py` | Pinocchio 單臂運動學（`OPENARM_URDF`） |
| `test_grasp_servo.py` | 離線閉迴路測試：真實 URDF 運動學 + 合成相機 |
| `test_detector.py` | 偵測後處理的測試（合併重複框、遮罩深度），不需模型 |

## 只觀察接手時機

```bash
python -m openarm_src.rollout_home --strategy.type=ibvs_assist --strategy.observe_only=true \
  --policy.path=$HOME/models/act_openarm_200k/400000/pretrained_model --duration=45 \
  --robot.type=bi_openarm_follower \
  --robot.left_arm_config.port=can1 --robot.left_arm_config.side=left \
  --robot.right_arm_config.port=can0 --robot.right_arm_config.side=right \
  --robot.id=bi_follower \
  --robot.cameras='{"ego": {"type": "intelrealsense", "serial_number_or_name": "239222300027", "width": 640, "height": 480, "fps": 30}, "wrist_left": {"type": "intelrealsense", "serial_number_or_name": "353322271140", "width": 424, "height": 240, "fps": 30}, "wrist_right": {"type": "intelrealsense", "serial_number_or_name": "353322271542", "width": 424, "height": 240, "fps": 30}}' \
  --fps=30
```

這一步完全由 ACT 控制。終端機會印出 `觀察模式：達到接手條件`，確認接手時機合理後再進行下一步。

## 實際接手

把上面的 `--strategy.observe_only=true` 拿掉。只想先測一支手臂時加 `--strategy.arms=left`。

## ACT 與 ACT+IBVS 交錯盲測

```bash
python -m openarm_src.eval_trials \
  --ckpts act=$HOME/models/act_openarm_200k/400000/pretrained_model \
          act_ibvs=$HOME/models/act_openarm_200k/400000/pretrained_model \
  --ibvs act_ibvs --trials 10 --duration 45 --n-objects 2 --blind --log eval_ibvs.csv \
  -- --robot.type=bi_openarm_follower ...（與上面相同的 robot / cameras 參數）
```

- 只傳給 IBVS 回合的參數用 `--ibvs-arg`，例如 `--ibvs-arg=--strategy.arms=left`。
- 看統計：`python -m openarm_src.eval_trials --summary --log eval_ibvs.csv`。

## YOLOE-26-seg rollout

預設使用 YOLOE-26s-seg。在 `lerobot` 環境中確認已安裝 Ultralytics 和 CLIP，並將 `yoloe-26s-seg.pt` 與 `mobileclip2_b.ts` 放在 `~/models/yoloe/`。如需安裝依賴，可執行以下指令。

```bash
uv pip install --upgrade ultralytics 'git+https://github.com/ultralytics/CLIP.git'
```

從 repo 根目錄執行。確認 USB 重新連線後的通道仍對應左、右從臂。

```bash
export OPENARM_URDF="$HOME/ros2_ws/src/openarm_description/assets/robot/openarm_v1.0/urdf/example/v1.urdf"
OPENARM_HOME="$PWD/openarm_src/reset.json" python -m openarm_src.rollout_home \
  --strategy.type=ibvs_assist --strategy.detector=yoloe \
  --strategy.yoloe_model="$HOME/models/yoloe/yoloe-26s-seg.pt" \
  --policy.path="$HOME/models/act_openarm_v3/400000/pretrained_model" \
  --task="Put the bottles on the tray." --duration=45 --fps=30 --device=cuda \
  --robot.type=bi_openarm_follower --robot.id=bi_follower \
  --robot.left_arm_config.port=can1 --robot.left_arm_config.side=left \
  --robot.right_arm_config.port=can0 --robot.right_arm_config.side=right \
  --robot.cameras='{"ego":{"type":"intelrealsense","serial_number_or_name":"239222300027","width":640,"height":480,"fps":30},"wrist_left":{"type":"intelrealsense","serial_number_or_name":"353322271140","width":424,"height":240,"fps":30},"wrist_right":{"type":"intelrealsense","serial_number_or_name":"353322271542","width":424,"height":240,"fps":30}}'
```

每支手臂最多接手一次。夾取並抬高或中止後，ACT 會從當前姿態重新規劃搬運、放置與鬆爪。ego 影像供 ACT 使用。

加 `--strategy.observe_only=true` 可先看是否達到接手條件，由 ACT 控制全程。

## 偵測器選項

預設以 [YOLOE-26-seg](https://docs.ultralytics.com/models/yoloe) 同批處理左右腕影像。兩臂使用 `bottle` 時共用一個模型。指定不同瓶種時，若另需通用的 `bottle` 查詢，才載入第二個模型。仍可指定 `--strategy.detector=sam3.1` 或 `--strategy.detector=owlv2`。

## 每次 rollout 的紀錄（`openarm_src/grasp/runs/<時間>/`）

| 檔案 | 內容 |
|---|---|
| `ibvs.log` | 接手前逐幀紀錄影格年齡（age）、框數、最高分數、未接手原因或連續符合次數。超過 300 ms 的影格不參與控制。 |
| `ego_raw.mp4` / `ego_yoloe_tracking.mp4` | 整段 ego 相機影片；ego 沒有執行 YOLOE，標註版只顯示相機名稱與狀態。 |
| `wrist_left_raw.mp4` / `wrist_left_yoloe_tracking.mp4` | 左腕 raw 影片，以及含 YOLOE 遮罩／框、目標位置與有效追蹤點的影片。 |
| `wrist_right_raw.mp4` / `wrist_right_yoloe_tracking.mp4` | 右腕 raw 影片，以及含 YOLOE 遮罩／框、目標位置與有效追蹤點的影片。 |
| `<side>_idle.png` | 結束時仍在等待接手且收到偵測影像，儲存最高分的原始腕部畫面。若全程無框，保留第一張。 |
| `<side>_takeover.png` | 接手當下的腕部影像，標出鎖定的瓶子及追蹤點 |
| `<side>_done.png` / `<side>_aborted.png` | 結束當下的影像 |
| `<side>_trace.csv` | 接手期間每次偵測的框、分數、深度、誤差、TCP 高度；`locked` = 這幀有對上鎖定的瓶子，`lock_d_mm` = 最近的框離鎖定位置多遠，`lock_x/y/z` = 鎖定位置 |

影片在 rollout 控制迴圈中以非阻塞方式錄製，使用 ffmpeg 的 H.264 (`libx264`) MP4 編碼，取樣速率為 `--fps`；請先確認系統可執行 `ffmpeg`，且其 build 含 `libx264`。現有 PNG 階段快照與 CSV 紀錄仍會照常保存。若錄影佇列滿載，log 會列出略過的同步影格數。舊 run 若沒有逐幀相機影像，無法事後重建完整影片。

## 可調參數（`--strategy.<name>`）

| 參數 | 預設 | 說明 |
|---|---|---|
| `arms` | `left,right` | 哪些手臂可以接手 |
| `observe_only` | `false` | 只偵測、不接手 |
| `pregrasp_m` | 0.10 | 免示教模式的預抓距離（公尺） |
| `detector` | `yoloe` | 偵測器選項為 `owlv2`、`yoloe` 或 `sam3.1` |
| `yoloe_model` | `~/models/yoloe/yoloe-26s-seg.pt` | `detector=yoloe` 時的權重 |
| `sam31_model` | `~/models/sam3.1/sam3.1_multiplex.pt` | `detector=sam3.1` 時的權重 |
| `detector_threshold` | 0.10 | 偵測器輸出框的最低分數（追蹤時也用 0.10） |
| `trigger_score` / `trigger_frames` | 0.25 / 3 | 觸發用的分數門檻與連續次數 |
| `trigger_max_depth_m` | 0.35 | 瓶子比這個近才接手 |
| `min_policy_time_s` | 1.0 | rollout 開始後多久才允許接手 |
| `gain` / `max_speed_m_s` | 1.5 / 0.04 | 伺服增益與最大速度 |
| `lift_m` | 0.05 | 交回 ACT 前往上抬多少（夾到後、中止時都會抬）；0 = 不抬 |
| `detector_hz` | 30 | 偵測頻率上限。實際受推論時間限制：1 台相機約 28 次/s，2 台約 19 次/s |
| `idle_detect_every` | 3 | 有手臂在接手時，閒置手臂的相機每幾拍才偵測一次，讓接手的手臂更快 |
| `trigger_max_px` | 120 | 瓶子特徵離預抓點投影 最多幾 px 才接手，避免選到另一支手臂的瓶子 |
| `track_gate_m` | 0.04 | 接手後只追鎖定的瓶子：框的瓶子點離鎖定位置（水平）最多幾 m。常出現「沒有鎖定的瓶子，最近的框離鎖定的瓶子 4.x cm」時可放寬到 0.06 |
| `query_left` / `query_right` | 空白 | 每支手臂要找的瓶子，例如 `"coca cola bottle"`、`"blue bottle"`；免示教預設為 `bottle` |
| `freeze_other_arm` | `false` | 一支手臂 IBVS 時另一支停住，IBVS 結束後一起交回 ACT |
| `handback_ramp_s` / `handback_start_step_deg` | 2.0 / 0.3 | 交回 ACT 後多久內加嚴 step_guard、起始每拍上限（度）；還是太快就把 0.3 調小或 2.0 調大，0 = 不加嚴 |

夾爪開合角度、收斂門檻與前進速度可在 `servo.py` 的 `ServoConfig` 調整。
