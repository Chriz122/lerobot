# OpenArm 的 AprilTag PINN-IBVS 實驗

以腕部 D405 的 RGB 畫面對準固定於桌面的 AprilTag。真機預設使用手眼校正的六軸 IBVS。加上 `--xyz-only` 可只修正 X、Y、Z 並保持起跑時的手腕姿態。板中心對準影像幾何中心，位於 D405 RGB 光學座標的 **Z = 120 mm（12 cm）**。使用已知標籤尺寸和 RGB PnP 驗證距離。

## Conda 環境

在實驗用的桌面終端啟用既有的 `lerobot` 環境。後續示教、訓練和報表命令都在同一個終端執行。

```bash
conda activate lerobot
cd ~/lerobot
python -c 'import can, cv2, pinocchio, pyrealsense2, tkinter, torch; assert hasattr(cv2.aruco, "ArucoDetector")'
python -m openarm_src.apriltag_ibvs --help
```

## 瓶子特徵與三方法比較

瓶子模式用 SAM 3.1 的遮罩面積中心作為影像質心，並以參考影格的質心射線與標籤平面的交點定義物體原點。四個伺服點取自瓶身同一塊**平坦、有紋理的矩形標籤**。以左上、右上、右下、左下順序固定點的對應，D405 的 RGB 相機內參、實測標籤尺寸與 PnP 提供每點深度及姿態。這與單顆 AprilTag 共用四個 `(x, y, Z)` 特徵、`8 × 6` 影像 Jacobian、120 mm 目標深度與六軸收斂門檻。畫面上的紫紅叉號是最近一次 SAM 遮罩質心經標籤運動追蹤後的位置。瓶子專用的 `trace.csv` 也會記錄該點。

使用單支瓶子，選有平坦標籤面的瓶身，量測要標記的矩形寬高。參考影像要看得到完整瓶身及四點。先執行下列命令，只連接相機。視窗內依順序點四角，按 Enter 確認，按 R 清除重選。這裡的 30、50 mm 是範例，換成實測尺寸。

```bash
conda activate lerobot
cd ~/lerobot
bottle_dir=openarm_src/apriltag_ibvs/runs/bottle_sam31
python -m openarm_src.apriltag_ibvs bottle-reference \
  --serial 353322271542 --query bottle \
  --label-width-mm 30 --label-height-mm 50 \
  --output "$bottle_dir/reference.json"
```

使用同一個參考檔示教起點、錄製訓練和驗證資料。每次示教使用既有的 leader 跟隨流程。錄製時以小幅 XYZ 和旋轉運動讓四點持續入鏡。

```bash
ibvs() { python -m openarm_src.apriltag_ibvs "$@"; }
rig=(--side right --serial 353322271542
  --urdf ~/ros2_ws/src/openarm_description/assets/robot/openarm_v1.0/urdf/example/v1.urdf
  --handeye openarm_src/grasp/teach_right.json
  --bottle-reference "$bottle_dir/reference.json")

ibvs teach "${rig[@]}" --start "$bottle_dir/start_a.json" --record "$bottle_dir/train.jsonl"
ibvs teach "${rig[@]}" --record "$bottle_dir/val.jsonl"

for model in mlp pinnsformer; do
  ibvs train --model "$model" --data "$bottle_dir/train.jsonl" \
    --validation "$bottle_dir/val.jsonl" --output "$bottle_dir/$model.pt"
done

ibvs run --calibrated "${rig[@]}" --start "$bottle_dir/start_a.json" \
  --checkpoint "$bottle_dir/mlp.pt" --checkpoint "$bottle_dir/pinnsformer.pt" \
  --output "$bottle_dir/trials_6d"
```

SAM 3.1 使用 CUDA 和 `~/models/sam3.1/sam3.1_multiplex.pt`，也可傳入 `--sam31-model`。瓶子模式的起點、錄製及 checkpoint 要使用同一個參考檔與相機設定。此試驗在對齊後保持姿態，閉爪與提起需要另外定義夾取位姿。

## 真機設定

- 預設右腕 D405、follower `can0`、leader `can3`，沿用專案的 424×240 / 30 FPS 設定。請核對相機序號、CAN FD 及馬達既有零點。左側使用 `--side left`，預設改成 `can1` / `can2`。
- 使用有桌面顯示的終端執行 GUI，需 Python Tkinter、RealSense SDK Python bindings、Pinocchio Robotics 和含 OpenArm joints / hand TCP 的 URDF。RealSense 可用專案的 `intelrealsense` extra 安裝。設定 `OPENARM_URDF` 或傳入 `--urdf`。
- 示教資料與 `run --calibrated` 使用手眼 JSON 的 `r_tcp_cam` 和 `cam_p_tcp`，表示從 D405 **RGB 光學座標**到 TCP 的旋轉與公尺平移。先以 leader 確認桌面、相機、手臂和夾爪在整段路徑有足夠間隙。移動到有支撐的姿勢後再退出，follower 斷線時會解除力矩。
- 預設板是 **3×3 個 tag36h11**，ID 由左到右、由上到下為 0–8。量測每個標籤黑框外側邊長，以及相鄰黑框的間隔。以下 30 mm 標籤、10 mm 間隔對應外緣 110 × 110 mm 的板。程式用實際相機內參檢查 12 cm 目標畫面。整板可入鏡時使用九張標籤，超出畫面時自動使用最靠近中心且能完整入鏡的標籤。可用 `--servo-ids 4` 固定選擇中心標籤，並用 `--ids` 輸入實際的板上 ID 順序。指定單張伺服標籤時，目標仍為整塊板中心。若實體是 **一張 3×3 cm 標籤**，改用 `--rows 1 --cols 1 --ids 0 --tag-size-mm 30 --gap-mm 0`，並填入實際 ID。

## 示教和收集

以下 Bash 命令在 repo 根目錄執行。先確認共用參數，再建立此次實驗的工作目錄。

```bash
ibvs() { python -m openarm_src.apriltag_ibvs "$@"; }
rig=(--side right --serial 353322271542 --handeye openarm_src/grasp/teach_right.json --tag-size-mm 30 --gap-mm 10)
exp_dir=openarm_src/apriltag_ibvs/runs/board01
mkdir -p "$exp_dir"

ibvs teach "${rig[@]}" --start "$exp_dir/start_a.json"
```

支撐 leader 再啟動程式。啟動後 leader 使用 OpenArm 的重力補償。手動模式採用 `lerobot-record` 預設的 **30 Hz** 節拍，直接把 leader 的絕對關節角送給 follower。AprilTag 在背景辨識，`--hz` 設定視覺更新及自動伺服的頻率，預設 15 Hz。點 **Follow leader** 或按 **C** 後，follower 開始朝 leader 當下的關節角移動，畫面顯示 `Leader following`。紅燈時仍可手動引導，讓標籤入鏡。相機中斷或 leader 回授過舊時，follower 會保持當下姿勢並顯示原因。

看到任一板上標籤時狀態列變綠，畫面沒有板上標籤時呈紅色。程式啟動時會印出伺服用的 ID。GUI 對伺服標籤畫綠框，其餘可見標籤畫黃框。所有伺服標籤可用於姿態估計時會顯示 `Pose ready`。把手臂停在起點，等五個畫面穩定後按 **Space**，保存 follower 的七個關節與夾爪角度、實測板姿態、角點和原始 PNG。用另一個檔名可示教多個起點。**Esc** 停止控制增量並保持當下姿勢，**Q** 關閉 GUI。退出前先支撐兩支手臂。

訓練與驗證各錄獨立的 JSONL。按 **C** 後，在伺服標籤都可見時緩慢改變 XYZ 和三個旋轉軸，包含不同距離、方向和速度。確認 GUI 的 `Recorded transitions` 有增加，結束錄製時終端也會顯示總筆數。每筆資料的 `tcp_xyz_m` 是第一幀時 TCP 在 OpenArm URDF 基座座標系的 XYZ，單位為公尺。攝影機速度由 follower 編碼器的正運動學及手眼外參估計。訓練讀到舊版 `q_rad` 記錄時，會用相符的 `OPENARM_URDF` 或 `--urdf` 即時計算 XYZ。示教、錄製資料與試驗須使用相同的伺服標籤。比較用的起點保留給試驗。

```bash
ibvs teach "${rig[@]}" --record "$exp_dir/train_01.jsonl"
ibvs teach "${rig[@]}" --record "$exp_dir/val_01.jsonl"

for model in mlp pinnsformer; do
  ibvs train --model "$model" --data "$exp_dir/train_01.jsonl" \
    --validation "$exp_dir/val_01.jsonl" --epochs 100 \
    --output "$exp_dir/$model.pt"
done
```

## 模型與損失

`pinn.py` 的網路輸入為初始角點 $s_0$、各角點反深度 $1/Z_0$、TCP 位置 $(x,y,z)$ 和相對時間 $t$。MLP 使用 64 維 tanh 嵌入與一個殘差區塊。PINNsFormer 使用四個 64 維偽時間 token、四頭編碼器自注意力、解碼器交叉注意力及可學習的 Wavelet 激活。[PINNsFormer 原論文](https://arxiv.org/abs/2307.11833)

```mermaid
flowchart LR
    state["AprilTag 角點、深度、TCP XYZ、時間"] --> mlp["MLP · 64 維 · 殘差區塊"]
    state --> transformer["PINNsFormer · 4 個時間 token · 注意力 · Wavelet"]
    mlp --> head["有界 ΔJ · 每個角點 2×6"]
    transformer --> head
    state --> ls["解析影像 Jacobian Ls"]
    ls --> corrected["J = Ls + ΔJ"]
    head --> corrected
    corrected --> trajectory["訓練 · 預測下一幀角點並計算 loss"]
    corrected --> servo["PINN-IBVS · 阻尼最小平方"]
    ls --> analytic["IBVS · 阻尼最小平方"]
```

對於 $N$ 個角點，修正矩陣 $\Delta J_\theta(t)$ 的形狀為 $2N\times 6$。tanh 將平移欄位修正限制在各角點的 $\pm 0.25/Z_0$，角速度欄位限制在 $\pm 0.25$。矩陣輸出初始為零，兩個模型均從解析 IBVS 開始。相機速度 $v_c$ 在網路外與 $J$ 相乘，因此 $\hat s(0)=s_0$，且靜止相機的預測角點維持在 $s_0$。[硬式初始條件](https://arxiv.org/abs/physics/9705023)

$$
J(t)=L_s(s_0,Z_0)+\Delta J_\theta(t),\qquad \hat s(t)=s_0+tJ(t)v_c
$$

以 $F=\mathrm{diag}(f_x,f_y)$ 將各角點的歸一化誤差換算成去畸變像素。下式的平均涵蓋所有樣本與對應角點。$H_2$ 是閾值為 2 px 的 Huber loss，逐座標求和並乘以 2，使小誤差時等於像素平方和。

$$
\mathcal L_{total}=\lambda_d\mathcal L_{data}+\lambda_p\mathcal L_{physics}+\lambda_i\mathcal L_{initial}+\lambda_J\mathcal L_J
$$

$$
\mathcal L_{data}=2\,\mathrm{mean}_{i,k}\sum_{a\in\{x,y\}} H_2\!\left([F(\hat s_{i,k}(\Delta t_i)-s_{i,k}^{GT})]_a\right)
$$

$$
\mathcal L_{physics}=\mathrm{mean}_{i,k,t_f}\left\lVert F\Delta t_i\left[\partial_t\hat s_{i,k}(t_f)-L_s(\hat s_{i,k}(t_f), Z_{i,k}(t_f))v_{c,i}\right]\right\rVert_2^2
$$

$$
\mathcal L_{initial}=\mathrm{mean}_{i,k}\lVert F(\hat s_{i,k}(0)-s_{0,i,k})\rVert_2^2=0
$$

訓練每段區間分兩半，各抽一個 $t_f$，驗證取各半區間的中點。程式用自動微分取得 $\partial_t\hat s$，並插值每個角點的深度。乘上影格間隔 $\Delta t_i$ 讓物理殘差也以像素位移計量。$\mathcal L_J$ 以 0.1 秒及每軸參考速度換算 $\Delta J$ 為像素位移，取平方後對樣本、角點及六軸平均。參考速度為平移 0.02 m/s、旋轉 0.20 rad/s。Jacobian 正則項使資料較少的運動方向維持在解析模型附近。[點特徵的解析影像 Jacobian](https://web.mit.edu/amcp/OldFiles/drg/Chaumette_Part_I.pdf)

預設權重為 `--weights 1 0.1 1 --jacobian-weight 0.05`。`INITIAL` 權重保留在命令及 log，初始條件由模型直接滿足。指定 `--validation` 時，checkpoint 選取驗證集 `rmse_px` 最低的 epoch。訓練日誌的 RMSE 是角點預測誤差，真機試驗表的 RMSE 是角點對目標的誤差。

部署時在控制週期 $h$ 直接使用 $J(h)$。IBVS 使用解析 $L_s$。兩者都由阻尼最小平方將角點誤差轉為相機 twist，再透過手眼外參和 OpenArm Jacobian 控制 follower。既有 v1 checkpoint 仍可載入並使用原本的中央差分。

## 真機 XYZ IBVS

```bash
exp_dir=openarm_src/apriltag_ibvs/runs/tag0
python -m openarm_src.apriltag_ibvs run \
  --xyz-only --handeye openarm_src/grasp/teach_right.json \
  --side right --serial 353322271542 \
  --rows 1 --cols 1 --ids 0 --tag-size-mm 30 --gap-mm 0 \
  --start "$exp_dir/start_a.json" --output "$exp_dir/trials_calibrated_xyz"
```

按 **R** 可回到儲存的起點。按 **Space** 後，程式在穩定的影格鎖定實測手腕姿態，再依影像誤差修正 XYZ。預設逾時為 60 秒。

預設在新命令與回授相差超過 0.9° 時先保持上一筆命令。使用 `--no-joint-lag-wait` 時，程式將新命令限制在 **0.9°** 的追蹤範圍，為 **1°** 停止門檻預留 0.1°。某軸的回授落後又超過 0.9° 時，程式先把該軸目標往量測角度縮回，並用其餘軸重算 TCP 修正。沒有餘量可完成原步進時，也會固定滿額關節並重算。重算與縮回仍適用每步角度、姿態和工作範圍檢查。2 秒仍無可送出的增量時，結果為 `tracking_stalled`。實測偏差超過 1° 會以 `tracking_error` 中止，`summary.json` 的 `tracking_failure` 會記錄觸發時的關節、命令角和回授角。XYZ 試驗會按 J6、J7 的角度誤差微調重力補償力矩，各軸微調量以 ±0.4 N·m 為限。

XYZ 模式的收斂判準為 X/Y 各 ≤ 1 mm、Z 差 ≤ 2 mm，且連續五個有效影格穩定達標。角點 RMSE 以維持起始角度的 12 cm 目標計算。若固定手腕角度時，12 cm 目標會使相機距離標籤平面不足 55 mm，GUI 顯示 `goal_plane_limit`，此時先示教一個相機更正對標籤的起點。

## 載入 PINN checkpoint

加上 `--calibrated --xyz-only` 可在同一個 XYZ 目標下切換 IBVS、MLP 和 PINNsFormer。程式使用手眼外參把相機平移命令轉成 TCP 平移，並保持實測手腕姿態。對照試驗中，三種方法只用各自影像 Jacobian 的平移欄位，收斂判準沿用 XYZ 模式。

校正 XYZ 模式的相機平移速度上限預設為 **10 mm/s**。加上 `--no-xyz-speed-limit` 會讓三種方法都直接使用阻尼最小平方法求出的相機平移速度。關節速度倍率 **0.2**、追蹤與工作範圍檢查繼續生效。停用時 `summary.json` 會記錄 `xyz_max_speed_m_s: null`，報表據此辨識不同控制設定。

Tag 0 的新版權重路徑為 `runs/tag0/tcp_xyz/jacobian_residual/{mlp,pinnsformer}.pt`。在以下命令中把 `--checkpoint` 改成對應的權重路徑即可載入。

```bash
ibvs run --calibrated --xyz-only "${rig[@]}" --start "$exp_dir/start_a.json" \
  --checkpoint "$exp_dir/mlp.pt" --checkpoint "$exp_dir/pinnsformer.pt" \
  --output "$exp_dir/trials_pinn_xyz"
ibvs report "$exp_dir/trials_pinn_xyz" --csv "$exp_dir/comparison_pinn_xyz.csv"
```

預設使用六軸控制，既有指令可保留 `--calibrated`。當下一步的關節目標接近 **0.9°** 的追蹤裕度時，程式會縮小修正，或固定已用盡裕度的關節並重新解逆運動學。暫時沒有可送出的增量時會等待回授，連續 **2 秒**仍無法前進時記為 `tracking_stalled`。

`run` 連接 follower 和 D405，保持七軸姿勢並將夾爪平滑張開至 **−55°**。回位和三種控制器都使用同一個開口，報表會記錄夾爪目標角度。從下拉選單選 `ibvs`、`mlp` 或 `pinnsformer`，按 **Space** 即從目前姿勢開始計時。若張爪還在進行，按 Space 後會在張爪完成時自動開始計時。第一個可用的 AprilTag 影格到達前，follower 保持當下姿勢。若在試驗的逾時時間內一直沒有取得角點，結果標為 `timeout_waiting_for_tag`。

要重複比較同一起點，可在確認路徑淨空後按 **R** 或點 **Return to start**，follower 會以平滑關節軌跡移到 `start_a.json` 保存的七軸角度，夾爪維持張開。按 **Esc** 可以中止張爪、回位或試驗並保持當下姿勢。起跑時的關節差與第一個角點影格的像素差會寫入結果。報表使用關節差 ≤ 1°、影像差 ≤ 5 px 的試驗計算同起點平均，其餘試驗仍有各自的收斂結果。也可先省略 `--checkpoint` 測 IBVS。

| 指標 | 記錄方式 |
|---|---|
| 收斂時間 | 從接受 Space 到確認第 5 個連續達標影格的秒數，包含等待第一個可用影格的時間 |
| 收斂步數 | 實際送出的伺服關節增量數。起點檢查、leader 動作和保持姿勢的命令另計 |
| 誤差 px | 所選伺服標籤的對應角點，在去畸變像素座標中的二維歐氏 RMSE |
| 六軸誤差 | 毫米的 X/Y/Z 與度數的 roll/pitch/yaw，另列板中心 Z 距離 |

六軸模式以同一倍率限制相機的平移和旋轉速度，保留解出的運動方向。真機伺服預設將七軸增量乘以 **0.2**。可用 `--servo-speed-scale 0.3` 調整這個倍率，試驗紀錄的 `speed_scale` 會保存實際設定。程式等比例限制每拍最大的單關節目標修正為 **0.05°**。在 `run` 加上 `--no-joint-step-limit` 可略過這個 **0.05°** 上限。關節限位和追蹤檢查繼續生效。試驗紀錄的 `step_deg` 在關閉時會記為 `null`。

`run` 使用指定的 URDF 計算 follower 的重力前饋力矩，套用專案既有的各關節力矩上限，並在 30 Hz 控制迴圈更新。等待影像與短暫漏偵期間會持續送出最後的目標角度和當前姿勢的重力補償。自動試驗中若任一手臂關節的命令與回授偏差超過 **1°**，程式會以 `tracking_error` 結束試驗，並送出保持命令。報表會記錄最大實測關節追蹤差 `max_joint_tracking_error_deg`。第一次在真機上確認重力補償時，選有支撐且遠離桌面的姿勢。

達標條件為角點 RMSE ≤ 2 px、X/Y 各 ≤ 1 mm、Z 差 ≤ 2 mm、roll/pitch/yaw 各 ≤ 2°，並連續五個有效影格達標且姿勢穩定。若短暫遺失伺服標籤後在 1 秒內連續取得同一組伺服標籤的三個有效影格，便繼續伺服。等待期間照常計時，逾時會以 `lost_target` 結束。影格過舊、工作範圍中止或手動停止時會留下各自的狀態。各次試驗寫入 `trace.csv` 和 `summary.json`，後者含恢復追蹤的次數。未收斂時收斂欄位留空，`final_px` 為最後有效影格的誤差。報表記錄目標距離，並依起點及共用控制設定彙整成功率，以及成功試驗的平均時間、步數和最終像素誤差。

使用 `run --calibrated --pixel-convergence` 時，以連續五個有效影格的角點 RMSE **嚴格小於 2 px** 判定收斂。影格間隔大於 150 ms 或角點誤差回到 2 px 時重新計數。此選項只更改六軸試驗的停止判準，試驗摘要仍會紀錄停止時的 XYZ 和 RPY 誤差。
