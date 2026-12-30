# ACT + IBVS 瓶子夾取（`ibvs_assist`）

[212727 執行紀錄與 Stable13 PINN 離線比較](REVIEW_212727.md)

## rollout.sh 預設控制

從專案根目錄啟動，可在模式名稱後加上原有的 rollout 選項。

```bash
bash openarm_src/grasp/rollout.sh       # PINN（預設）
bash openarm_src/grasp/rollout.sh pinn  # 指定 PINN
bash openarm_src/grasp/rollout.sh ibvs  # 指定 IBVS，停用 PINN 修正
```

預設使用 `--strategy.arms=left,right --strategy.auto_dual_arm=true`。起步時兩臂及夾爪保持原姿態。抓取前，EGO 最近七個不同偵測畫面中有五個確認相同分布，就依畫面中線選臂：瓶子只在左半邊時啟用左手，只在右半邊時啟用右手，兩側都有瓶子時啟用雙手。已選定一手後，須同時確認兩側有瓶才會加開另一手。參與的手臂都放妥後才自動歸位。可用 `--strategy.lock_left=true` 全程固定左臂。啟動定位與結束歸位仍會移動兩臂。右手腕使用 Stable13 PINN 124 主動修正對準，保留原 TCP 收尾。啟動時檢查日誌的 `[PINN]` 和 `mode=active`，實際介入時 CSV 的 `pinn_mode` 為 `active`。設 `PINN_SEED=0` 可停用，設 `PINN_SHADOW=true` 則只計算修正，機器人仍執行原控制。

腳本啟用 `--strategy.contact_grip=true`，固定夾爪角度倍率為 1。合爪速度 12°/s，角度命令最多超前回授 3°。測得扭矩絕對值 ≥0.5 Nm 且命令超前 ≥0.5° 時停止加壓，連續四筆角度全距 ≤0.15°、扭矩全距 ≤中位數 15% 才鎖定接觸扭矩。未接觸而合至 −8° 時不再閉合，也不抬升。

首次接觸值記為 `grip_contact_nm`。右爪逐步加壓到 1.5 Nm，連續 1 秒落在 1.5～1.875 Nm 才抬升。搬運、放下仍以 1.5 Nm 為目標，超過 1.875 Nm（+25%）時退讓並暫停。加壓時以即時編碼器位置限制扭矩命令，瓶身最多可比初接觸時壓縮 5°，行程用完仍未達標會顯示 `GRIP TRAVEL`。加壓時爪口比初接觸張開超過 2° 視為滑脫。抬升後扭矩低於 1.35 Nm 時暫停手臂運動（GRIP RECOVER），仍有可靠接觸時依開度與扭矩差補償，通常每秒最多 6°，每次最多 0.3°。若相鄰有效回授同時出現閉合及扭矩降低，且閉合超過 0.35° 或扭矩下降至少 0.05 Nm 至低於 1.4 Nm，允許追隨該次開度變化，最多 15°/s、每次 0.5°，仍受扭矩與行程限制。持物扭矩高於 1.55 Nm 時逐步退讓。以扭矩達標時的開度為基準，偏差超過 2°、扭矩低於 0.75 Nm 或缺少回授時暫停。檢查 `grip_ref_nm`、`grip_limit_nm`、`grip_nm`。這是位置控制的回授限制，不能保證瞬時峰值或持物穩定性。歸位時兩段插值均套用行程限位，若仍夾持且未偵測滑脫，額外限制至最後夾持命令。歸位期間不執行扭矩閉迴路。

## 單次固定行程放置

從專案根目錄執行 `bash openarm_src/grasp/place.sh --check` 可離線檢查環境、模型檔和一組範例姿態。這項檢查無法確認實際抓取姿態的可達性或桌面是否淨空。

實機使用 `bash openarm_src/grasp/place.sh`，從空爪啟動，依照前景終端的提示確認歸位及開始抓取。請先確認落點、淨空整段路徑並保持急停可用。右臂抬升完成後，以實測 TCP 為起點，沿基座 +Y（EGO 畫面向左）移動 220 mm，再沿 −Z 下降 35 mm。此模式不追蹤托盤 +1，到達下降終點即會鬆爪，即使沒有量到接觸。若先量到持續停滯、命令超前及負載下降，可提前鬆爪。CSV 的 release_trigger 分別記為 encoder_35mm 或 motor_contact。實測張開完成後結束並走原本的歸位流程。

兩段路徑在抬升後一起預算。若顯示 IK at N mm，N 是規劃路徑上的累積距離，手臂尚未開始這段搬運。若終端顯示 Stopped，使用原終端的 `jobs -l` 確認工作編號，勿同時啟動第二份。確認恢復動作安全後，以 `fg %1` 將編號 1 的工作帶回前景。背景工作無法讀取互動式提示。

## 放置到托盤

`rollout.sh` 啟用 `--strategy.tray_place=true`。ACT 只控制手臂關節，啟動腳本預設以 `--strategy.preopen=true` 在接近時將起始開度 ≥ −8° 的空爪以 60°/s 張開至 −55°。啟動前請確認雙手空爪，開度無法判斷是否夾著薄物。其他初始開度保持原值。瓶身在影像上緣被裁切且追蹤點距頂端不足影像高度的 1/15 時，暫不計入接手所需的三幀。夾取後由 IBVS 持續控制夾持，ACT 的夾爪輸出在送出前會被移除。停用托盤放置時也不採用 ACT 的鬆爪命令。

若自行停用接觸控制，舊模式每手以抬升末段最近 7 筆夾爪馬達扭矩絕對值及角度的中位數為參考，少於 3 筆則沿用閉爪命令。馬達扭矩是夾持力的間接指標。搬運至放置接觸確認前，若連續 3 筆扭矩超過參考值 95%，每秒最多微調 2°、總計最多 2° 以降低過大的扭矩。扭矩低於 90%、回授無效或夾爪比抬升末段多張開 1° 以上時恢復原閉爪命令，不提高增益或突破關節上限。托盤模式下有夾持參考時，若扭矩低於參考值的 50% 則暫停並清空接觸判斷。比抬升時多張開超過 8° 時顯示 `GRIP SLIP`，暫停搬運和放置，開度恢復後重新檢查。放置 CSV 記錄 `grip_nm`、`grip_ref_nm`、`grip_trim_deg`、`grip_sent_deg` 及夾爪馬達溫度。

1. **背景鎖定托盤**。搜尋期間允許 ACT 保持抬升高度與夾持，執行水平搬運。此時以取物平面檢查高度，尚無盤面淨空量測。使用正前方固定的 ego RGB-D 相機，對棕色矩形托盤連續取得五次穩定的盤面平面與角點，估計周圍桌面和盤面的高度差。抓取前由 EGO 偵測直立瓶子，在最近 7 張不同影格中至少 5 張瓶數相同且大於零才鎖定。只計入分數至少 0.35、高度至少 40 像素的瓶子。1 瓶放盤心，2 瓶分放寬度 25% 和 75%，更多瓶按約 70 mm 最小格寬排列，必要時分排。影片以編號十字標出各格中心，放置 CSV 記錄 bottle_count 與 slot_pixels。未確認瓶數時顯示 EGO COUNT，格距或邊緣餘量不足時顯示 TRAY CAPACITY。單次 rollout 每臂執行一次抓放，預設僅右臂啟用，多瓶時右手使用首排右側位置。
2. **ACT → PLACE XY**。抬起後由 ACT 水平搬運，保留抬升高度和姿態，限速 50 mm/s。右手在 ACT 搬運及水平對準時只追蹤 EGO 畫面中右爪最左側的銀色折角，保留抓取前的 EGO 瓶數統計與腕部抓取。以 ego_tip_templates.npz 內四個來自 015549 的邊緣樣板比對，檢查尖端深度及高度，排除托盤背景。CSV 記錄 tip_u、tip_v、tip_score、tip_margin。Stable13 接收尖端原始深度 tip_raw_mm（轉為公尺），以網路輸出算出修正深度 tip_corrected_mm。深度大於 420 mm、修正超過 8 mm 或未啟用模型時沿用原值。
   有獨立標定時，用五筆穩定的尖端與編碼器觀測估算尖端到夾持中心的剛性偏移（tip_source=registered）。標定未完成時，使用 014947、015549 影像估算的名義偏移（tip_source=estimated），假設原相機、右爪和抓取姿態，63 mm 夾持寬度及距取物面 120 mm 參考平面下 XY 約為 +58、−60 mm。此估計未經實機量測，請先核對實際落點。演算法依抓取半徑及手腕轉動換算偏移，記錄 tip_dx_mm、tip_dy_mm。尖端和編碼器定位差距超過 15 mm 不累計交接，偏差補償使用半秒內最多九筆中的五筆穩定量測。左手保留原瓶身與白蓋定位。
   單瓶時，視覺與補償後 TCP 估計的瓶心都進入托盤邊緣內至少 4 mm 即可提早接手水平對準 +1。仍保留完整瓶底投影落在盤內的接手條件。兩種路徑都要三張有效影格、淨空至少 35 mm、傾角不超過 5°。對準速度上限 25 mm/s。只有完整瓶底投影在盤內且離邊緣至少 4 mm，水平融合誤差連續達標才垂直下降。單瓶以 +1 為圓心，半徑 50 mm（含邊界），需連續三張有效影格。多瓶各放置點半徑為 8 mm，需連續五張有效影格。主動 PINN 啟用且深度在適用範圍內時，以 Stable13 補償深度，否則沿用 RGB-D 幾何。
   單瓶交接後固定補償過的 +1 世界 XY 座標。以編碼器和抓取偏移估算夾持中心，尖端暫時不可見時仍可水平對準。僅編碼器到位時顯示 VERIFY SLOT，等待新的夾指觀測後才累計下降幀數。CSV 的 slot_world_x_mm、slot_world_y_mm 記錄固定座標，右手 xy_source 顯示 locked_tcp 或 tip+tcp。EGO 影片的黃色控制標示統一為 PINN，詳細階段保留在日誌。
   托盤鎖定後使用 7 × 5 格點檢查原盤面，至少 5 點分布於兩行兩列以上，顏色及深度相符即可沿用原座標。命中至少 20 點標記為 visible，5 至 19 點且分布合格標記為 partial。前景大幅遮擋時，搬運和水平對準最多沿用最近 250 ms 的盤面確認。開始接手和下降都需要當前盤面證據。CSV 記錄 tray_visibility、tray_hits_grid、ego_masks、mask_age_ms、body_method、near_slot_one、footprint_inside、slot_distance_mm 和 aligned_samples。
   搬運與對準期間，淨空不足 35 mm 時暫停水平移動。托盤可見且姿態在可恢復範圍（傾角 ≤15°、跟隨誤差 ≤5°）時，先沿世界 +Z 以最多 10 mm/s 抬至淨空至少 37 mm，再主動調平至 5° 內。可從 pose_recovery 欄位檢查 raise 和 level。交接沿用實際送出的馬達命令，以負載下的實測姿態決定調平方向。跟隨誤差超過 5° 時只緩退超標軸。水平搬運時如 J7 會超過 5° 跟隨誤差且繼續增加，維持 J7 目標並用其餘六軸重新求解，檢查預測位移方向、高度及傾角。CSV 顯示 j7_redistributed、six_axis_xy_mm、six_axis_dz_mm。主動調平時若 J7 預計跟隨誤差超出 4.5° 且繼續增加，改由其餘關節調平，並檢查預測傾角是否下降。垂直下降時如 J7 預計超過 5°，等比例縮小七軸步幅。可從 j7_obs_deg、j7_sent_deg、j7_limited、predicted_tilt_deg 和 grip_step_deg 檢查控制結果。
   搜尋期間 `ibvs.log` 每秒顯示 `[EGO]` 定位狀態與穩定幀數。放置 CSV 記錄 `tray_status`、`tray_hits`、`ego_error`。常見原因包括影格過期（stale_rgbd）、找不到四角（no_corners）、深度不足（depth_coverage）、盤面支持點不足（plane_inliers）、桌面高度不穩（table_spread）及放置點漂移（unstable）。

   淨空恢復開始時，以當前七軸回授重新估計一次負載偏差，保留上一拍馬達命令。額外命令高度最多超前實測 5 mm。若手臂沒有跟上，顯示 CLEARANCE LEAD。CSV 的 measured_z_mm 是實測高度，motor_target_z_mm 是上一拍馬達目標換算高度，command_z_mm 扣除負載偏差，z_lead_mm 是命令超前量。raise_requested_mm、raise_mm、next_z_mm、raise_progress_mm 分別記錄請求補償、限速後命令增量、下一拍預計高度、實測累計抬升。

   夾取後以鎖定行程時的瓶心與抬升前實測 TCP 計算夾爪局部偏移（限 10 mm 內），搬運時以實測姿態換算世界瓶心。取物前以 EGO 及腕部 RGB-D 觀測同一個固定棕色長方形托盤，從腕部手眼外參、七軸正運動學與盤面估算 EGO 到機械臂基座的剛體轉換。以托盤長邊接近基座 Y 軸的安裝方向消除 180° 歧義。連續 5 筆托盤角點相對中位數的最大偏差不超過 8 mm 才鎖定，輸出 `right_ego_to_world.json` 或 `left_ego_to_world.json`。每次重估，不沿用舊檔。偏差反映重複性，絕對精度仍受腕部手眼標定、深度及相機同步影響。取物時即在 ibvs.log 記錄等待托盤、影格過期、輪廓裁切、深度點不足、盤面傾斜、尺寸或方向不符與五幀不穩定等原因。不同狀態首次立即記錄，同一狀態每秒最多一次。若未完成，保留三幀視覺配對估計。左手使用瓶身辨識時，獨立標定成功時 CSV 記錄 world_source=tray_calibration、body_local_points，僅使用預測瓶身附近的當前藍色深度點。圓弧擬合失敗時先以看得夠完整的標籤寬度與瓶身半徑估算瓶心（label_width），取得世界參考後可用局部標籤深度驗證 TCP 預測（tcp_label）。缺少當前視覺證據、定位互相矛盾或瓶身超出托盤時不得開始下降。

3. **PINN / LOWER**。保持托盤可見，以編碼器監測水平漂移，不需看見瓶身。J7 跟隨誤差（目前或預測下一步）達 4.8° 時固定 J7 命令，由其餘六軸求解垂直步幅。右臂 J2 的下一步馬達命令若低於 −8°，或左臂高於其鏡像上限 +8°，固定目前合法的 J2 命令並重算下降；J7 同時受限時改由其餘五軸求解。CSV 以 lower_locked_axes 與 lower_step_z_mm 記錄固定軸和預估垂直步幅。六軸下降的 TCP 預測傾角上限為 10°（含），每筆候選步幅寫入 CSV 的 predicted_tilt_deg，終端狀態與 ibvs.log 同時顯示。放置下降與接觸後鬆爪容許 J7 回授到 5.1°，其餘六軸各為 5°。固定水平位置沿世界 −Z 下降，速度 15 mm/s，距盤面 25 mm 內降至 8 mm/s。讀取最新七軸位置、扭矩及夾爪位置，扣除 URDF 重力後由雅可比估計垂直負載。對準托盤後，在本段連續回授中，編碼器確認淨下降超過 2 mm 後鎖存 descent_confirmed。最近 120 ms 高度全距須不超過 0.2 mm；停穩與卸載須連續達標，累計時間記為 support_stable_ms。馬達卸載至少 0.8 N 且命令超前實測至少 1 mm，或卸載至少 1.5 N 且超前至少 0.65 mm，開始計時後，命令超前仍達 1 mm 時容許卸載回落至 0.77 N；低於此值或失去停穩等條件就重新計時。連續符合接觸條件至少 150 ms 才鬆爪。支撐高度由當次回授決定。右臂下降時實測 TCP 傾角容許到 10°（含）。即使 LOWER 已超過 20 秒，只要新回授符合下降條件即可繼續。確認接觸並驗證張開後，右爪保持張開回到 home_pose。右臂七軸回授距起始姿態各在 5° 內才逐步合爪，開度距閉合目標 2° 內記錄完成，接著執行下垂停機。
4. **PINN / RELEASE → PLACED**。維持位置，夾爪以 40°/s 張開至 −60°，實測張開超過 53° 後保持。放置紀錄存於 `left_place_trace.csv`、`right_place_trace.csv`，包含七軸扭矩、估計負載、位置誤差、接觸旗標和暫停原因。

適用於本次影片的藍色瓶、棕色空托盤與固定正向安裝的 ego 相機。假設影像右方對應基座 −Y、前方對應 +X、瓶子直立且取物和托盤位於同一張桌面。固定好托盤，確認畫面上的 L/R 標記正確。遮擋、反光、瓶子滑動、接觸其他物體或負載模型偏差均可能影響判斷。接觸是馬達回授推估，未經實機校準。執行到期或中止仍依原流程歸位及斷力矩，未確認放妥時須注意物品可能掉落。

## 免示教 XYZ 夾取（預設）

從 repo 根目錄執行下方的 [YOLOE-26-seg rollout](#yoloe-26-seg-rollout)。ACT 負責接近與決定手腕姿態，腕部 IBVS 接手調平、XYZ 微調、前進與閉爪。ACT 搬運後由第三視角 IBVS 放置。

1. 腕部 D405 以同一影格的彩色影像和對齊深度進行偵測。SAM 3.1 和 YOLOE 使用瓶身遮罩質心及其附近的有效遮罩深度中位數。OWLv2 使用框中心。左右邊被裁切時略過該次三維量測。左腕已接手且瓶身貼左邊時，若可見輪廓與原鎖定點的投影相符，`EDGE RECENTER` 會轉動視線將輪廓移回中央。恢復期間對準計數為零，重新取得完整左右邊及有效深度後才累計。每張進入視覺候選篩選的影格在 `ibvs.log` 記錄逐框結果，伺服期間也寫入 CSV 的 `candidate_decisions`。
2. 將質心反投影到相機座標，再用手眼外參轉到夾爪座標。假設瓶子直立、瓶身近似圓柱，用框寬、深度與焦距估算半徑，沿水平視線從近側表面推估瓶軸。瓶身上下完整時，用最近五筆有效量測的中位數估計世界座標下的抓取高度。上下被裁切時沿用最近可信的高度，尚無三筆完整量測時才維持接手高度。
3. `pregrasp_m` 預設為 10 cm，只用於判定何時由 ACT 交給 IBVS。接手後，`servo` 每取得一張新且有效的 RGB-D 影像，就由目前瓶心相對夾爪中心的三維誤差，同時計算調腕、下降、左右對準和前進的關節命令。最後的直線行程由每次接近的量測決定。
4. 兩軸偏離水平皆小於 1°、夾爪張開且預測終點光心到瓶面水平距離大於 43 mm 時，才允許往前。側向及高度誤差越大，前進越慢，超出容許範圍則只修正偏差。容許範圍依瓶心剩餘距離連續縮小，四法融合從最多 6 mm 收緊至 2 mm，原控制從最多 9 mm 收緊至 3 mm。
5. TCP 實測到位且三維誤差在控制容差內（TCP PLAY 左右臂閉爪皆為 ≤ 3 mm）時，同幀核對姿態、夾指開度、相機間距與關節跟隨誤差。通過後下一控制週期開始閉爪。接觸確認且回授合格維持 1 秒後，保持閉爪沿世界 +Z 抬升 5 cm，命令走完後實測 45～55 mm（±10%，含邊界）即可交回 ACT。超過 55 mm 暫停交接。若抬升時實測夾爪相對起始值張開超過 8°，暫停抬升與交接。腕部影片不顯示左上角固定狀態文字，等待原因保留於紀錄。

有效追蹤期間，IBVS 不設調平、接近或閉爪前等待的時間上限。整次執行仍受 `rollout.sh` 的 `--duration` 控制，預設 90 秒。超過執行時間不會強制夾取。

預設以估計瓶寬加 6 mm 計算夾指張開命令，沿用每 mm 0.85° 的換算與 −55° 的張開上限。實測開度比命令少超過 3° 時禁止前進，閉爪前再確認一次。這是開度估算，實際指間距取決於夾爪校正。腕部影片的 `Axial` 表示沿接近方向離瓶心的估計剩餘距離，`D405` 是光心到瓶面的水平距離。

### 在 70 mm 外對準，再用 TCP 行程前進

`rollout.sh` 預設兩臂啟用 `--strategy.tcp_finish=true` 和 `--strategy.tcp_precompute=true`。設定 `--strategy.tcp_finish=false` 可切回全程視覺伺服。70 mm 是本專案設定的對準下限。光軸深度 `z` 與相機到瓶面的水平間距不同，兩者都必須大於 70 mm 才能對準或鎖定。

- **調平**。TCP 模式進入調平後，連續三張有效影格的實測仰角和夾爪水平誤差都小於 1° 即完成。命令姿態的仰角 `nominal_pitch_deg` 僅供診斷。`level_streak` 記錄調平中的連續合格幀數，完成或超差時歸零。全程視覺伺服模式保留 80 mm 轉腕限制與補償微調。
- **ALIGN**。兩者較小值到達 77 mm 時暫停前進，留出 7 mm 餘量。繼續修正側向、高度和姿態。連續三張新影格要同時符合兩軸誤差小於 1°、夾指張開、側向與高度合成誤差在對準容差內（主動 PINN ≤ 2.5 mm）、瓶心穩定、未拒絕深度及未觸發包覆不足。若在鎖定前已到 70 mm 以內，暫停並等候有效量測。
- **鎖定行程**。以連續三幀即時瓶心確認穩定度（CSV 的 `align_streak`），第三幀通過即鎖定行程，取三幀瓶心的逐軸中位數。減去當前實測 TCP 位置，再投影至調平後的水平接近軸。這就是需要補償的前進距離。正對瓶子時可近似為「水平間距 ＋ 瓶半徑 − 相機在 TCP 後方的水平偏移」。例如 76 + 30 − 80 = 26 mm。只有正值且不超過 40 mm、預測終點間距大於 43 mm 才採用。
- **TCP PLAY**。鎖定時一次算完整段關節軌跡，平滑起步與停止，預設最高速度 20 mm/s。例如行程為 26.54 mm，速度倍率為 1 且未受到關節速度限制時，約需 1.99 秒。控制週期只依時間插值送出已規劃的命令，無需每幀偵測瓶子、調平、回線或重新求逆運動學。此模式假設瓶子靜止，不會跟隨移動的瓶子。
- **監視與到位**。D405 原始深度獨立於 YOLO 偵測，只供障礙物檢查。遇到近距離障礙、深度影格過期或關節落後時暫停計時，不跳過軌跡。保留編碼器、相機淨空與行程保護。畫面顯示實測行程，CSV 的 `tcp_duration_s` 與 `tcp_elapsed_s` 為規劃時間及播放進度。最後一筆送出後確認實測位置、兩軸角度、開度及關節跟隨誤差，再合爪、抬升並交回 ACT。
- **TCP TRIM**。兩臂各自在播放完成後用同一次新鮮 CAN 回授的七軸角度與扭矩判斷。三維誤差大於 3 mm、不超過 4.5 mm，且側向與高度合成誤差小於 2.5 mm 時，等待 0.3 秒，以最近五筆扣除重力的關節扭矩中位數作為基準。以雅可比投影估計前進軸的負載變化，並同步監看單軸扭矩變化。這是相對變化估計，無法量測初始接觸力。
  - 沿原軸最多 2 mm/s、累計 2 mm，命令最多超前實測 0.5 mm。連續三筆確認淨前進至少 0.10 mm、軸向負載變化小於 1 N 且各關節扭矩變化小於 0.25 Nm，才允許累計 2.5 mm、超前 0.85 mm。總行程仍不超過 40 mm。負載變化達 2 N 或單軸變化達 0.5 Nm 時停止增加補償，CAN 回授失效也不合爪。保留姿態、開度、障礙物、預測淨空與關節限位檢查。
  - CSV 的 `tcp_error_mm`、`tcp_extra_mm`、`trim_progress_mm`、`trim_lead_mm`、`trim_load_delta_n`、`trim_peak_delta_nm`、`trim_status` 分別記錄三維誤差、累計命令、編碼器進度、補償前的命令超前量、軸向負載變化、最大單軸扭矩變化與補償狀態。
- **TCP 播放後閉爪**。TCP PLAY 的 3 mm 門檻包含前後與側向、高度的合成誤差，鎖定前主動 PINN 對準使用 2.5 mm，仰角和夾指水平誤差均須小於 1°。在各臂播放完畢後，J1 跟隨誤差允許到 ±2.5°、J6 到 ±2°（含邊界）。開度和位置合格時，J1 與 J6 可同時超過 1°。其餘五軸仍須在 1° 內。J1 和 J6 都必須連續三次控制回授合格，且各軸三筆帶符號誤差的最大值與最小值之差不超過 0.1°。合爪確認時，終端與 ibvs.log 顯示七軸跟隨誤差，CSV 記錄 `joint1_lag_deg` 至 `joint7_lag_deg`、偏差最大的關節與 J1、J6 穩定判定。
- **舊版回授模式**。若設 `--strategy.tcp_precompute=false`，鎖定後仍會逐幀確認 RGB 目標，調平並修正直線偏差，超過 6 mm 時顯示 `WAIT PATH`。
- **紀錄**。CSV 的 `align_only`、`tcp_lock`、`tcp_plan_mm`、`tcp_done_mm`、`remaining_mm` 和 `line_realign` 分別記錄停止前進對準、鎖定幀、計畫行程、實測進度、剩餘行程與直線偏移修正。`z` 是以公尺表示的相機原始光軸深度，鎖定後無需填入。
- **限制**。適用於靜止的瓶子。鎖定後沿接近軸移動的物體可能仍通過 RGB 方向檢查。名義手眼外參與實際兩指夾持中心的誤差也會影響行程。[離線測試](sim_results/tcp70.md)

### 右臂四法融合

`rollout.sh` 預設對左右臂啟用四法融合，可用 `--strategy.fusion_left=false` 或 `--strategy.fusion_right=false` 個別關閉。兩臂各自保存量測，末段 TCP 行程另行設定。

1. **穩定瓶寬**。調平後於瓶面水平距離大於 92 mm 時，保留最近 25 筆通過檢查的瓶心與半徑。進入近距離後，至少 12 筆瓶心與中位數相距小於 8 mm 且半徑偏差小於 2.5 mm 才固定參考。樣本不足時沿用即時量測，顯示 `collect`。
2. **世界座標瓶心**。將穩定瓶心投影到目前相機的水平視線，用於估計接近深度。由當前影像修正橫向位置。
3. **異常深度**。取最近七筆可信瓶面世界座標的中位數，扣除當前相機位置再投影。距離偏離預測超過 8 mm 時使用預測，不更新瓶面歷史及高度。將瓶面加固定半徑的估計與世界瓶心距離各取一半。TCP 模式若瓶面估計比接近前的世界座標參考遠超過 8 mm，融合間距上限取該參考值，避免滾動中位數跟著偏移。影片顯示 `WORLD LIMIT`，CSV 記錄 `world_gap_mm`、`range_limited` 與 `fused_gap_mm`。仍檢查原始深度障礙物，水平間距取原始與融合值較小者，預測終點維持大於 43 mm。
4. **雙指包覆**。在同幀彩圖高度 55–67% 區域，找從畫面兩側延伸進來的暗色指墊，和瓶身遮罩比較左右餘量。瓶身投影張角經水平面校正，接近前至少六筆穩定視覺樣本用來估計瓶半徑。若視覺距離和前三法相差不超過 8 mm，兩者各取一半。啟用 TCP 行程時，固定瓶寬後即用兩側餘量差輔助橫向對準，鎖定行程後只檢查包覆。任一側不足 2 px 時顯示 `PAD`，繼續修正側向和高度，暫停前進與閉爪。看不清指緣時退回前三法。未提供分割遮罩的偵測器無法提供雙指視覺量測。

### 紅色 TRACK

左右腕逐幀取當前追蹤瓶子的 YOLOE 遮罩重心，允許無遮罩的偵測器則取框中心。紅點與深度取樣共用這個像素位置，只有追蹤框和偵測影格編號相符時才顯示。上下裁切時不更新抓取高度。TCP PLAY 沿用已規劃行程。

### 黃色十字

左右腕的黃色十字使用同一組鏡像指墊輪廓，在各自的腕部影像中搜尋兩指內緣與高度，不沿用橘色指緣的固定掃描列。各自取前 7 個夾爪張開且可辨識兩指的相異影格，計算指緣中點的 x、y 中位數，固定到錄影結束。不依賴瓶身遮罩或控制階段。未滿 7 幀時使用已收集的中位數，尚無有效樣本時不畫。重複幀不計入，遮擋時沿用已有位置。每次 rollout 各臂獨立重算。橘色指緣和伺服控制仍使用當前量測。這個中點只提供畫面橫向參考，無法表示三維夾持深度。未從 URDF 指關節位置推定實際夾持中心。相機與夾爪的名義安裝值仍需實機標定。

CSV 的 `z`、`raw_gap_mm`、`raw_width_mm` 保留原始量測。`fused_gap_mm`、`bottle_width_mm` 為融合間距及控制使用的瓶寬。`fusion` 對應影片的 `collect`、`geometry`（幾何距離）或 `visual`（加入視覺距離）。`depth_rejected` 對應 `Z rejected`。`pad_left_px`、`pad_right_px`、`pad_row`、`margin_left_px`、`margin_right_px` 和 `pad_blocked` 記錄指緣、遮罩餘量和包覆判斷。負餘量表示影像重疊，無法證明實際接觸。

[離線驗證和限制](sim_results/001820.md#右臂控制器整合驗證)

### D405 接近限制

- D405 間距或近距離障礙物檢查觸發時，停止前進並取消尚未確認的合爪。TCP PLAY 保留最後送出的關節命令與負載補償。其他模式在接近時分別判斷 joint6 與 joint7。實測與未加補償的目標相差不超過 1° 的補償軸保留前一筆命令和補償。其餘關節停在實測位置。若關節落後過大，仍改用實測位置。警報解除後須有新影格並重新符合姿態、距離與到位條件。
- CSV 的 `range_keep_trim` 表示該次相機間距暫停是否保留腕部補償，`range_keep_j6` 和 `range_keep_j7` 分別記錄各軸。近距離障礙物觸發時，`near_pixels` 為低於門檻的有效深度像素數，`near_min_mm`、`near_u`、`near_v` 記錄最近像素的深度和影像座標。這些值無法單獨判定相機是否發生接觸。
- 預設以 40 mm 作為光心到瓶面的水平預留距離，另加 120 ms 速度餘量。這是模型估計，無法直接量出外殼、支架或線材的淨空。鎖定前若相機到瓶面不足 80 mm，停止大幅轉腕。joint7 的命令速度限制為每秒 12°。
- 視覺伺服期間，距瓶面不足 100 mm 且任一軸偏差超過 0.55° 時，降低前進速度。已開始接近或正在閉爪前確認且距瓶面不足 80 mm 時，任一軸誤差達 1° 就暫停前進及閉爪，影片顯示 `WAIT`。短暫偏差在有效新影格確認兩軸誤差均小於 1° 後即可恢復。相機間距、關節限位與追蹤保護仍生效。
- 僅舊版回授模式在 TCP 鎖定後，仰角或夾指水平偏差達 1° 時，控制器以關節回授和逆運動學繞 TCP 原地調平。畫面顯示 `LEVEL TCP`，CSV 記錄 `tcp_level=1`。每幀最多 0.05°，每秒最多 1.5°，兩軸都低於 0.95° 後繼續。單次修正量以起始合成偏差為上限，合成偏差超過 6°、偏離直線過大或預測淨空不足時暫停。
- TCP 鎖定後且估計間距不超過 70 mm 時，D405 前景檢查改用 5×5 視窗，任一視窗內至少 5 點低於門檻即暫停。CSV 的 `near_peak_5x5` 是最高局部點數，`near_scattered=1` 表示只有分散點。這項過濾可能漏掉稀疏障礙物，也可能保留成片雜訊。其他階段仍採全圖 5 點門檻。
- 四法融合臂在 TCP 鎖定前或未啟用 TCP 模式時，若水平間距為 60 mm 至未滿 80 mm、夾指水平誤差小於 1°，仰角持續在 −1.7° 至 −1° 達 0.3 秒，允許 joint7 小幅向上修正。調整時不前進、不合爪，每個有效新影格至多 0.05°，每次接手累計最多 0.8°，目標仰角約 −0.75°。這是姿態目標的改變，原有負載補償上限維持 ±2°。障礙物、失去追蹤、深度被拒絕或指緣餘量不足時不微調。影片顯示 `J7 +… deg`，CSV 的 `pitch_nudge_step_deg` 和 `pitch_nudge_deg` 分別記錄該幀及累計修正量。實測兩軸仍須小於 1° 才能恢復前進。超出修正範圍時仍可能等待。
- joint6 調整夾指閉合軸相對水平的誤差（影片的 `Jaw err`），joint7 依各臂 URDF 局部旋轉軸方向同步調整 TCP 接近軸的仰角（`Pitch`）。joint6 和 joint7 的命令速度分別限制在每秒 30° 和 12°。各關節接近目標命令後，若仍有小幅偏差，等待 0.3 秒才逐步補償，每秒最多 1.5°，各自限制在 ±2°。主動調平後需連續三筆有效量測兩軸都小於 1° 才可前進，近距離 `WAIT` 恢復不使用此計數。
- CSV 的 `height_goal_m` 記錄估計抓取高度，`leveling` 表示是否正在調平，`cross_mm` 是左右與高度合成誤差，`remaining_mm` 是到瓶心的前後剩餘距離，`forward_mm_s` 是限速前的前進速度需求。
- CSV 的 `joint6_obs_deg`、`joint6_goal_deg`、`joint6_trim_deg`、`joint6_cmd_deg` 分別記錄編碼器角度、運動學目標、補償量與送出限速保護前的關節命令。joint7 也記錄相同四個欄位。
- CSV 的 `wrist_wait` 表示等待腕部回穩，`reach_wait` 表示等待關節到位，`realign` 表示閉爪前退回伺服重新確認，`jaw_error_deg` 是夾指閉合軸相對水平的角度誤差。`grip_obs_deg`、`grip_cmd_deg` 和 `grip_ready` 分別記錄夾爪實測角度、命令角度和開度是否達標。
- 視覺伺服期間（不含 TCP PLAY），沒有新影格、目標失鎖、鎖定行程前深度無效或影格超過 120 ms 時，維持上一筆手臂及夾爪命令。若有偵測結果但未鎖定目標，CSV 會記錄 `track_wait=1`。等待沒有獨立時限，不會因失追自動抬升或交回 ACT。新影格通過原本的瓶子位置和深度檢查後恢復伺服，TCP 到位時使用當幀確認閉爪條件。
- IBVS 已移除永久鎖定的 `HOLD`。遇到相機間距不足、越過瓶心、瓶心偏離、腕部姿態異常、關節落後或命令超出軟限位時，該臂暫停更新動作，影片將角度及距離標為紅色，CSV 記錄 `motion_wait=1` 和 `reason`。程式會用新影格與關節回授重新檢查。條件恢復後可自動繼續，不需手動解除。暫停期間另一臂仍可能移動。
- 接近時，程式先檢查當前量測，再更新瓶子鎖定位置和寬度。若估計瓶心在水平面上一次跳動超過追蹤半徑的一半（預設 20 mm），先略過該幀。若下一筆回到原位置附近，或新位置在原追蹤範圍內且兩次估計相差不超過控制容差，才繼續核對其他條件。
- 在終端按一次 Ctrl+C 可要求結束 rollout。程式會執行既有的歸位及斷線流程，期間手臂仍可能移動。
- 腕部標註影片的 `Pitch` 是 TCP +Z 仰角，負值表示朝下。`D405` 是控制使用的瓶面水平距離。CSV 同步記錄 `pitch_deg`、`camera_range_mm`、預測終點距離 `end_gap_mm` 和停止原因。
- 這些檢查只涵蓋 IBVS 接手後的調平與接近，無法保障 ACT 動作、歸位路徑、視野外障礙物或深度盲區。真機使用前應確認安裝尺寸與手眼外參。

預設相機相對抓取中心的名義安裝值為 RPY `[-35, 0, 90]°`、平移 `[0.04, 0, -0.08] m`。可透過 `--strategy.handeye_left`、`--strategy.handeye_right` 分別指定 JSON，僅讀取 `r_tcp_cam`（3×3 旋轉矩陣）及 `cam_p_tcp`（三維平移，公尺）。平移以兩指抓取中心為原點，軸向與手腕 TCP 一致。安裝偏差會直接影響抓取位置。

## 檔案

| 檔案 | 內容 |
|---|---|
| `fusion.py` | 近距離瓶心估計、雙指視覺與深度異常處理 |
| `ibvs_assist.py` | lerobot-rollout 策略 `--strategy.type=ibvs_assist`；`rollout_home.py` 會自動註冊 |
| `servo.py` | 單臂狀態機：等待觸發 → IBVS 同步接近與對準 → 夾取 → 提起 → 交回 |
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

每支手臂最多夾取一次。TCP 閉爪保持並抬升完成後，ACT 會從當前姿態重新規劃搬運。夾爪開合由控制器獨立處理。

加 `--strategy.observe_only=true` 可先看是否達到接手條件，由 ACT 控制全程。

## 偵測器選項

預設以 [YOLOE-26-seg](https://docs.ultralytics.com/models/yoloe) 同批處理左右腕影像。兩臂使用 `bottle` 時共用一個模型。指定不同瓶種時，若另需通用的 `bottle` 查詢，才載入第二個模型。仍可指定 `--strategy.detector=sam3.1` 或 `--strategy.detector=owlv2`。

## 每次 rollout 的紀錄（`openarm_src/grasp/runs/<時間>/`）

| 檔案 | 內容 |
|---|---|
| `ibvs.log` | 接手前逐幀紀錄影格年齡（age）、框數、最高分數、未接手原因或連續符合次數。超過 300 ms 的影格不參與控制。 |
| `ego_raw.mp4` / `ego_yoloe_tracking.mp4` | 青色 ACT 包含水平搬運和固定左臂的顯示，黃色階段統一標 PINN 並保留階段名稱。標籤不代表每一幀都執行神經網路，實際補償見 CSV 的 pinn_mode 與 body_depth_mode。 |
| `wrist_left_raw.mp4` / `wrist_left_yoloe_tracking.mp4` | 左腕 raw 影片，以及含 YOLOE 遮罩／框、目標位置、紅色 TRACK 點與最近 30 筆有效影格的軌跡的影片。 |
| `wrist_right_raw.mp4` / `wrist_right_yoloe_tracking.mp4` | 右腕 raw 影片，以及含 YOLOE 遮罩／框、目標位置、紅色 TRACK 點與最近 30 筆有效影格的軌跡的影片。 |
| `<side>_idle.png` | 結束時仍在等待接手且收到偵測影像，儲存最高分的原始腕部畫面。若全程無框，保留第一張。 |
| `<side>_takeover.png` | 接手當下的腕部影像，標出鎖定的瓶子及追蹤點 |
| `<side>_done.png` | 結束當下的影像 |
| `<side>_trace.csv` | 接手期間每次偵測的框、分數、深度、誤差、TCP 高度；`locked` = 這幀有對上鎖定的瓶子，`lock_d_mm` = 最近的框離鎖定位置多遠，`lock_x/y/z` = 鎖定位置 |

影片在 rollout 控制迴圈中以非阻塞方式錄製，使用 ffmpeg 的 H.264 (`libx264`) MP4 編碼，取樣速率為 `--fps`；請先確認系統可執行 `ffmpeg`，且其 build 含 `libx264`。現有 PNG 階段快照與 CSV 紀錄仍會照常保存。若錄影佇列滿載，log 會列出略過的同步影格數。舊 run 若沒有逐幀相機影像，無法事後重建完整影片。

## 可調參數（`--strategy.<name>`）

| 參數 | 預設 | 說明 |
|---|---|---|
| `arms` | `left,right` | 哪些手臂可以接手 |
| `observe_only` | `false` | 只偵測、不接手 |
| `pregrasp_m` | 0.10 | IBVS 接手判斷用的參考距離（公尺） |
| `detector` | `yoloe` | 偵測器選項為 `owlv2`、`yoloe` 或 `sam3.1` |
| `yoloe_model` | `~/models/yoloe/yoloe-26s-seg.pt` | `detector=yoloe` 時的權重 |
| `sam31_model` | `~/models/sam3.1/sam3.1_multiplex.pt` | `detector=sam3.1` 時的權重 |
| `detector_threshold` | 0.10 | 偵測器輸出框的最低分數（追蹤時也用 0.10） |
| `trigger_score` / `trigger_frames` | 0.25 / 3 | 觸發用的分數門檻與連續次數 |
| `trigger_max_depth_m` | 0.35 | 瓶子比這個近才接手 |
| `min_policy_time_s` | 1.0 | rollout 開始後多久才允許接手 |
| `gain` / `max_speed_m_s` | 1.5 / 0.04 | 伺服增益與最大速度 |
| `lift_m` | 0.05 | 交回 ACT 前沿世界 +Z 抬升的距離（公尺），0 表示不抬升 |
| `detector_hz` | 30 | 偵測頻率上限。實際受推論時間限制：1 台相機約 28 次/s，2 台約 19 次/s |
| `idle_detect_every` | 3 | 有手臂在接手時，閒置手臂的相機每幾拍才偵測一次，讓接手的手臂更快 |
| `trigger_max_px` | 120 | 瓶子特徵離預抓點投影 最多幾 px 才接手，避免選到另一支手臂的瓶子 |
| `track_gate_m` | 0.04 | 接手後只追鎖定的瓶子：框的瓶子點離鎖定位置（水平）最多幾 m。常出現「沒有鎖定的瓶子，最近的框離鎖定的瓶子 4.x cm」時可放寬到 0.06 |
| `query_left` / `query_right` | 空白 | 每支手臂要找的瓶子，例如 `"coca cola bottle"`、`"blue bottle"`；免示教預設為 `bottle` |
| `freeze_other_arm` | `false` | 一支手臂 IBVS 時另一支停住，IBVS 結束後一起交回 ACT |
| `handback_ramp_s` / `handback_start_step_deg` | 2.0 / 0.3 | 交回 ACT 後多久內加嚴 step_guard、起始每拍上限（度）；還是太快就把 0.3 調小或 2.0 調大，0 = 不加嚴 |

夾爪開合角度、收斂門檻與前進速度可在 `servo.py` 的 `ServoConfig` 調整。
