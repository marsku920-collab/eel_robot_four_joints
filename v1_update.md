# 4 節仿生機器鰻魚系統：完整程式碼更動與原因總覽

本文件彙整專案從原始 **6 節（6-joint）** 架構調整為 **4 節（4-joint）** 並優化直游性能的所有程式碼修改與背後原因，涵蓋 **MuJoCo 模擬與 RL 訓練**、**ESP32 雙板韌體** 以及 **桌面端後端控制**。

---

## 一、 MuJoCo 物理模型（`mujoco_simulation/`）

### 1. `eel_body.xml` & `eel.xml`
* **程式碼更改**：
  * **移除末兩節**：刪除 `eel_body.xml` 中的 `servo5`、`servo6` 剛體結構，並從 `eel.xml` 的 `<contact>` 與 `<actuator>` 移除對應標籤。
  * **替換尾節幾何與慣量**：將原本 `servo6` 的尾鰭網格（`servo6_mesh`）與質量慣量（`mass="0.11626"`、`fullinertia`）移至新的末節 `servo4`（並於 `eel.xml` `<asset>` 保留 `servo6_mesh`）。
  * **補齊網格路徑**：確保 `eel_urdf/meshes/` 目錄內包含 `base_link.STL`、`servo1.STL`~`servo4.STL` 及 `servo6.STL`。
* **更改原因**：使模擬幾何與剛體質量分布對齊實體 4 節硬體配置（末節安裝尾鰭外殼較中間節重），並避免 MuJoCo 載入模型時因缺少網格檔或未定義致動器而報錯。

---

## 二、 強化學習環境與訓練管線（`mujoco_simulation/`）

### 1. `rl_free_swim_env.py`（核心 RL 環境與 Reward）
* **程式碼更改**：
  * **維度縮減（6 節 $\rightarrow$ 4 節）**：
    * `tail_ctrl_slice` 改為 `slice(0, 4)`、`tail_joint_names` 改為 `servo1`~`servo4`、`HopfCPG(num_joints=4)`。
    * `action_dim` 由 `6` 降為 `4`（`1` 維頻率 + `3` 維相鄰相位差），`joint_bias` 陣列長度改為 `4`。
    * `observation_space` 由 `shape=(24,)` 降為 `shape=(20,)`（減少 2 節的關節角與角速度共 4 維）。
  * **路徑防呆鎖定**：於 `__init__()` 載入 XML 前加入 `os.chdir(xml_dir)` 並使用絕對路徑 `abs_xml_path`。
  * **步態波形補償**：全域擺幅 `DEFAULT_FREE_SWIM_AJOINT_DEG` 由 `20.0°` 調升至 `22.0°`；`fixed_amp_scales` 改為前低後高的 `(1.1, 1.05, 1.15, 1.3)`。
  * **新增防偏航 Reward**：新增 `y_error_weight = 20.0` 與 `yaw_error_weight = 8.0`，於 `step()` 穩態總獎勵中加入 `reward_y = -20.0 * (y_pos ** 2)` 與 `reward_yaw = -8.0 * (yaw ** 2)`。
* **更改原因**：
  * 配合 4 節致動器數量調整張量維度，並解決評估回調（Evaluation Callback）切換工作目錄時找不到 `.STL` 檔的 `ValueError`。
  * 節數減少導致推進面積下降與頭部反作用力（Recoil）變明顯，透過增大尾節振幅補償推力，並藉由側向位移與偏航懲罰抑制直游走偏。

### 2. `train_free_swim_rl.py`（訓練與評估紀錄）
* **程式碼更改**：
  * **CSV 與評估陣列縮減**：`DETAILED_EVAL_FIELDS` 移除 `mean_phase_lag_4`、`mean_phase_lag_5`；`_evaluate()` 中的 `physical_action` 切片改為 `[:4]`，預設填充陣列改為 `np.full(4, np.nan)`；軌跡輸出 CSV 表頭同步移除多餘相位欄位。
  * **參數檢查**：`--fixed-amp-scales` 預期長度由 `6` 改為 `4`。
* **更改原因**：防止評估階段讀取 4 維動作陣列時發生 `IndexError: index 4 is out of bounds` 導致訓練中斷。

### 3. `export_straight_gait.py`（新增 4 節直游步態匯出腳本）
* **程式碼更改**：
  * 建立專用匯出腳本載入 `best_model.zip` 執行 Policy Rerun，過濾 warm-up 後對穩態區段的 `frequency` 與 `phase_lags` 取時間平均，並驗證 `amp_scales`（4 元素）、`phase_lags`（3 元素）、`joint_bias`（4 個 `0.0`）後輸出標準步態 `.json`。
* **更改原因**：專案原有匯出器僅支援轉向（Turning）任務，且實體 ESP32 無法直接推論 `.zip` 神經網路，需透過此腳本轉換為固定步態 JSON。

### 4. GUI 訓練超參數設定（`eel_pipeline_gui.py`）
* **參數更改**：`Straight freq high` 放寬至 `1.4 Hz`（範圍 `1.0 ~ 1.4`）；`Straight phase_lag high` 放寬至 `1.0 rad`（範圍 `0.5 ~ 1.0`）。
* **更改原因**：4 節機身僅剩 3 組相位差，放寬上限讓 PPO 能搜尋累積接近半波長（$\pi$）的高效推進波形。

---

## 三、 ESP32 雙板韌體與測試程式（`robot_eel/`）

### 1. Control Board（`robot_eel/control/`）
* **程式碼更改**：
  * `config.h`：將 `#define bodyNum 6` 改為 `#define bodyNum 4`。
  * `control.ino`：將全域陣列初值 `servoDefaultAngles`、`ampScales`、`jointBiasDeg` 縮減為 `4` 個元素，`phaseLags` 縮減為 `3` 個元素。
* **更改原因**：讓底層 CPG 運算與 LX-224 伺服馬達輪詢迴圈（`0` 至 `bodyNum - 1`）自動對應為 ID `1 ~ 4` 的四顆馬達，並避免編譯時出現 `too many initializers` 錯誤。

### 2. Camera Board（`robot_eel/camera/`）
* **程式碼更改**：
  * `config.h`：將 `#define bodyNum 6` 改為 `#define bodyNum 4`。
  * `ControlWsServer.cpp`：將全域封包 `g_pkt` 初始值中的陣列縮減為 `4` 個元素（`phaseLags` 為 `3` 個元素）。
* **更改原因**：確保 Camera Board 與 Control Board 之間的 UART 二進位封包結構（`sizeof(...)`）與 XOR checksum 長度完全一致，否則雙板通訊會因封包長度不符而丟包。

### 3. 單機 CPG 測試（`robot_eel/cpg_standalone/`）
* **程式碼更改**：確認 `config.h` 為 `bodyNum 4`，並將 `cpg_standalone.ino` 中的預設參數陣列縮減為 `4` 元素（`phaseLags` 為 `3` 元素）。
* **更改原因**：維持單機序列埠波形測試程式可正常編譯執行。

---

## 四、 桌面端後端控制與步態部署（`Release/python_backend/`）

### 1. `angle_generator.py`
* **程式碼更改**：第 10 行將 `SERVO_COUNT = 6` 修改為 `SERVO_COUNT = 4`。
* **更改原因**：自動同步 CPG 角度陣列輸出長度為 `4`，並在讀取 `json/` 目錄時自動過濾掉舊的 6 節步態檔，僅載入符合 4 節維度規格的新步態 JSON（放置於 `Release/python_backend/json/`）。