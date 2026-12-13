# 4 節仿生機器鰻魚 RL 環境更動日誌(version1)（`rl_free_swim_env.py`）

本文件整理從原始 6 節直游環境轉換為 **4 節直游防偏航優化版** 的所有程式碼修改項目與原因。

---

## 1. 機構與強化學習空間維度調整（6 節 $\rightarrow$ 4 節）

| 修改位置 | 原始設定（6 節） | 更新後設定（4 節） | 修改原因 |
| :--- | :--- | :--- | :--- |
| **`tail_ctrl_slice`** | `slice(0, 6)` | `slice(0, 4)` | 配合 4 顆伺服馬達的致動器控制切片。 |
| **`tail_joint_names`** | `servo1` ~ `servo6` | `servo1` ~ `servo4` | 對應 4 節 XML 模型的關節名稱。 |
| **`cpg`** | `HopfCPG(num_joints=6)` | `HopfCPG(num_joints=4)` | 將 CPG 振盪器數量縮減為 4 個。 |
| **`action_dim`** | `6`（1 頻率 + 5 相位差） | `4`（1 頻率 + 3 相位差） | 4 個關節之間僅有 3 組相鄰相位差。 |
| **`observation_space`** | `shape=(24,)` | `shape=(20,)` | 關節角（`q`）與角速度（`qd`）各減少 2 維，總觀測維度從 24 降至 20。 |
| **`phase_lags` / `joint_bias`** | 切片 `1:6`、長度 `5` / `6` | 切片 `1:4`、長度 `3` / `4` | 避免執行與長度檢查時發生維度不符（`ValueError` / `IndexError`）。 |

---

## 2. CPG 步態與推力補償（維持 `target_speed = 0.17 m/s`）

| 修改參數 | 原始設定 | 更新後設定 | 修改原因 |
| :--- | :--- | :--- | :--- |
| **`DEFAULT_FREE_SWIM_AJOINT_DEG`** | `20.0°` | **`22.0°`** | 節數減少導致推進面積下降，適度加大全域擺幅以維持目標游速 `0.17 m/s`。 |
| **`fixed_amp_scales`** | `(1.225, 1.075, 1.075, 1.225)` | **`(1.1, 1.05, 1.15, 1.3)`** | 改為前低後高比例，增強尾節推力並抑制頭部左右搖晃（Recoil）。 |

---

## 3. Reward 函數優化（抑制直游左右偏航）

### 更新後數學公式
$$r = -100(\bar{v}_x - 0.17)^2 - 0.08f^2 - 20 y^2 - 8 \psi^2 + r_{\text{bound}}$$

| 新增項目 | 程式碼變數與數值 | 修改原因 |
| :--- | :--- | :--- |
| **側向位移懲罰** | `y_error_weight = 20.0`<br>`reward_y = -20.0 * (y_pos ** 2)` | 迫使 PPO 策略將游動軌跡維持在 $Y = 0$ 中心線上，防止側向飄移。 |
| **偏航角懲罰** | `yaw_error_weight = 8.0`<br>`reward_yaw = -8.0 * (yaw ** 2)` | 在魚頭（`base_link`）剛開始歪斜時即給予扣分，提前抑制轉向趨勢。 |
| **穩態獎勵加總** | `reward = reward_forward + reward_energy + reward_y + reward_yaw` | 將兩項新懲罰正式納入 `steady_state` 總獎勵計算，並輸出至 `info` 供監控。 |

---

## 4. 檔案載入路徑穩定性修正

| 修改位置 | 修改內容 | 修改原因 |
| :--- | :--- | :--- |
| **`__init__()`** | 新增 `os.chdir(xml_dir)`，並改用 `os.path.basename(abs_xml_path)` 載入模型 | 防止訓練過程觸發定期評估（`_evaluate`）建立新環境時，因工作目錄偏移導致 MuJoCo 找不到 `eel_urdf/meshes/base_link.STL`。 |

---

## 5. 配套 PPO 訓練 GUI 參數建議

啟動訓練時，建議同步於訓練介面放寬動作搜尋上限，讓 4 節模型能以對稱直線波形產生足夠推力：
* **`Straight freq high`**：`1.2` $\rightarrow$ **`1.4` Hz**
* **`Straight phase_lag high`**：`0.8` $\rightarrow$ **`1.0` rad**（使 3 組相位差可累積接近半波長 $\pi$）
