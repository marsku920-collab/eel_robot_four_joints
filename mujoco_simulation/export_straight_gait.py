import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from rl_free_swim_env import EelFreeSwimRLEnv, FreeSwimConfig

# 1. 4 節模型路徑與輸出路徑設定
model_path = Path(r"outputs\eel_train_gui\08_eval_log_dir\eel_train_gui_eval\best_model\best_model.zip")
output_path = Path(r"outputs\json\rl_gaits\four_joint_straight_rl.json")

# 2. 載入 4 節模擬環境與訓練好的 PPO 模型
cfg = FreeSwimConfig(target_speed=0.17)
env = EelFreeSwimRLEnv(cfg)
model = PPO.load(model_path, env=env)

obs, _ = env.reset()
freqs = []
phase_lags_list = []

# 3. 執行 Policy Rerun 並收集 warm-up 後穩態區段的動作
for _ in range(env.max_steps):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if info.get("steady_state", False):
        freqs.append(float(info["frequency"]))
        phase_lags_list.append(np.asarray(info["phase_lags"], dtype=np.float64))
    if terminated or truncated:
        break

if not freqs:
    raise RuntimeError("未收集到穩態區段資料，請確認模型是否能順利游過 warm-up 階段。")

# 4. 計算時間平均並驗證 4 節陣列維度
mean_freq = float(np.mean(freqs))
mean_phase_lags = np.mean(phase_lags_list, axis=0)
amp_scales = [float(x) for x in cfg.fixed_amp_scales]
joint_bias = [0.0] * 4

if len(amp_scales) != 4 or len(mean_phase_lags) != 3:
    raise ValueError(
        f"4 節模型維度不符！預期 amp_scales=4、phase_lags=3，"
        f"實際取得 amp_scales={len(amp_scales)}、phase_lags={len(mean_phase_lags)}"
    )

gait_data = {
    "name": "four_joint_straight_rl",
    "ajoint": round(float(np.degrees(cfg.fixed_ajoint)), 6),
    "freq": round(mean_freq, 6),
    "wavelength": round(float(cfg.fixed_wavelength), 6),
    "amp_scales": [round(x, 6) for x in amp_scales],
    "phase_lags": [round(float(x), 6) for x in mean_phase_lags],
    "joint_bias": joint_bias,
    "source": {
        "type": "ppo_4joint_free_swim_policy_rerun_mean",
        "num_joints": 4,
        "model": str(model_path.resolve()),
        "steady_state_samples": len(freqs),
        "target_speed": cfg.target_speed,
    },
}

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(gait_data, indent=2) + "\n", encoding="utf-8")

print(f"成功匯出 4 節固定步態 JSON: {output_path.resolve()}")
print(json.dumps(gait_data, indent=2))