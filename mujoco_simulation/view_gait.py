
from __future__ import annotations

import argparse
import json
import csv
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from sim_config import DEFAULT_START_X, DEFAULT_START_Y, EEL_MODEL_XML
from hopf_cpg import (
    HopfCPG,
    HopfCPGParams,
    amp_scales_to_mu_scales,
    degrees_to_radians,
)


# =========================================================
# 1. 讀取執行參數
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="View a saved 4-joint Hopf CPG gait JSON."
    )

    parser.add_argument("gait", type=Path)
    parser.add_argument("--xml", default=EEL_MODEL_XML)
    parser.add_argument("--print-hz", type=float, default=2.0)

    parser.add_argument("--start-x", type=float, default=DEFAULT_START_X)
    parser.add_argument("--start-y", type=float, default=DEFAULT_START_Y)

    parser.add_argument("--print-contacts", action="store_true")
    parser.add_argument("--viewer-fps", type=float, default=60.0)

    parser.add_argument(
        "--camera-mode",
        choices=("fixed", "follow"),
        default="fixed",
    )
    parser.add_argument("--camera-distance", type=float, default=6.0)
    parser.add_argument("--camera-elevation", type=float, default=-70.0)

    parser.add_argument(
        "--contact-ignore-seconds",
        type=float,
        default=0.5,
    )

    return parser.parse_args()


# =========================================================
# 2. 讀取四關節 CPG 步態
# =========================================================

def load_gait(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        gait = json.load(f)

    required = (
        "ajoint",
        "freq",
        "wavelength",
        "amp_scales",
        "phase_lags",
        "joint_bias",
    )

    missing = [key for key in required if key not in gait]

    if missing:
        raise ValueError(
            f"{path} is missing required fields: {missing}"
        )

    if len(gait["amp_scales"]) != 4:
        raise ValueError("amp_scales must have 4 values")

    if len(gait["phase_lags"]) != 3:
        raise ValueError("phase_lags must have 3 values")

    if len(gait["joint_bias"]) != 4:
        raise ValueError("joint_bias must have 4 values")

    return gait


# =========================================================
# 3. 主程式
# =========================================================

def main():
    args = parse_args()
    gait = load_gait(args.gait)

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)

    model.opt.gravity[:] = (0, 0, 0)

    base_body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "base_link",
    )

    # 關閉水槽牆壁碰撞
    for geom_id in range(model.ngeom):
        name = (
            mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                geom_id,
            ) or ""
        )

        if name.startswith("wall_"):
            model.geom_contype[geom_id] = 0
            model.geom_conaffinity[geom_id] = 0

    # =====================================================
    # 4. 四關節 CPG 設定
    # =====================================================

    ajoint_deg = float(gait["ajoint"])
    ajoint_rad = degrees_to_radians(ajoint_deg)

    cpg_params = HopfCPGParams(
        frequency=float(gait["freq"]),
        wavelength=float(gait["wavelength"]),
        ajoint=ajoint_rad,
        mu_scales=amp_scales_to_mu_scales(
            tuple(float(v) for v in gait["amp_scales"])
        ),
        phase_lags=tuple(
            float(v) for v in gait["phase_lags"]
        ),
        joint_bias=tuple(
            float(v) for v in gait["joint_bias"]
        ),
    )

    cpg = HopfCPG(num_joints=4, params=cpg_params)

    gait_name = gait.get("name", args.gait.stem)

    last_print = 0.0
    print_period = 1.0 / max(args.print_hz, 1e-6)

    reset_count = 0

    print(f"Loaded gait: {gait_name}", flush=True)
    print(f"file={args.gait}", flush=True)
    print(
        f"ajoint={ajoint_deg:.3f} deg, "
        f"freq={cpg_params.frequency}, "
        f"wavelength={cpg_params.wavelength}",
        flush=True,
    )
    print(
        "joint_bias=",
        ", ".join(
            f"{v:.3f}" for v in cpg_params.joint_bias
        ),
        flush=True,
    )

    # =====================================================
    # 5. 重設模擬位置
    # =====================================================

    def reset_to_start():
        nonlocal reset_count

        mujoco.mj_resetData(model, data)

        base_xml_pos = model.body_pos[base_body_id]

        data.qpos[0] = args.start_x - base_xml_pos[0]
        data.qpos[1] = args.start_y - base_xml_pos[1]

        cpg.reset()
        reset_count += 1

        mujoco.mj_forward(model, data)

    reset_to_start()

    # =====================================================
    # 6. 新增：軌跡紀錄設定
    # =====================================================

    trail_points = []
    trajectory_rows = []


    # 每隔 0.1 秒（模擬時間）記錄一個位置
    trail_sample_dt = 0.10

    # 最多記錄 800 個位置
    max_trail_points = 800

    # 上一次記錄的位置時間
    last_trail_time = -1.0

    # 軌跡線粗細
    trail_radius = 0.007

    # RGBA：紅色
    trail_color = np.array(
        [1.0, 0.15, 0.15, 0.95],
        dtype=np.float32,
    )

    # =====================================================
    # 7. 開啟 MuJoCo Viewer
    # =====================================================

    with mujoco.viewer.launch_passive(model, data) as viewer:

        with viewer.lock():
            viewer.cam.lookat[:] = np.array(
                [args.start_x, args.start_y, -0.02]
            )
            viewer.cam.distance = args.camera_distance
            viewer.cam.elevation = args.camera_elevation
            viewer.cam.azimuth = 0

        target_fps = max(args.viewer_fps, 1.0)
        frame_dt = 1.0 / target_fps

        last_wall_clock = time.perf_counter()

        # =================================================
        # 8. 主模擬迴圈
        # =================================================

        while viewer.is_running():

            frame_start = time.perf_counter()

            wall_dt = min(
                frame_start - last_wall_clock,
                0.05,
            )
            last_wall_clock = frame_start

            target_sim_time = data.time + wall_dt

            # CPG 自動控制四個關節
            while data.time + 1e-12 < target_sim_time:

                targets = cpg.step(
                    data.time,
                    model.opt.timestep,
                    cpg_params,
                )

                data.ctrl[0:4] = np.clip(
                    targets,
                    -1.2,
                    1.2,
                )

                mujoco.mj_step(model, data)

            # 取得最新的鰻魚位置
            base_pos = data.xpos[base_body_id].copy()

            # =============================================
            # 9. 新增：儲存游動路徑
            # =============================================

            # 若模擬時間被重設，清除舊軌跡
            if data.time < last_trail_time:
                trail_points.clear()
                trajectory_rows.clear()
                last_trail_time = -1.0

            if data.time - last_trail_time >= trail_sample_dt:
                com_pos = data.subtree_com[base_body_id].copy() # 取得質心位置

                point = np.array(
                    [
                        base_pos[0],
                        base_pos[1],
                        base_pos[2] + 0.04,
                    ],
                    dtype=np.float64,
                )

                trail_points.append(point)
                trajectory_rows.append([
                    float(data.time),
                    float(com_pos[0]),
                    float(com_pos[1]),
                    float(data.qpos[2]),
                ])
                last_trail_time = data.time

                if len(trail_points) > max_trail_points:
                    trail_points.pop(0)

            # =============================================
            # 10. 終端機輸出數據
            # =============================================

            now = time.time()

            if now - last_print >= print_period:

                print(
                    f"run={reset_count:03d} | "
                    f"t={data.time:6.2f}s | "
                    f"x={base_pos[0]:8.3f} "
                    f"y={base_pos[1]:8.3f} "
                    f"yaw={data.qpos[2]:8.3f} | "
                    f"vx={data.qvel[0]:8.3f} "
                    f"vy={data.qvel[1]:8.3f} "
                    f"wz={data.qvel[2]:8.3f}",
                    flush=True,
                )

                last_print = now

            # =============================================
            # 11. 新增：在 MuJoCo 畫面繪製連續軌跡線
            # =============================================

            with viewer.lock():

                # 相機跟隨鰻魚
                if args.camera_mode == "follow":
                    viewer.cam.lookat[0] = base_pos[0]
                    viewer.cam.lookat[1] = base_pos[1]

                # 清除上一幀的額外線段
                viewer.user_scn.ngeom = 0

                # 配合 Viewer 可容納的最大幾何數量
                start_index = max(
                    0,
                    len(trail_points)
                    - viewer.user_scn.maxgeom
                    - 1,
                )

                for i in range(
                    start_index + 1,
                    len(trail_points),
                ):

                    p0 = trail_points[i - 1]
                    p1 = trail_points[i]

                    geom = viewer.user_scn.geoms[
                        viewer.user_scn.ngeom
                    ]

                    # 將相鄰位置連成紅色線段
                    mujoco.mjv_connector(
                        geom,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        trail_radius,
                        p0,
                        p1,
                    )

                    geom.rgba[:] = trail_color

                    viewer.user_scn.ngeom += 1

            viewer.sync()

            # 控制顯示更新頻率
            elapsed = time.perf_counter() - frame_start
            sleep_time = frame_dt - elapsed


            if sleep_time > 0:
                time.sleep(sleep_time)

    # =====================================================
    # 12. 關閉 MuJoCo 後，自動儲存 CSV
    # 這裡縮排 4 格：位於 main() 裡、Viewer 外面
    # =====================================================

    output_file = Path(f"{args.gait.stem}_trajectory.csv")

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "time",
            "com_x",
            "com_y",
            "yaw",
        ])

        writer.writerows(trajectory_rows)

    print(
        f"軌跡已儲存：{output_file.resolve()}",
        flush=True,
    )
    print(
        f"總共記錄 {len(trajectory_rows)} 筆資料",
        flush=True,
    )


if __name__ == "__main__":
    main()


