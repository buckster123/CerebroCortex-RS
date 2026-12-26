#!/usr/bin/env python3
"""
MuJoCo Expressive Biped Droid (`bdx-blue-01`) -> CerebroCortex-RS Column 4 (`MtsJepaEncoder` + `L3` BTSP)
Live Somatic Proprioception Bridge (`CHARTER.md` `D16` & `D19`).

Runs a self-contained 10-DoF articulated bipedal droid (`bdx-blue-01`, inspired by the open
Disney/DeepMind/NVIDIA `Blue` BDX research robot) in Google DeepMind `MuJoCo` (`200 Hz` physics on
1 CPU core, `< 1%` CPU, zero NVIDIA GPU required) and streams 64-sample (`RevIN`) multi-sensor
somatic windows (`*.mts.json`) directly into `cerebro-mcp` (`ingest_file` -> `MtsJepaEncoder`
`3.8 MiB` `Separated Q8_0` -> `soma_bridge_v1` `384d` Platonic Hub + Layer-5 Trial-1 `BTSP` hazard
consolidation when `peak_abs_z >= 2.5`).

Modes:
  1. Headless 3-scenario verification / demo (`--demo-episodes`):
     - `nominal_waddle_patrol`   (`NOMINAL`, `peak_abs_z < 2.0` -> `working` layer)
     - `lateral_shove_impact`    (`HAZARD_SPIKE`, `85 N` torso shove -> `peak_abs_z >= 3.0` -> `L3` `btsp_plateau` `LongTerm`!)
     - `knee_stall_thermal_sag`  (`HAZARD_SPIKE`, actuator jam/torque/thermal surge -> `L3` `btsp_plateau` `LongTerm`!)
  2. Interactive 3D desktop viewer (`--viewer`):
     - Opens `mujoco.viewer.launch_passive` at 60 FPS (`200 Hz` physics).
     - Double-click the droid and `Ctrl + Right-Click drag` to shove/trip it live and watch
       `somatic_hazard` BTSP flashbulb stars appear in Lucida (`http://127.0.0.1:8766/?open=ask`)!
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

# Self-contained procedural MJCF for `bdx-blue-01` (compact bipedal expressive droid w/ IMU,
# joint torque sensors, and foot touch pads — zero external mesh files required).
BDX_BLUE_MJCF = """
<mujoco model="bdx_blue_01">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <headlight diffuse="0.7 0.75 0.85" ambient="0.25 0.28 0.35" specular="0.3 0.3 0.3"/>
    <rgba haze="0.08 0.11 0.18 1"/>
  </visual>

  <default>
    <joint damping="1.8" armature="0.02"/>
    <geom condim="3" friction="1.1 0.02 0.002" solref="0.015 1"/>
    <position kp="55"/>
  </default>

  <asset>
    <texture type="2d" name="grid" builtin="checker" rgb1="0.10 0.13 0.20" rgb2="0.15 0.19 0.28" width="256" height="256"/>
    <material name="floor_mat" texture="grid" texrepeat="8 8" reflectance="0.12"/>
    <material name="droid_blue" rgba="0.22 0.54 0.92 1"/>
    <material name="droid_dark" rgba="0.16 0.19 0.25 1"/>
    <material name="visor_glow" rgba="0.35 0.92 0.98 1"/>
  </asset>

  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="floor_mat"/>

    <body name="torso" pos="0 0 0.425">
      <freejoint name="root"/>
      <geom name="torso_shell" type="capsule" fromto="-0.02 0 -0.02 0.03 0 0.04" size="0.090" mass="3.0" material="droid_blue"/>
      <site name="imu_site" pos="0 0 0.02" size="0.01"/>

      <!-- Expressive head + antenna ears -->
      <body name="head" pos="0.03 0 0.14">
        <joint name="neck_pitch" type="hinge" axis="0 1 0" range="-0.6 0.6" damping="0.5"/>
        <joint name="neck_yaw" type="hinge" axis="0 0 1" range="-0.9 0.9" damping="0.5"/>
        <geom name="head_box" type="box" size="0.065 0.075 0.05" mass="0.55" material="droid_blue"/>
        <geom name="visor" type="box" pos="0.066 0 0.005" size="0.005 0.055 0.022" mass="0.02" material="visor_glow"/>
        <geom name="ear_l" type="capsule" fromto="-0.01 0.055 0.04 -0.03 0.085 0.13" size="0.008" mass="0.02" material="droid_dark"/>
        <geom name="ear_r" type="capsule" fromto="-0.01 -0.055 0.04 -0.03 -0.085 0.13" size="0.008" mass="0.02" material="droid_dark"/>
      </body>

      <!-- Left 3-DoF Leg -->
      <body name="thigh_l" pos="0 0.095 -0.05">
        <joint name="hip_l" type="hinge" axis="0 1 0" range="-0.9 0.9"/>
        <geom type="capsule" fromto="0 0 0 -0.03 0 -0.16" size="0.026" mass="0.45" material="droid_dark"/>
        <body name="shin_l" pos="-0.03 0 -0.16">
          <joint name="knee_l" type="hinge" axis="0 1 0" range="-1.1 1.1"/>
          <geom type="capsule" fromto="0 0 0 0.04 0 -0.16" size="0.022" mass="0.35" material="droid_blue"/>
          <body name="foot_l" pos="0.04 0 -0.17">
            <joint name="ankle_l" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <geom name="foot_geom_l" type="box" pos="0.005 0.015 -0.015" size="0.125 0.080 0.018" mass="0.55" material="droid_dark"/>
            <site name="foot_touch_l" type="box" pos="0.005 0.015 -0.018" size="0.126 0.081 0.020" rgba="0 1 0 0"/>
          </body>
        </body>
      </body>

      <!-- Right 3-DoF Leg -->
      <body name="thigh_r" pos="0 -0.095 -0.05">
        <joint name="hip_r" type="hinge" axis="0 1 0" range="-0.9 0.9"/>
        <geom type="capsule" fromto="0 0 0 -0.03 0 -0.16" size="0.026" mass="0.45" material="droid_dark"/>
        <body name="shin_r" pos="-0.03 0 -0.16">
          <joint name="knee_r" type="hinge" axis="0 1 0" range="-1.1 1.1"/>
          <geom type="capsule" fromto="0 0 0 0.04 0 -0.16" size="0.022" mass="0.35" material="droid_blue"/>
          <body name="foot_r" pos="0.04 0 -0.17">
            <joint name="ankle_r" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <geom name="foot_geom_r" type="box" pos="0.005 -0.015 -0.015" size="0.125 0.080 0.018" mass="0.55" material="droid_dark"/>
            <site name="foot_touch_r" type="box" pos="0.005 -0.015 -0.018" size="0.126 0.081 0.020" rgba="0 1 0 0"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_neck_pitch" joint="neck_pitch" kp="18" ctrlrange="-0.6 0.6"/>
    <position name="act_neck_yaw"   joint="neck_yaw"   kp="18" ctrlrange="-0.9 0.9"/>
    <position name="act_hip_l"      joint="hip_l"      kp="65" ctrlrange="-0.9 0.9"/>
    <position name="act_knee_l"     joint="knee_l"     kp="75" ctrlrange="-1.1 1.1"/>
    <position name="act_ankle_l"    joint="ankle_l"    kp="55" ctrlrange="-0.8 0.8"/>
    <position name="act_hip_r"      joint="hip_r"      kp="65" ctrlrange="-0.9 0.9"/>
    <position name="act_knee_r"     joint="knee_r"     kp="75" ctrlrange="-1.1 1.1"/>
    <position name="act_ankle_r"    joint="ankle_r"    kp="55" ctrlrange="-0.8 0.8"/>
  </actuator>

  <sensor>
    <accelerometer name="imu_acc" site="imu_site"/>
    <gyro name="imu_gyro" site="imu_site"/>
    <touch name="touch_l" site="foot_touch_l"/>
    <touch name="touch_r" site="foot_touch_r"/>
  </sensor>
</mujoco>
"""

WINDOW_LEN = 64
SAMPLE_EVERY_STEPS = 6  # 200 Hz physics / 6 = 33.3 Hz somatic sampling (~1.92s per 64-sample RevIN window)


def quat_tilt_deg(q: np.ndarray) -> float:
    """Angle in degrees between torso local +Z axis and world +Z up vector."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    up_z = 1.0 - 2.0 * (x * x + y * y)
    up_z = max(-1.0, min(1.0, up_z))
    return math.degrees(math.acos(up_z))


def quat_pitch_rad(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinp = 2.0 * (w * y - z * x)
    return math.asin(max(-1.0, min(1.0, sinp)))


class CerebroMcpClient:
    """Persistent stdio JSON-RPC 2.0 client keeping `MtsJepaEncoder` & `BgeSmallEncoder` warm."""

    def __init__(self, binary: str, data_dir: str, model_dir: str, agent_id: str = "FORGE") -> None:
        env = dict(os.environ)
        env["CEREBRO_DATA_DIR"] = data_dir
        env["CEREBRO_MODEL_DIR"] = model_dir
        self.agent_id = agent_id
        self._req_id = 0
        self.proc = subprocess.Popen(
            [binary],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        self.call_rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "mujoco-bdx-soma-bridge", "version": "1.0"},
            },
        )

    def call_rpc(self, method: str, params: dict) -> dict:
        self._req_id += 1
        frame = json.dumps({"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params})
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(frame + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("cerebro-mcp closed stdout unexpectedly")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"MCP error: {resp['error']}")
        return resp["result"]

    def call_tool(self, name: str, arguments: dict) -> dict:
        args = {"agent_id": self.agent_id, **arguments}
        res = self.call_rpc("tools/call", {"name": name, "arguments": args})
        return json.loads(res["content"][0]["text"])

    def ingest_mts_window(self, mts_path: Path, extra_tags: list[str]) -> dict:
        rep = self.call_tool(
            "ingest_file",
            {
                "file_path": str(mts_path),
                "tags": ["mujoco", "bdx-blue-01", "robotics", *extra_tags],
            },
        )
        mem_id = (rep.get("memory_ids") or [None])[0]
        mem = self.call_tool("get_memory", {"memory_id": mem_id}) if mem_id else {}
        return {"ingest": rep, "memory": mem}

    def close(self) -> None:
        if self.proc.poll() is None:
            if self.proc.stdin:
                self.proc.stdin.close()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.terminate()


class BdxSomaticRig:
    def __init__(self, node_id: str = "bdx-blue-01") -> None:
        self.node_id = node_id
        self.model = mujoco.MjModel.from_xml_string(BDX_BLUE_MJCF)
        self.data = mujoco.MjData(self.model)
        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.motor_temp_c = 37.8
        self.bus_voltage_v = 24.2
        self.step_idx = 0
        self.buffers: dict[str, collections.deque[float]] = {
            "imu_acc_z_ms2": collections.deque(maxlen=WINDOW_LEN),
            "imu_acc_lat_ms2": collections.deque(maxlen=WINDOW_LEN),
            "imu_gyro_norm_rads": collections.deque(maxlen=WINDOW_LEN),
            "torso_tilt_deg": collections.deque(maxlen=WINDOW_LEN),
            "leg_torque_peak_nm": collections.deque(maxlen=WINDOW_LEN),
            "foot_contact_total_n": collections.deque(maxlen=WINDOW_LEN),
            "motor_temp_c": collections.deque(maxlen=WINDOW_LEN),
            "bus_voltage_v": collections.deque(maxlen=WINDOW_LEN),
        }
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.motor_temp_c = 37.8
        self.bus_voltage_v = 24.2
        self.step_idx = 0
        for q in self.buffers.values():
            q.clear()
        # Settle onto feet & fill thermal steady state for 220 physics steps (1.1s) before recording:
        for _ in range(220):
            self.step_controller(waddle_amp=0.05)
        self.motor_temp_c = 37.8
        for q in self.buffers.values():
            q.clear()
        self.step_idx = 0

    def step_controller(
        self,
        waddle_amp: float = 0.08,
        ext_force_world: tuple[float, float, float] = (0.0, 0.0, 0.0),
        stall_right_knee: bool = False,
    ) -> dict[str, float] | None:
        t = self.data.time
        q_root = self.data.qpos[3:7]
        pitch = quat_pitch_rad(q_root)
        phase = 2.0 * math.pi * 1.2 * t

        # Expressive head bob + look-around:
        self.data.ctrl[0] = 0.12 * math.sin(phase * 2.0) - 0.3 * pitch
        self.data.ctrl[1] = 0.25 * math.sin(phase * 0.5)

        # Flat-foot kinematic waddle (`hip + knee + ankle == 0` keeps feet strictly parallel to floor!):
        swing = waddle_amp * math.sin(phase)
        crouch = 0.24
        self.data.ctrl[2] = -0.5 * crouch + swing
        self.data.ctrl[3] = crouch
        self.data.ctrl[4] = -0.5 * crouch - swing

        self.data.ctrl[5] = -0.5 * crouch - swing
        if stall_right_knee:
            # Simulate acute mechanical jam / obstacle stall fighting high commanded deflection:
            self.data.ctrl[6] = 1.08
            self.data.qvel[self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "knee_r")]] = 0.0
        else:
            self.data.ctrl[6] = crouch
        self.data.ctrl[7] = -0.5 * crouch + swing

        self.data.xfrc_applied[self.torso_id, :3] = ext_force_world
        mujoco.mj_step(self.model, self.data)
        self.step_idx += 1

        # Integrate actuator Joule heating (`I^2 * R` thermal model) & battery bus sag:
        leg_forces = np.abs(self.data.actuator_force[2:8])
        peak_trq = float(np.max(leg_forces))
        rms_trq = float(np.sqrt(np.mean(leg_forces ** 2)))
        heating_rate = (0.015 * (rms_trq ** 2) + (14.0 if stall_right_knee else 0.0)) * self.model.opt.timestep
        cooling_rate = 0.85 * (self.motor_temp_c - 37.8) * self.model.opt.timestep
        self.motor_temp_c += heating_rate - cooling_rate
        self.bus_voltage_v = 24.2 - 0.085 * rms_trq - (2.4 if stall_right_knee else 0.0)

        if self.step_idx % SAMPLE_EVERY_STEPS != 0:
            return None

        acc = self.data.sensordata[0:3]
        gyro = self.data.sensordata[3:6]
        touch_l = float(self.data.sensordata[6])
        touch_r = float(self.data.sensordata[7])

        sample = {
            "imu_acc_z_ms2": round(float(acc[2]), 4),
            "imu_acc_lat_ms2": round(float(math.hypot(float(acc[0]), float(acc[1]))), 4),
            "imu_gyro_norm_rads": round(float(np.linalg.norm(gyro)), 4),
            "torso_tilt_deg": round(quat_tilt_deg(self.data.qpos[3:7]), 4),
            "leg_torque_peak_nm": round(peak_trq, 4),
            "foot_contact_total_n": round(touch_l + touch_r, 4),
            "motor_temp_c": round(self.motor_temp_c, 4),
            "bus_voltage_v": round(self.bus_voltage_v, 4),
        }
        for k, v in sample.items():
            self.buffers[k].append(v)
        return sample

    def window_ready(self) -> bool:
        return len(self.buffers["torso_tilt_deg"]) >= WINDOW_LEN

    def compute_peak_tail_z(self) -> tuple[float, str]:
        best_z = 0.0
        best_ch = ""
        for ch, dq in self.buffers.items():
            arr = np.asarray(dq, dtype=np.float32)
            std = float(np.std(arr))
            if std > 1e-4:
                z = abs(float(arr[-1] - np.mean(arr)) / std)
                if z > best_z:
                    best_z = z
                    best_ch = ch
        return best_z, best_ch

    def export_mts_json(self, out_path: Path, scenario: str) -> tuple[float, str]:
        peak_z, top_ch = self.compute_peak_tail_z()
        payload = {
            "node": self.node_id,
            "notes": f"scenario={scenario} top_channel={top_ch} peak_abs_z={peak_z:.3f}",
            "channels": {k: list(dq) for k, dq in self.buffers.items()},
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return peak_z, top_ch


def run_demo_episodes(args: argparse.Namespace) -> None:
    rig = BdxSomaticRig(node_id=args.node_id)
    out_dir = Path(args.out_dir)
    mcp = CerebroMcpClient(args.cerebro_mcp, args.data_dir, args.model_dir, args.agent_id)
    t_wall0 = time.perf_counter()
    total_phys_steps = 0

    scenarios = [
        ("nominal_waddle_patrol", ["patrol", "nominal"]),
        ("lateral_shove_impact", ["impact", "shove", "balance"]),
        ("knee_stall_thermal_sag", ["actuator-stall", "overheat", "power-sag"]),
    ]

    try:
        for name, tags in scenarios:
            rig.reset()
            # Run 64 somatic samples = 384 physics steps (1.92 simulated seconds @ 200 Hz):
            for s_idx in range(WINDOW_LEN):
                for sub in range(SAMPLE_EVERY_STEPS):
                    ext = (0.0, 0.0, 0.0)
                    stall = False
                    if name == "lateral_shove_impact" and s_idx == 63:
                        # Sharp 280 N external shove impulse in the final window frame!
                        ext = (-140.0, 240.0, 35.0)
                    elif name == "knee_stall_thermal_sag" and s_idx >= 62:
                        stall = True
                    rig.step_controller(waddle_amp=0.05, ext_force_world=ext, stall_right_knee=stall)
                    total_phys_steps += 1

            mts_file = out_dir / f"{args.node_id}_{name}.mts.json"
            peak_z, top_ch = rig.export_mts_json(mts_file, name)
            ingested = mcp.ingest_mts_window(mts_file, [name, *tags])
            mem = ingested["memory"]
            meta = mem.get("metadata") or {}
            has_soma_emb = "soma_embedding_b64" in meta
            print(
                f"[{name}]\n"
                f"  file={mts_file.name} | local_peak_z={peak_z:.2f} ({top_ch})\n"
                f"  memory_id={mem.get('id', '')[:8]} | layer={mem.get('layer')} | salience={mem.get('salience')} "
                f"| tags={mem.get('tags')}\n"
                f"  MtsJepaEncoder_256d={has_soma_emb} | l5_plasticity={meta.get('l5_plasticity', 'standard')} "
                f"| soma_peak_z={meta.get('soma_peak_z')}"
            )
    finally:
        mcp.close()

    wall_s = time.perf_counter() - t_wall0
    sim_s = total_phys_steps * rig.model.opt.timestep
    print(
        f"\n[MuJoCo -> Column 4 Summary] simulated {sim_s:.2f}s ({total_phys_steps} steps @ 200 Hz) "
        f"in {wall_s*1000:.1f} ms wall time ({total_phys_steps / max(wall_s, 1e-6):.0f} Hz incl. Q8 MTS-JEPA + BGE + SQLite!)"
    )


def run_interactive_viewer(args: argparse.Namespace) -> None:
    import mujoco.viewer

    rig = BdxSomaticRig(node_id=args.node_id)
    out_dir = Path(args.out_dir)
    mcp = CerebroMcpClient(args.cerebro_mcp, args.data_dir, args.model_dir, args.agent_id)
    last_ingest_t = -10.0
    event_seq = 0

    print(
        f"=== Interactive MuJoCo BDX Droid Somatic Streamer (`{args.node_id}`) ===\n"
        f"  Tip: Double-click the blue droid, then hold Ctrl + Right-Click drag to shove/trip it!\n"
        f"  Hazards (`peak_abs_z >= 2.5`) auto-ingest into {args.data_dir} & trigger L3 BTSP stars in Lucida."
    )
    try:
        with mujoco.viewer.launch_passive(rig.model, rig.data) as viewer:
            while viewer.is_running():
                t0 = time.perf_counter()
                sample = rig.step_controller(waddle_amp=0.08)
                viewer.sync()

                if sample is not None and rig.window_ready():
                    peak_z, top_ch = rig.compute_peak_tail_z()
                    now_sim = rig.data.time
                    is_hazard = peak_z >= 2.5 and (now_sim - last_ingest_t) >= 3.0
                    is_heartbeat = (now_sim - last_ingest_t) >= 30.0
                    if is_hazard or is_heartbeat:
                        event_seq += 1
                        kind = "live_hazard" if is_hazard else "live_heartbeat"
                        mts_file = out_dir / f"{args.node_id}_{kind}_{event_seq:03d}.mts.json"
                        rig.export_mts_json(mts_file, kind)
                        res = mcp.ingest_mts_window(mts_file, [kind, top_ch])
                        mem = res["memory"]
                        meta = mem.get("metadata") or {}
                        print(
                            f"  -> [{kind.upper()}] #{mem.get('id','')[:8]} peak_z={peak_z:.2f} ({top_ch}) "
                            f"layer={mem.get('layer')} l5={meta.get('l5_plasticity', 'standard')}"
                        )
                        last_ingest_t = now_sim

                dt_rem = rig.model.opt.timestep - (time.perf_counter() - t0)
                if dt_rem > 0:
                    time.sleep(dt_rem)
    finally:
        mcp.close()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="MuJoCo BDX Droid -> CerebroCortex-RS Column 4 Somatic Bridge")
    ap.add_argument("--demo-episodes", action="store_true", help="Run 3 headless nominal + hazard episodes")
    ap.add_argument("--viewer", action="store_true", help="Launch interactive 3D OpenGL MuJoCo droid viewer")
    ap.add_argument("--node-id", default="bdx-blue-01")
    ap.add_argument("--agent-id", default="FORGE")
    ap.add_argument("--out-dir", default="/fast/mujoco-soma/windows")
    ap.add_argument("--data-dir", default=os.environ.get("CEREBRO_DATA_DIR", "/home/andre/Projects/CerebroCortex/data"))
    ap.add_argument("--model-dir", default=os.environ.get("CEREBRO_MODEL_DIR", os.path.expanduser("~/.cache/cerebro-models")))
    ap.add_argument("--cerebro-mcp", default=str(repo_root / "target/release/cerebro-mcp"))
    args = ap.parse_args()

    if args.viewer:
        run_interactive_viewer(args)
    else:
        run_demo_episodes(args)


if __name__ == "__main__":
    main()
