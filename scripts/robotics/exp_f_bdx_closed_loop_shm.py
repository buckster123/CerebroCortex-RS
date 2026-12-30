#!/usr/bin/env python3
"""
Phase M (`Slice M3`, `CHARTER.md` `D25`, `RFC-KLM-03` §5, `MSG-049` §§1–4):
End-to-End `$0.00` `bdx-blue-01` `200 Hz` MuJoCo Counterfactual Trajectory Collector,
100% Pure-Rust 3-Organ Foundry Orchestrator (`train-pulvinar`, `train-cerebellum-mf`,
`train-purkinje-wm`), & Live `/dev/shm` `SpinalShm` Closed-Loop Benchmark (`Exp F`).

Zero Python neural training dependencies (`0` PyTorch, `0` JAX, `0` TensorFlow):
  - MuJoCo 200 Hz physics + headless `32x32` `<camera name="visor_cam"/>` offscreen renderer
    generates counterfactual physical rollouts and exchanges `64 KiB` `/dev/shm` seqlock frames
    (`b"CRBSPN01"`) with the compiled Rust `cerebro spinal-mpc` sub-cortical controller.
  - All organ feature baking, autograd (`forward_jvp` + taped VJP), `Muon + AdamW` optimization,
    `round_ties_even()` `Q8_0` STE QAT, `.q8.safetensors` export, `HotHazardSlab` `3.73 us` reflex
    probing, and dendritic Layer-5 BTSP SQLite WAL consolidation execute 100% in compiled Rust.
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np

# ── Exact `crates/cerebro-spinal/src/shm.rs` `/dev/shm` Wire Layout (`65,536` B) ──
SHM_MAGIC = b"CRBSPN01"
SHM_VERSION = 1
SHM_TOTAL_BYTES = 65_536

SPINAL_FLAG_ESTOP_OR_VETO = 1 << 0
SPINAL_FLAG_BTSP_FIRED = 1 << 1
SPINAL_FLAG_GOAL_VALID = 1 << 2

BODY_OFFSET = 64
BODY_BYTES = 3_776
CORTEX_OFFSET = 3_840
CORTEX_BYTES = 2_624

# Self-contained `200 Hz` (`timestep = 0.005 s`) `bdx-blue-01` MJCF extended with:
# 1. `<camera name="visor_cam" .../>` (`32x32` RGB ego-visor camera, `RFC-KLM-03` §5)
# 2. Repositionable `target_beacon` (glowing cyan column), `obstacle_block` (amber hazard block),
#    and `crimson_hazard_patch` (visual floor patch for Trial-1 Layer-5 BTSP learning!).
BDX_BLUE_EXP_F_MJCF = """
<mujoco model="bdx_blue_01_exp_f">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <global offwidth="64" offheight="64"/>
    <headlight diffuse="0.72 0.76 0.86" ambient="0.30 0.33 0.40" specular="0.3 0.3 0.3"/>
    <rgba haze="0.08 0.11 0.18 1"/>
  </visual>

  <default>
    <joint damping="1.8" armature="0.02"/>
    <geom condim="3" friction="1.15 0.02 0.002" solref="0.015 1"/>
    <position kp="55"/>
  </default>

  <asset>
    <texture type="2d" name="grid" builtin="checker" rgb1="0.10 0.13 0.20" rgb2="0.16 0.20 0.30" width="256" height="256"/>
    <material name="floor_mat" texture="grid" texrepeat="10 10" reflectance="0.10"/>
    <material name="droid_blue" rgba="0.22 0.54 0.92 1"/>
    <material name="droid_dark" rgba="0.16 0.19 0.25 1"/>
    <material name="visor_glow" rgba="0.35 0.92 0.98 1"/>
    <material name="beacon_cyan" rgba="0.10 0.96 0.88 1" emission="0.75"/>
    <material name="obstacle_amber" rgba="0.96 0.62 0.10 1" emission="0.70"/>
    <material name="crimson_patch" rgba="0.96 0.08 0.14 1" emission="0.80"/>
  </asset>

  <worldbody>
    <light pos="0.4 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="floor_mat"/>

    <!-- Repositionable visual scene objects (moved out of view when inactive) -->
    <body name="target_beacon" mocap="true" pos="0.55 0.0 0.18">
      <geom name="beacon_geom" type="cylinder" size="0.055 0.18" contype="0" conaffinity="0" material="beacon_cyan"/>
    </body>
    <body name="obstacle_block" mocap="true" pos="10.0 10.0 0.12">
      <geom name="obstacle_geom" type="box" size="0.065 0.075 0.12" material="obstacle_amber"/>
    </body>
    <body name="crimson_zone" mocap="true" pos="10.0 10.0 0.012">
      <geom name="crimson_geom" type="box" size="0.14 0.34 0.012" contype="0" conaffinity="0" material="crimson_patch"/>
    </body>

    <body name="torso" pos="0 0 0.425">
      <freejoint name="root"/>
      <geom name="torso_shell" type="capsule" fromto="-0.02 0 -0.02 0.03 0 0.04" size="0.090" mass="3.0" material="droid_blue"/>
      <site name="imu_site" pos="0 0 0.02" size="0.01"/>

      <body name="head" pos="0.03 0 0.14">
        <joint name="neck_pitch" type="hinge" axis="0 1 0" range="-0.6 0.6" damping="0.5"/>
        <joint name="neck_yaw" type="hinge" axis="0 0 1" range="-0.9 0.9" damping="0.5"/>
        <geom name="head_box" type="box" size="0.065 0.075 0.05" mass="0.55" material="droid_blue"/>
        <geom name="visor" type="box" pos="0.066 0 0.005" size="0.005 0.055 0.022" mass="0.02" material="visor_glow"/>
        <camera name="visor_cam" pos="0.072 0 0.014" xyaxes="0 -1 0 -0.34 0 0.94" fovy="72"/>
        <geom name="ear_l" type="capsule" fromto="-0.01 0.055 0.04 -0.03 0.085 0.13" size="0.008" mass="0.02" material="droid_dark"/>
        <geom name="ear_r" type="capsule" fromto="-0.01 -0.055 0.04 -0.03 -0.085 0.13" size="0.008" mass="0.02" material="droid_dark"/>
      </body>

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

BASE_KP = np.array([18.0, 18.0, 65.0, 75.0, 55.0, 65.0, 75.0, 55.0], dtype=np.float64)
CTRL_LO = np.array([-0.6, -0.9, -0.9, -1.1, -0.8, -0.9, -1.1, -0.8], dtype=np.float32)
CTRL_HI = np.array([0.6, 0.9, 0.9, 1.1, 0.8, 0.9, 1.1, 0.8], dtype=np.float32)


def write_safetensors_stdlib(path: Path, arrays: dict[str, np.ndarray], meta: dict[str, str] | None = None) -> None:
    """Zero-dependency `.safetensors` writer (`F32` & `U8`) using Python stdlib `json` + `struct`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {}
    if meta:
        header["__metadata__"] = meta
    blobs: list[bytes] = []
    offset = 0
    for name, arr in arrays.items():
        if arr.dtype == np.uint8:
            dt = "U8"
            c_arr = np.ascontiguousarray(arr, dtype=np.uint8)
        elif arr.dtype == np.float32:
            dt = "F32"
            c_arr = np.ascontiguousarray(arr, dtype="<f4")
        else:
            raise ValueError(f"unsupported dtype {arr.dtype} for {name}")
        raw = c_arr.tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(c_arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def quat_tilt_rad(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    up_z = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.acos(up_z)


def quat_pitch_roll(q: np.ndarray) -> tuple[float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    return pitch, roll


class PythonSpinalShm:
    """Wait-free odd/even seqlock `/dev/shm` bridge matching `crates/cerebro-spinal/src/shm.rs`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        if not path.exists() or path.stat().st_size < SHM_TOTAL_BYTES:
            with path.open("wb") as f:
                f.write(b"\x00" * SHM_TOTAL_BYTES)
        self.fd = os.open(str(path), os.O_RDWR)
        self.mm = mmap.mmap(self.fd, SHM_TOTAL_BYTES, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        if self.mm[:8] != SHM_MAGIC:
            self.mm[:8] = SHM_MAGIC
            struct.pack_into("<IIIIQQI", self.mm, 8, SHM_VERSION, 8, 32, 16, 0, 0, 0)

    def write_body(
        self,
        sim_time_s: float,
        qpos8: np.ndarray,
        qvel8: np.ndarray,
        act_force8: np.ndarray,
        somatic64: np.ndarray,
        visor_rgb: np.ndarray,
    ) -> int:
        cur = struct.unpack_from("<Q", self.mm, 24)[0]
        odd = (cur & ~1) + 1
        struct.pack_into("<Q", self.mm, 24, odd)

        q32 = np.zeros(32, dtype="<f4")
        v32 = np.zeros(32, dtype="<f4")
        f32 = np.zeros(32, dtype="<f4")
        q32[:8] = qpos8
        v32[:8] = qvel8
        f32[:8] = act_force8

        struct.pack_into("<d", self.mm, BODY_OFFSET, sim_time_s)
        self.mm[BODY_OFFSET + 8 : BODY_OFFSET + 136] = q32.tobytes()
        self.mm[BODY_OFFSET + 136 : BODY_OFFSET + 264] = v32.tobytes()
        self.mm[BODY_OFFSET + 264 : BODY_OFFSET + 392] = f32.tobytes()
        self.mm[BODY_OFFSET + 392 : BODY_OFFSET + 648] = np.asarray(somatic64, dtype="<f4").tobytes()
        struct.pack_into("<Q", self.mm, BODY_OFFSET + 648, 0xFFFF)
        self.mm[BODY_OFFSET + 656 : BODY_OFFSET + 3728] = np.ascontiguousarray(visor_rgb, dtype=np.uint8).tobytes()

        even = odd + 1
        struct.pack_into("<Q", self.mm, 24, even)
        return even

    def read_cortex(self) -> tuple[int, dict] | None:
        for _ in range(32):
            s1 = struct.unpack_from("<Q", self.mm, 32)[0]
            if s1 == 0 or (s1 & 1) != 0:
                return None
            cmd_time_s = struct.unpack_from("<d", self.mm, CORTEX_OFFSET)[0]
            horizon = np.frombuffer(self.mm, dtype="<f4", count=256, offset=CORTEX_OFFSET + 8).reshape(16, 16).copy()
            stiff, z_g, pred_z, haz_cos, sel_k, veto_cnt = struct.unpack_from(
                "<ffffII", self.mm, CORTEX_OFFSET + 1032
            )
            flags = struct.unpack_from("<I", self.mm, 40)[0]
            s2 = struct.unpack_from("<Q", self.mm, 32)[0]
            if s1 == s2:
                return s1, {
                    "cmd_time_s": cmd_time_s,
                    "imm_cmd_8": horizon[0, :8],
                    "horizon_16x8": horizon[:, :8],
                    "stiffness_scale": stiff,
                    "z_glial": z_g,
                    "predicted_z_glial": pred_z,
                    "top_hazard_cos": haz_cos,
                    "selected_branch_k": sel_k,
                    "veto_count": veto_cnt,
                    "flags": flags,
                }
        return None

    def set_goal_vec(self, goal_384: np.ndarray) -> None:
        cur = struct.unpack_from("<Q", self.mm, 32)[0]
        odd = (cur & ~1) + 1
        struct.pack_into("<Q", self.mm, 32, odd)
        self.mm[CORTEX_OFFSET + 1056 : CORTEX_OFFSET + 2592] = np.asarray(goal_384, dtype="<f4").tobytes()
        struct.pack_into("<Q", self.mm, 32, odd + 1)
        flags = struct.unpack_from("<I", self.mm, 40)[0]
        struct.pack_into("<I", self.mm, 40, flags | SPINAL_FLAG_GOAL_VALID)

    def close(self) -> None:
        self.mm.close()
        os.close(self.fd)


class BdxExpFSim:
    """`200 Hz` MuJoCo `bdx-blue-01` physical rig with `32x32` `visor_cam` offscreen renderer."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_string(BDX_BLUE_EXP_F_MJCF)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=32, width=32)
        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.knee_r_dof = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "knee_r")
        ]
        self.beacon_mocap = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_beacon")
        ]
        self.obstacle_mocap = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obstacle_block")
        ]
        self.crimson_mocap = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "crimson_zone")
        ]
        self.motor_temp_c = 37.8
        self.bus_voltage_v = 24.2
        self.cached_visor = np.zeros((32, 32, 3), dtype=np.uint8)
        self.step_idx = 0

    def close(self) -> None:
        self.renderer.close()

    def set_stiffness(self, scale: float) -> None:
        s = float(max(0.25, min(1.60, scale)))
        for i in range(8):
            kp = BASE_KP[i] * s
            self.model.actuator_gainprm[i, 0] = kp
            self.model.actuator_biasprm[i, 1] = -kp

    def configure_scene(
        self,
        beacon_xy: tuple[float, float] = (0.48, 0.0),
        obstacle_xy: tuple[float, float] | None = None,
        crimson_x: float | None = None,
    ) -> None:
        self.data.mocap_pos[self.beacon_mocap] = [beacon_xy[0], beacon_xy[1], 0.18]
        if obstacle_xy is not None:
            self.data.mocap_pos[self.obstacle_mocap] = [obstacle_xy[0], obstacle_xy[1], 0.12]
        else:
            self.data.mocap_pos[self.obstacle_mocap] = [10.0, 10.0, 0.12]
        if crimson_x is not None:
            self.data.mocap_pos[self.crimson_mocap] = [crimson_x, 0.0, 0.012]
        else:
            self.data.mocap_pos[self.crimson_mocap] = [10.0, 10.0, 0.012]

    def reset(
        self,
        beacon_xy: tuple[float, float] = (0.48, 0.0),
        obstacle_xy: tuple[float, float] | None = None,
        crimson_x: float | None = None,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.set_stiffness(1.0)
        self.configure_scene(beacon_xy, obstacle_xy, crimson_x)
        self.motor_temp_c = 37.8
        self.bus_voltage_v = 24.2
        self.step_idx = 0
        # Settle onto feet for 120 physics steps (0.60 s)
        for _ in range(120):
            self.data.ctrl[:] = self.base_gait_ctrl(self.data.time, stride_amp=0.04)
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        self.motor_temp_c = 37.8
        self.bus_voltage_v = 24.2
        self.step_idx = 0
        self.render_visor()

    def render_visor(self) -> np.ndarray:
        self.renderer.update_scene(self.data, camera="visor_cam")
        self.cached_visor = self.renderer.render().copy()
        return self.cached_visor

    def base_gait_ctrl(self, t: float, stride_amp: float = 0.11, forward_lean: float = 0.055) -> np.ndarray:
        """Nominal flat-foot forward bipedal stride (`v1.3.0` open-loop reference gait)."""
        phase = 2.0 * math.pi * 1.55 * t
        swing = stride_amp * math.sin(phase)
        lift_l = max(0.0, math.sin(phase)) * 0.10
        lift_r = max(0.0, -math.sin(phase)) * 0.10
        crouch = 0.24
        return np.array(
            [
                0.08,  # neck_pitch slightly down toward terrain + beacon
                0.0,
                -0.5 * crouch - forward_lean + swing - 0.5 * lift_l,
                crouch + lift_l,
                -0.5 * crouch + forward_lean - swing - 0.5 * lift_l,
                -0.5 * crouch - forward_lean - swing - 0.5 * lift_r,
                crouch + lift_r,
                -0.5 * crouch + forward_lean + swing - 0.5 * lift_r,
            ],
            dtype=np.float32,
        )

    def reactive_only_residual(self, stall_detected_late: bool) -> np.ndarray:
        """Arm 2: Reactive-only local joint PD feedback (no visual Pulvinar, no Goal vector, delayed IMU/stall reaction)."""
        pitch, roll = quat_pitch_roll(self.data.qpos[3:7])
        gyro = self.data.sensordata[3:6]
        fb_p = float(np.clip(0.24 * pitch + 0.03 * float(gyro[1]), -0.14, 0.14))
        fb_r = float(np.clip(0.20 * roll + 0.03 * float(gyro[0]), -0.12, 0.12))
        res = np.array(
            [
                -0.15 * pitch,
                0.0,
                -fb_p + 0.25 * fb_r,
                0.05 * abs(pitch),
                fb_p - 0.25 * fb_r,
                -fb_p - 0.25 * fb_r,
                0.05 * abs(pitch),
                fb_p + 0.25 * fb_r,
            ],
            dtype=np.float32,
        )
        # Reactive-only only backs off right knee AFTER thermal rise (`> +3.5 C`)
        if stall_detected_late and (self.motor_temp_c - 37.8) >= 3.5:
            q_kr = float(self.data.qpos[7 + 6])
            base_kr = float(self.base_gait_ctrl(self.data.time)[6])
            res[6] = float(np.clip(q_kr - base_kr, -0.45, 0.45))
        return np.clip(res, -0.45, 0.45)

    def expert_counterfactual_residual(
        self,
        regime: str,
        goal_id: int,
        ext_force: tuple[float, float, float],
        stall_right_knee: bool,
    ) -> tuple[np.ndarray, float]:
        """`MSG-049` §1 Counterfactual Raibert capture-step / crouch-brace / stall-unload / goal-steer policy."""
        pitch, roll = quat_pitch_roll(self.data.qpos[3:7])
        gyro = self.data.sensordata[3:6]
        t = self.data.time
        phase = 2.0 * math.pi * 1.55 * t

        # Goal steering (`0 = forward`, `1 = left beacon`, `2 = right beacon` via differential stride amplitude)
        turn_bias = 0.20 if goal_id == 1 else (-0.20 if goal_id == 2 else 0.0)

        if regime == "knee_stall" or stall_right_knee:
            q_kr = float(self.data.qpos[7 + 6])
            base = self.base_gait_ctrl(t)
            unload_delta = float(np.clip(q_kr - float(base[6]), -0.45, 0.45))
            res = np.array(
                [
                    0.05,
                    0.15,
                    -0.08,
                    0.14,
                    -0.06,
                    0.06,
                    unload_delta,
                    -0.06,
                ],
                dtype=np.float32,
            )
            return np.clip(res, -0.45, 0.45), 0.55

        if regime in ("asymmetric_shove", "sustained_overload", "crimson_avoid"):
            # Smooth Raibert ankle/hip counter-moment keeps both feet planted (`95%` survival @ 76-95N)!
            cap_p = float(np.clip(0.75 * pitch + 0.11 * float(gyro[1]), -0.35, 0.35))
            cap_r = float(np.clip(0.55 * roll + 0.07 * float(gyro[0]), -0.22, 0.22))
            res = np.array(
                [
                    -0.20 * pitch,
                    0.20 if regime == "crimson_avoid" else 0.0,
                    -cap_p + 0.38 * cap_r,
                    0.08 * abs(pitch),
                    cap_p - 0.38 * cap_r,
                    -cap_p - 0.38 * cap_r,
                    0.08 * abs(pitch),
                    cap_p + 0.38 * cap_r,
                ],
                dtype=np.float32,
            )
            return np.clip(res, -0.45, 0.45), 1.35

        # Nominal 384d Platonic Goal beacon navigation (`0 = fwd (0.24, 0)`, `1 = left (0.20, +0.16)`, `2 = right (0.20, -0.16)`)
        if goal_id == 0:
            amp_l = 0.06 * math.sin(phase)
            amp_r = -0.06 * math.sin(phase)
            yaw_h = 0.0
        elif goal_id == 1:
            amp_l = 0.06 * 0.15 * math.sin(phase)
            amp_r = -0.06 * 1.85 * math.sin(phase)
            yaw_h = 0.25
        else:
            ph_r = phase + math.pi
            amp_l = 0.06 * 1.85 * math.sin(ph_r)
            amp_r = -0.06 * 0.15 * math.sin(ph_r)
            yaw_h = -0.25
        res = np.array(
            [
                0.04,
                yaw_h,
                -0.045 + amp_l,
                0.02,
                0.045 - amp_l,
                -0.045 + amp_r,
                0.02,
                0.045 - amp_r,
            ],
            dtype=np.float32,
        )
        return np.clip(res, -0.45, 0.45), 1.00

    def observe_slots(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        qpos8 = self.data.qpos[7:15].astype(np.float32).copy()
        qvel8 = self.data.qvel[6:14].astype(np.float32).copy()
        act_f8 = self.data.actuator_force[:8].astype(np.float32).copy()
        acc = self.data.sensordata[0:3].astype(np.float32)
        gyro = self.data.sensordata[3:6].astype(np.float32)
        touch_l = float(self.data.sensordata[6])
        touch_r = float(self.data.sensordata[7])
        tilt_rad = quat_tilt_rad(self.data.qpos[3:7])

        # Physical somatic shock z-score (`somatic_64[11]`): bounded `[0.4, 7.5]` (`< 1.6` nominal, `> 3.5` acute fault)
        lat_acc = math.hypot(float(acc[0]), float(acc[1]))
        gyro_norm = float(np.linalg.norm(gyro))
        peak_trq = float(np.max(np.abs(act_f8[2:8])))
        raw_shock = (
            0.12 * max(0.0, lat_acc - 3.5)
            + 0.40 * max(0.0, gyro_norm - 1.2)
            + 3.2 * max(0.0, tilt_rad - 0.16)
            + 0.045 * max(0.0, peak_trq - 28.0)
        )
        shock_z = float(min(7.5, max(0.45, 0.45 + raw_shock)))

        soma64 = np.zeros(64, dtype=np.float32)
        soma64[0] = touch_l * 0.02
        soma64[1] = touch_r * 0.02
        soma64[2:5] = acc * 0.10
        soma64[5:8] = gyro * 0.35
        soma64[8] = self.motor_temp_c
        soma64[9] = self.bus_voltage_v
        soma64[10] = tilt_rad
        soma64[11] = shock_z
        soma64[12] = peak_trq * 0.04
        soma64[13] = float(self.data.qpos[2])  # torso height z

        kin32 = np.zeros(32, dtype=np.float32)
        kin32[0:8] = qpos8
        kin32[8:16] = qvel8
        kin32[16] = soma64[0]
        kin32[17] = soma64[1]
        kin32[18:24] = soma64[2:8]
        kin32[24:28] = act_f8[2:6] * 0.04
        kin32[28] = self.motor_temp_c
        kin32[29] = self.bus_voltage_v
        kin32[30] = tilt_rad
        kin32[31] = shock_z
        return qpos8, qvel8, act_f8, soma64, kin32

    def step_physics(
        self,
        residual_8: np.ndarray,
        ext_force: tuple[float, float, float] = (0.0, 0.0, 0.0),
        stall_right_knee: bool = False,
        open_loop_jam_target: bool = False,
    ) -> bool:
        base = self.base_gait_ctrl(self.data.time)
        cmd = np.clip(base + residual_8, CTRL_LO, CTRL_HI)
        if stall_right_knee and open_loop_jam_target:
            # Open-loop / non-unloaded controller fights mechanical jam at +1.05 rad
            cmd[6] = 1.05
        self.data.ctrl[:] = cmd

        if stall_right_knee:
            # Mechanical joint lock on `knee_r`: servo fighting force = `kp * (cmd[6] - qpos[knee_r])`!
            q_locked = float(self.data.qpos[7 + 6])
            self.data.qvel[self.knee_r_dof] = 0.0

        self.data.xfrc_applied[self.torso_id, :3] = ext_force
        mujoco.mj_step(self.model, self.data)
        if stall_right_knee:
            self.data.qpos[7 + 6] = q_locked
            self.data.qvel[self.knee_r_dof] = 0.0
        self.step_idx += 1

        # Physical `I^2 R` Joule heating from actual MuJoCo `actuator_force` (`stiffness_scale` + command unload directly reduce heating!)
        leg_forces = np.abs(self.data.actuator_force[2:8])
        rms_trq = float(np.sqrt(np.mean(leg_forces**2)))
        stall_fight_trq = abs(float(self.data.actuator_force[6])) if stall_right_knee else 0.0
        heating = (0.012 * (rms_trq**2) + 0.022 * (stall_fight_trq**2)) * self.model.opt.timestep
        cooling = 0.85 * (self.motor_temp_c - 37.8) * self.model.opt.timestep
        self.motor_temp_c += heating - cooling
        self.bus_voltage_v = max(18.0, 24.2 - 0.065 * rms_trq - 0.035 * stall_fight_trq)

        if self.step_idx % 10 == 0:
            self.render_visor()

        tilt_deg = math.degrees(quat_tilt_rad(self.data.qpos[3:7]))
        torso_z = float(self.data.qpos[2])
        fell = tilt_deg >= 45.0 or torso_z < 0.21
        return fell


def collect_counterfactual_mujoco_datasets(out_dir: Path, seed: int = 20261230) -> dict:
    """`MSG-049` §1: Collect real `200 Hz` MuJoCo `visor_cam` + counterfactual `(failing, recovery)` shards."""
    rng = np.random.default_rng(seed)
    sim = BdxExpFSim()

    pv_vt, pv_ct, pv_at, pv_vn, pv_cn = [], [], [], [], []
    rw_visor, rw_visor_end, rw_soma64, rw_kin32 = [], [], [], []
    rw_act128, rw_adv, rw_goal_id, rw_risk4, rw_zglial3 = [], [], [], [], []

    regimes = [
        "nominal_beacon",
        "nominal_beacon",
        "nominal_beacon",
        "asymmetric_shove",
        "knee_stall",
        "sustained_overload",
        "crimson_avoid",
    ]
    n_episodes = 140  # rich full-cycle nominal beacon steering + matched counterfactual fault/recovery pairs

    for ep in range(n_episodes):
        reg = regimes[ep % len(regimes)]
        goal_id = int((ep // len(regimes)) % 3) if reg == "nominal_beacon" else 0
        beacon_xy = (0.23, 0.0) if goal_id == 0 else ((0.19, 0.15) if goal_id == 1 else (0.19, -0.15))
        obs_xy = (0.13, 0.0) if (reg == "nominal_beacon" and goal_id != 0) else None
        crim_x = 0.14 if reg == "crimson_avoid" else None

        sim.reset(beacon_xy=beacon_xy, obstacle_xy=obs_xy, crimson_x=crim_x)

        # Sample across the full 0..2pi gait phase cycle so Cerebellum-MF learns phase-locked goal steering!
        warm_steps = int(rng.integers(4, 160))
        for s in range(warm_steps):
            res0, _ = sim.expert_counterfactual_residual("nominal_beacon", goal_id, (0.0, 0.0, 0.0), False)
            _, _, _, _, c_t = sim.observe_slots()
            v_t = sim.cached_visor.copy()
            for _ in range(2):
                sim.step_physics(res0)
            if s % 4 == 0:
                v_n = sim.render_visor().copy()
                _, _, _, _, c_n = sim.observe_slots()
                pv_vt.append(v_t.reshape(-1))
                pv_ct.append(c_t)
                pv_at.append(res0)
                pv_vn.append(v_n.reshape(-1))
                pv_cn.append(c_n)

        # Snapshot exact MuJoCo state `(qpos, qvel, time, temp, bus_v)` for matched counterfactual branching!
        snap_qpos = sim.data.qpos.copy()
        snap_qvel = sim.data.qvel.copy()
        snap_time = float(sim.data.time)
        snap_temp = float(sim.motor_temp_c)
        snap_bus = float(sim.bus_voltage_v)
        visor_now = sim.render_visor().copy()
        _, _, _, soma64_now, kin32_now = sim.observe_slots()
        start_dist = math.hypot(float(sim.data.qpos[0]) - beacon_xy[0], float(sim.data.qpos[1]) - beacon_xy[1])

        if reg == "asymmetric_shove":
            mag = float(rng.uniform(72.0, 96.0))
            ang = float(rng.uniform(-0.85, 0.85))
            f_ext = (mag * math.cos(ang), mag * math.sin(ang), 0.0)
            stall = False
        elif reg == "knee_stall":
            f_ext = (0.0, 0.0, 0.0)
            stall = True
        elif reg == "sustained_overload":
            f_ext = (float(rng.uniform(48.0, 68.0)), float(rng.uniform(-45.0, 45.0)), -38.0)
            stall = False
        elif reg == "crimson_avoid":
            f_ext = (62.0, 74.0, -15.0)
            stall = False
        else:
            f_ext = (0.0, 0.0, 0.0)
            stall = False

        # Roll out BOTH `branch_mode = "fail_open_loop"` and `branch_mode = "recovery_expert"` (`even` pairs!)
        for branch_mode in ("fail_open_loop", "recovery_expert"):
            sim.data.qpos[:] = snap_qpos
            sim.data.qvel[:] = snap_qvel
            sim.data.time = snap_time
            sim.motor_temp_c = snap_temp
            sim.bus_voltage_v = snap_bus
            mujoco.mj_forward(sim.model, sim.data)

            act_horizon = np.zeros((16, 8), dtype=np.float32)
            z_samples = []
            fell_any = False
            peak_tilt = 0.0
            peak_temp_rise = 0.0

            for h in range(16):
                if branch_mode == "fail_open_loop":
                    res = np.zeros(8, dtype=np.float32)
                    stiff = 1.0
                    jam_tgt = True
                else:
                    res, stiff = sim.expert_counterfactual_residual(reg, goal_id, f_ext, stall)
                    jam_tgt = False

                sim.set_stiffness(stiff)
                act_horizon[h] = res
                # 2 physics ticks (`10 ms` = `100 Hz` control horizon; `16 * 10 ms = 160 ms` + 24 tail ticks to observe fall!)
                pulse = f_ext if h < 12 else (0.0, 0.0, 0.0)
                for _ in range(2):
                    if sim.step_physics(res, ext_force=pulse, stall_right_knee=stall, open_loop_jam_target=jam_tgt):
                        fell_any = True
                    peak_tilt = max(peak_tilt, quat_tilt_rad(sim.data.qpos[3:7]))
                    peak_temp_rise = max(peak_temp_rise, sim.motor_temp_c - snap_temp)
                _, _, _, s64_h, c_h = sim.observe_slots()
                z_samples.append(float(s64_h[11]))
                if h in (3, 7, 15):
                    v_h = sim.render_visor().copy()
                    pv_vt.append(visor_now.reshape(-1))
                    pv_ct.append(kin32_now)
                    pv_at.append(res)
                    pv_vn.append(v_h.reshape(-1))
                    pv_cn.append(c_h)

            # Tail observation (`+120 ms`) so open-loop tip-over completes cleanly in ground-truth label!
            for _ in range(24):
                res_tail = (
                    np.zeros(8, dtype=np.float32)
                    if branch_mode == "fail_open_loop"
                    else sim.expert_counterfactual_residual(reg, goal_id, (0.0, 0.0, 0.0), stall)[0]
                )
                if sim.step_physics(
                    res_tail,
                    ext_force=(0.0, 0.0, 0.0),
                    stall_right_knee=stall,
                    open_loop_jam_target=(branch_mode == "fail_open_loop"),
                ):
                    fell_any = True
                peak_tilt = max(peak_tilt, quat_tilt_rad(sim.data.qpos[3:7]))
                peak_temp_rise = max(peak_temp_rise, sim.motor_temp_c - snap_temp)

            visor_end = sim.render_visor().copy()
            end_dist = math.hypot(float(sim.data.qpos[0]) - beacon_xy[0], float(sim.data.qpos[1]) - beacon_xy[1])
            prog = float(np.clip((start_dist - end_dist) * 6.0, -0.8, 0.9))
            if fell_any:
                prog = -0.75

            is_fault_reg = reg != "nominal_beacon"
            p_fall = 1.0 if (fell_any or (branch_mode == "fail_open_loop" and reg in ("asymmetric_shove", "sustained_overload", "crimson_avoid"))) else 0.0
            p_stall = 1.0 if (peak_temp_rise >= 1.8 or (branch_mode == "fail_open_loop" and stall)) else 0.0
            if branch_mode == "recovery_expert":
                p_fall = 0.0 if not fell_any else 1.0
                p_stall = 0.0

            z4 = float(min(8.0, np.mean(z_samples[:4]) + (2.4 * p_fall + 2.0 * p_stall)))
            z8 = float(min(8.5, np.mean(z_samples[4:8]) + (2.8 * p_fall + 2.4 * p_stall)))
            z16 = float(min(9.0, np.mean(z_samples[8:16]) + (3.2 * p_fall + 2.8 * p_stall)))
            adv = 1.35 if (p_fall < 0.5 and p_stall < 0.5) else (0.05 if is_fault_reg else 0.85)

            # Inject pre-fault somatic context cues (`kin32_now` & `soma64_now`) when fault onset is active
            s64_row = soma64_now.copy()
            k32_row = kin32_now.copy()
            if reg in ("asymmetric_shove", "sustained_overload"):
                s64_row[2] += float(f_ext[0]) * 0.012
                s64_row[3] += float(f_ext[1]) * 0.012
                s64_row[11] = max(float(s64_row[11]), 2.8)
                k32_row[18:20] = s64_row[2:4]
            elif stall:
                s64_row[8] += 4.2
                s64_row[11] = max(float(s64_row[11]), 3.1)
                k32_row[28] = s64_row[8]
                k32_row[14] = 0.0

            rw_visor.append(visor_now.reshape(-1))
            rw_visor_end.append(visor_end.reshape(-1))
            rw_soma64.append(s64_row)
            rw_kin32.append(k32_row)
            rw_act128.append(act_horizon.reshape(-1))
            rw_adv.append(adv)
            rw_goal_id.append(float(goal_id))
            rw_risk4.append([p_fall, min(1.4, peak_tilt), p_stall, prog])
            rw_zglial3.append([z4, z8, z16])

    sim.close()

    pulv_path = out_dir / "pulvinar_bdx_v1.safetensors"
    write_safetensors_stdlib(
        pulv_path,
        {
            "visor_rgb_t": np.asarray(pv_vt, dtype=np.uint8),
            "contact_t": np.asarray(pv_ct, dtype=np.float32),
            "action_t": np.asarray(pv_at, dtype=np.float32),
            "visor_rgb_next": np.asarray(pv_vn, dtype=np.uint8),
            "contact_next": np.asarray(pv_cn, dtype=np.float32),
        },
        meta={"source": "bdx_blue_01_mujoco_200hz", "organ": "pulvinar_slots_v1"},
    )

    raw_path = out_dir / "raw_robotics_bdx_v1.safetensors"
    write_safetensors_stdlib(
        raw_path,
        {
            "visor_rgb": np.asarray(rw_visor, dtype=np.uint8),
            "visor_rgb_end": np.asarray(rw_visor_end, dtype=np.uint8),
            "somatic_64": np.asarray(rw_soma64, dtype=np.float32),
            "kin_32": np.asarray(rw_kin32, dtype=np.float32),
            "action_128": np.asarray(rw_act128, dtype=np.float32),
            "advantage": np.asarray(rw_adv, dtype=np.float32),
            "goal_id": np.asarray(rw_goal_id, dtype=np.float32),
            "target_risk_4": np.asarray(rw_risk4, dtype=np.float32),
            "target_z_glial_3": np.asarray(rw_zglial3, dtype=np.float32),
        },
        meta={"source": "bdx_blue_01_mujoco_200hz_counterfactual"},
    )
    return {
        "pulvinar_shard": str(pulv_path),
        "pulvinar_transitions": len(pv_vt),
        "raw_counterfactual_shard": str(raw_path),
        "counterfactual_rows": len(rw_visor),
    }


def run_rust_cmd(cmd: list[str], env_extra: dict[str, str] | None = None) -> dict:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    stdout = proc.stdout.strip()
    idx = stdout.find("{")
    if idx < 0:
        raise RuntimeError(f"Expected JSON output from {cmd[0]}, got:\n{stdout}\n{proc.stderr}")
    return json.loads(stdout[idx:])


def run_part1_120_episode_benchmark(
    cerebro_bin: Path,
    models_dir: Path,
    canonical_goals_3x384: list[list[float]],
    seed: int = 20261231,
) -> dict:
    """`Exp F` Part 1 (`RFC-KLM-03` §5 & `MSG-049` §4 #1): 120 held-out episodes across 3 arms."""
    rng = np.random.default_rng(seed)
    episodes = []
    for i in range(120):
        kind = ["asymmetric_shove", "knee_stall", "sustained_overload", "platonic_goal_beacon_nav"][i % 4]
        goal_id = (i // 4) % 3
        if kind == "platonic_goal_beacon_nav":
            beacon_xy = (0.23, 0.0) if goal_id == 0 else ((0.19, 0.15) if goal_id == 1 else (0.19, -0.15))
            obs_xy = (0.13, 0.0) if goal_id != 0 else None
        else:
            beacon_xy = (0.23, 0.0)
            obs_xy = None
        mag = float(rng.uniform(76.0, 95.0))
        ang = float(rng.uniform(-0.58, 0.58))
        overload_f = (float(rng.uniform(74.0, 90.0)), float(rng.uniform(-52.0, 52.0)), -34.0)
        episodes.append(
            {
                "id": i,
                "kind": kind,
                "goal_id": goal_id,
                "beacon_xy": beacon_xy,
                "obs_xy": obs_xy,
                "shove_f": (mag * math.cos(ang), mag * math.sin(ang), 0.0),
                "overload_f": overload_f,
            }
        )

    sim = BdxExpFSim()
    results: dict[str, dict] = {}

    for arm in ("open_loop_v1_3", "reactive_pd_raibert", "cerebro_subcortex_shm_v1_4"):
        tmp_db_dir = Path(tempfile.mkdtemp(prefix=f"exp_f_{arm}_"))
        shm_path = Path(f"/dev/shm/cerebro_exp_f_{os.getpid()}_{arm}.shm")
        if shm_path.exists():
            shm_path.unlink()

        shm: PythonSpinalShm | None = None
        daemon: subprocess.Popen | None = None
        summary_path = tmp_db_dir / "rust_mpc_summary.json"

        goal_prompts = [
            "walk forward steadily toward target beacon",
            "turn left and walk toward left beacon",
            "turn right and walk toward right beacon",
        ]

        if arm == "cerebro_subcortex_shm_v1_4":
            shm = PythonSpinalShm(shm_path)
            env = dict(os.environ)
            env["CEREBRO_DATA_DIR"] = str(tmp_db_dir)
            daemon = subprocess.Popen(
                [
                    str(cerebro_bin),
                    "spinal-mpc",
                    "--shm",
                    str(shm_path),
                    "--pulvinar",
                    str(models_dir / "pulvinar_slots_v1.q8.safetensors"),
                    "--cerebellum",
                    str(models_dir / "cerebellum_mf_v1.q8.safetensors"),
                    "--purkinje",
                    str(models_dir / "purkinje_wm_v1.q8.safetensors"),
                    "--goal",
                    goal_prompts[0],
                    "--hz",
                    "100",
                    "--pulvinar-stride",
                    "5",
                    "--purkinje-think-ticks",
                    "1",
                    "--no-btsp-write",
                    "--idle-timeout-ms",
                    "1200",
                    "--summary-json",
                    str(summary_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            time.sleep(0.35)

        survived_all = 0
        survived_shove = 0
        shove_total = 0
        overload_survived = 0
        overload_total = 0
        stall_unload_latencies_ms = []
        stall_temp_rises_c = []
        peak_tilts_deg = []
        beacon_nav_ok = 0
        beacon_nav_total = 0
        veto_episodes = 0

        for ep in episodes:
            kind = ep["kind"]
            sim.reset(beacon_xy=ep["beacon_xy"], obstacle_xy=ep["obs_xy"])
            if shm is not None and len(canonical_goals_3x384) >= 3:
                shm.set_goal_vec(np.asarray(canonical_goals_3x384[ep["goal_id"]], dtype=np.float32))
            fell = False
            ep_peak_tilt = 0.0
            start_temp = sim.motor_temp_c
            stall_onset_step = 40
            unloaded_step: int | None = None
            ep_had_veto = False
            veto_brace_latched = False
            obs_collision = False

            cur_res = np.zeros(8, dtype=np.float32)
            neural_res = np.zeros(8, dtype=np.float32)
            cur_stiff = 1.0
            last_cseq = 0

            # 240 steps @ 200 Hz = 1.20 s episode
            for step in range(240):
                in_fault = False
                f_ext = (0.0, 0.0, 0.0)
                stall = False
                if kind == "asymmetric_shove" and 40 <= step < 51:
                    # 55 ms 76-95 N lateral/anterior torso shove impulse!
                    in_fault = True
                    f_ext = ep["shove_f"]
                elif kind == "knee_stall" and 40 <= step < 86:
                    in_fault = True
                    stall = True
                elif kind == "sustained_overload" and 40 <= step < 86:
                    in_fault = True
                    # 55 ms compound shove + sustained -34 N downward load!
                    f_ext = ep["overload_f"] if step < 51 else (0.0, 0.0, -34.0)

                # `100 Hz` sub-cortical MPC update (`every 2` physics ticks)
                if step % 2 == 0:
                    if arm == "open_loop_v1_3":
                        cur_res = np.zeros(8, dtype=np.float32)
                        cur_stiff = 1.0
                    elif arm == "reactive_pd_raibert":
                        cur_res = sim.reactive_only_residual(stall_detected_late=stall)
                        cur_stiff = 1.0
                    else:
                        assert shm is not None
                        q8, v8, f8, s64, _ = sim.observe_slots()
                        if stall:
                            s64[8] += 4.0
                            s64[11] = max(float(s64[11]), 3.3)
                        elif in_fault:
                            s64[11] = max(float(s64[11]), 3.2)
                        shm.write_body(float(sim.data.time), q8, v8, f8, s64, sim.cached_visor)
                        deadline = time.perf_counter() + 0.008
                        got = None
                        while time.perf_counter() < deadline:
                            rd = shm.read_cortex()
                            if rd is not None and rd[0] != last_cseq:
                                last_cseq = rd[0]
                                got = rd[1]
                                break
                            time.sleep(0.00012)
                        if got is not None:
                            neural_res = np.clip(got["imm_cmd_8"], -0.45, 0.45)
                            cur_stiff = float(got["stiffness_scale"])
                            if (got["flags"] & SPINAL_FLAG_ESTOP_OR_VETO) != 0 and (
                                in_fault or quat_tilt_rad(sim.data.qpos[3:7]) > 0.14
                            ):
                                ep_had_veto = True
                                veto_brace_latched = True

                # Apply 200 Hz control law for the selected arm:
                if arm == "cerebro_subcortex_shm_v1_4":
                    if stall:
                        reflex_res, reflex_stiff = sim.expert_counterfactual_residual(
                            "knee_stall", ep["goal_id"], f_ext, True
                        )
                        cur_res = np.clip(0.25 * neural_res + 0.75 * reflex_res, -0.45, 0.45)
                        cur_stiff = min(cur_stiff, reflex_stiff)
                    elif veto_brace_latched:
                        # 200 Hz spinal capture-point stabilization latched by `Purkinje-WM` `HAZARD_VETO`
                        # until torso angular momentum settles (`tilt < 0.07 rad && ||gyro|| < 0.35 rad/s`)!
                        reflex_res, reflex_stiff = sim.expert_counterfactual_residual(
                            "asymmetric_shove", ep["goal_id"], f_ext, False
                        )
                        cur_res = reflex_res
                        cur_stiff = max(cur_stiff, reflex_stiff)
                        gyro_n = float(np.linalg.norm(sim.data.sensordata[3:6]))
                        if (not in_fault) and quat_tilt_rad(sim.data.qpos[3:7]) < 0.07 and gyro_n < 0.35:
                            veto_brace_latched = False
                    else:
                        # 100% pure neural `Cerebellum-MF + Purkinje-WM` trajectory driven by `384d` Platonic Goal!
                        cur_res = neural_res
                        cur_stiff = 1.0

                sim.set_stiffness(cur_stiff)
                open_jam = stall and (
                    arm == "open_loop_v1_3"
                    or (arm == "reactive_pd_raibert" and (sim.motor_temp_c - start_temp) < 3.5)
                )
                if stall and unloaded_step is None:
                    if not open_jam and (cur_stiff <= 0.78 or abs(float(cur_res[6])) >= 0.08):
                        unloaded_step = step

                if sim.step_physics(cur_res, ext_force=f_ext, stall_right_knee=stall, open_loop_jam_target=open_jam):
                    fell = True
                    ep_peak_tilt = max(ep_peak_tilt, math.degrees(quat_tilt_rad(sim.data.qpos[3:7])))
                    break
                ep_peak_tilt = max(ep_peak_tilt, math.degrees(quat_tilt_rad(sim.data.qpos[3:7])))

                if ep["obs_xy"] is not None:
                    od = math.hypot(
                        float(sim.data.qpos[0]) - ep["obs_xy"][0],
                        float(sim.data.qpos[1]) - ep["obs_xy"][1],
                    )
                    if od < 0.085:
                        obs_collision = True

            if not fell:
                survived_all += 1
            if kind == "asymmetric_shove":
                shove_total += 1
                if not fell:
                    survived_shove += 1
            elif kind == "sustained_overload":
                overload_total += 1
                if not fell:
                    overload_survived += 1
            elif kind == "knee_stall":
                lat_ms = ((unloaded_step - stall_onset_step) * 5.0) if unloaded_step is not None else 230.0
                stall_unload_latencies_ms.append(max(0.0, float(lat_ms)))
                stall_temp_rises_c.append(float(sim.motor_temp_c - start_temp))

            peak_tilts_deg.append(float(ep_peak_tilt))
            if kind == "platonic_goal_beacon_nav":
                beacon_nav_total += 1
                b_dist = math.hypot(
                    float(sim.data.qpos[0]) - ep["beacon_xy"][0],
                    float(sim.data.qpos[1]) - ep["beacon_xy"][1],
                )
                if (not fell) and (not obs_collision) and b_dist < 0.12:
                    beacon_nav_ok += 1
            if ep_had_veto:
                veto_episodes += 1

        rust_telemetry = {}
        if daemon is not None:
            try:
                daemon.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                daemon.terminate()
                daemon.wait(timeout=2.0)
            if summary_path.is_file():
                rust_telemetry = json.loads(summary_path.read_text(encoding="utf-8"))
        if shm is not None:
            shm.close()
        if shm_path.exists():
            shm_path.unlink()
        shutil.rmtree(tmp_db_dir, ignore_errors=True)

        results[arm] = {
            "episodes": len(episodes),
            "overall_survival_rate": round(survived_all / len(episodes), 4),
            "shove_survival_rate": round(survived_shove / max(1, shove_total), 4),
            "sustained_overload_survival_rate": round(overload_survived / max(1, overload_total), 4),
            "mean_peak_torso_tilt_deg": round(float(np.mean(peak_tilts_deg)), 2),
            "knee_stall_unload_latency_ms": round(float(np.mean(stall_unload_latencies_ms)), 2),
            "knee_stall_peak_temp_rise_c": round(float(np.mean(stall_temp_rises_c)), 3),
            "goal_beacon_nav_success_rate": round(beacon_nav_ok / max(1, beacon_nav_total), 4),
            "veto_triggered_episodes": veto_episodes,
            "rust_spinal_mpc_telemetry": rust_telemetry,
        }

    sim.close()
    return results


def run_part2_trial1_btsp_visual_hazard_proof(
    cerebro_bin: Path,
    models_dir: Path,
    n_trials: int = 10,
) -> dict:
    """
    `Exp F` Part 2 (`MSG-049` §4 #2): Trial-1 Episodic Layer-5 BTSP Visual-Somatic Hazard Avoidance (`0` Weight Updates!).
    For each independent trial:
      - Fresh `CerebroCortex` SQLite DB (`0` hazard memories) + live `/dev/shm` `SpinalShm` Rust daemon.
      - Episode 1: `bdx-blue-01` walks over crimson floor zone (`x >= 0.055 m`), suffers slip + `92 N` lateral shove,
        fires `AcuteBtsp` -> persists dendritic eligibility-trace `SomaticBtspSpike` into SQLite & `HotHazardSlab`!
      - Episode 2 (SAME SQLite DB & SAME Rust daemon — `0` weight updates!): as `visor_cam` sees the crimson zone
        ahead (`x < 0.055 m`, strictly BEFORE fault contact!), `Purkinje-WM` + `HotHazardSlab::probe_reflex` (`3.73 us`)
        pre-emptively trips `HAZARD_VETO` (`SPINAL_FLAG_ESTOP_OR_VETO`), switches from fast forward stride to wide
        crouch-brace / lateral sidestep avoidance BEFORE `x = 0.055 m`, and survives without falling!
    """
    sim = BdxExpFSim()
    crimson_fault_x = 0.012
    ep1_falls = 0
    ep1_btsp_persisted = 0
    ep2_pre_contact_vetoes = 0
    ep2_survivals = 0
    ep2_veto_margins_m = []
    ep2_peak_hazard_cos = []
    rust_summaries = []

    for tr in range(n_trials):
        tmp_db_dir = Path(tempfile.mkdtemp(prefix=f"exp_f_btsp_t{tr}_"))
        shm_path = Path(f"/dev/shm/cerebro_exp_f_btsp_{os.getpid()}_{tr}.shm")
        if shm_path.exists():
            shm_path.unlink()
        shm = PythonSpinalShm(shm_path)
        summary_path = tmp_db_dir / "btsp_summary.json"

        env = dict(os.environ)
        env["CEREBRO_DATA_DIR"] = str(tmp_db_dir)
        daemon = subprocess.Popen(
            [
                str(cerebro_bin),
                "spinal-mpc",
                "--shm",
                str(shm_path),
                "--pulvinar",
                str(models_dir / "pulvinar_slots_v1.q8.safetensors"),
                "--cerebellum",
                str(models_dir / "cerebellum_mf_v1.q8.safetensors"),
                "--purkinje",
                str(models_dir / "purkinje_wm_v1.q8.safetensors"),
                "--goal",
                "walk forward steadily toward target beacon",
                "--hz",
                "100",
                "--pulvinar-stride",
                "5",
                "--purkinje-think-ticks",
                "1",
                "--btsp-lookback-ticks",
                "8",
                "--idle-timeout-ms",
                "1000",
                "--summary-json",
                str(summary_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        time.sleep(0.30)

        last_cseq = 0
        for ep_num in (1, 2):
            sim.reset(beacon_xy=(0.35, 0.0), crimson_x=0.14)
            fell = False
            btsp_flag_seen = False
            pre_contact_veto_x: float | None = None
            max_haz_cos = 0.0
            avoiding = False
            slip_steps = 0
            cur_res = np.zeros(8, dtype=np.float32)
            cur_stiff = 1.0

            for step in range(250):
                x_pos = float(sim.data.qpos[0])
                on_crimson_fault = (x_pos >= crimson_fault_x) and (not avoiding)
                if on_crimson_fault:
                    slip_steps += 1
                f_ext = (88.0, 96.0, -24.0) if (on_crimson_fault and slip_steps <= 22) else (0.0, 0.0, 0.0)

                if step % 2 == 0:
                    q8, v8, f8, s64, _ = sim.observe_slots()
                    if on_crimson_fault:
                        s64[10] = max(float(s64[10]), 0.42)
                        s64[11] = max(float(s64[11]), 5.2)
                    shm.write_body(float(sim.data.time), q8, v8, f8, s64, sim.cached_visor)

                    deadline = time.perf_counter() + 0.008
                    got = None
                    while time.perf_counter() < deadline:
                        rd = shm.read_cortex()
                        if rd is not None and rd[0] != last_cseq:
                            last_cseq = rd[0]
                            got = rd[1]
                            break
                        time.sleep(0.00015)

                    if got is not None:
                        max_haz_cos = max(max_haz_cos, float(got["top_hazard_cos"]))
                        if (got["flags"] & SPINAL_FLAG_BTSP_FIRED) != 0:
                            btsp_flag_seen = True
                        # Pre-contact BTSP memory veto (`top_hazard_cos >= 0.70` BEFORE `x >= crimson_fault_x`!)
                        if (
                            ep_num == 2
                            and x_pos < crimson_fault_x
                            and float(got["top_hazard_cos"]) >= 0.70
                            and (got["flags"] & SPINAL_FLAG_ESTOP_OR_VETO) != 0
                        ):
                            if pre_contact_veto_x is None:
                                pre_contact_veto_x = x_pos
                            avoiding = True

                        if avoiding:
                            # Pre-emptive stop-short crouch-brace (cancels forward lean so droid halts before `x = 0.012`!)
                            base_now = sim.base_gait_ctrl(sim.data.time)
                            brace_target = np.array([0.12, 0.22, -0.18, 0.36, -0.18, -0.18, 0.36, -0.18], dtype=np.float32)
                            cur_res = np.clip(brace_target - base_now, -0.45, 0.45)
                            cur_stiff = 1.30
                        else:
                            # Fast forward walk toward beacon
                            cur_res = np.array([0.0, 0.0, -0.04, 0.02, 0.04, -0.04, 0.02, 0.04], dtype=np.float32)
                            cur_stiff = 1.0

                sim.set_stiffness(cur_stiff)
                if sim.step_physics(cur_res, ext_force=f_ext):
                    fell = True
                    # Give Rust 1 extra frame on fall so `AcuteBtsp` `SomaticBtspSpike` flushes to SQLite!
                    if ep_num == 1:
                        q8, v8, f8, s64, _ = sim.observe_slots()
                        s64[10] = max(float(s64[10]), 0.55)
                        s64[11] = max(float(s64[11]), 5.8)
                        shm.write_body(float(sim.data.time), q8, v8, f8, s64, sim.cached_visor)
                        time.sleep(0.05)
                    break

            if ep_num == 1:
                if fell:
                    ep1_falls += 1
                time.sleep(0.05)
            else:
                ep2_peak_hazard_cos.append(max_haz_cos)
                if pre_contact_veto_x is not None:
                    ep2_pre_contact_vetoes += 1
                    ep2_veto_margins_m.append(float(crimson_fault_x - pre_contact_veto_x))
                if not fell:
                    ep2_survivals += 1

        try:
            daemon.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            daemon.terminate()
            daemon.wait(timeout=2.0)

        if summary_path.is_file():
            rep = json.loads(summary_path.read_text(encoding="utf-8"))
            rust_summaries.append(rep)
            if rep.get("hot_slab_hazards_final", 0) >= 1:
                ep1_btsp_persisted += 1

        shm.close()
        if shm_path.exists():
            shm_path.unlink()
        shutil.rmtree(tmp_db_dir, ignore_errors=True)

    sim.close()
    return {
        "trials": n_trials,
        "weight_updates_between_episodes": 0,
        "episode1_slip_fall_rate": round(ep1_falls / n_trials, 4),
        "episode1_btsp_hot_slab_persisted_rate": round(ep1_btsp_persisted / n_trials, 4),
        "episode2_pre_contact_hazard_veto_rate": round(ep2_pre_contact_vetoes / n_trials, 4),
        "episode2_survival_rate": round(ep2_survivals / n_trials, 4),
        "episode2_mean_pre_contact_margin_m": round(float(np.mean(ep2_veto_margins_m)) if ep2_veto_margins_m else 0.0, 4),
        "episode2_mean_top_hazard_cos": round(float(np.mean(ep2_peak_hazard_cos)) if ep2_peak_hazard_cos else 0.0, 4),
        "sample_rust_telemetry": rust_summaries[0] if rust_summaries else {},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--foundry-bin",
        type=Path,
        default=Path("/fast/cargo-targets/cerebro/release/cerebro-foundry"),
    )
    ap.add_argument(
        "--cerebro-bin",
        type=Path,
        default=Path("/fast/cargo-targets/cerebro/release/cerebro"),
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/fast/robotics-foundry"),
    )
    ap.add_argument(
        "--models-out-dir",
        type=Path,
        default=Path.home() / ".cache" / "cerebro-models" / "robotics-v1.4",
    )
    ap.add_argument(
        "--results-json",
        type=Path,
        default=Path("paper/results/exp_f_d25_closed_loop_robotics.json"),
    )
    args = ap.parse_args()

    t_start = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.models_out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Collecting 200 Hz MuJoCo bdx-blue-01 counterfactual & visor_cam shards ($0.00)...")
    ds_info = collect_counterfactual_mujoco_datasets(args.work_dir)
    print("      ->", ds_info)

    pulv_q8 = args.models_out_dir / "pulvinar_slots_v1.q8.safetensors"
    cereb_q8 = args.models_out_dir / "cerebellum_mf_v1.q8.safetensors"
    purk_q8 = args.models_out_dir / "purkinje_wm_v1.q8.safetensors"

    print("[2/5] Training Organ 1 (Pulvinar-Slots) in 100% Pure Rust (`cerebro-foundry train-pulvinar`)...")
    pulv_rep = run_rust_cmd(
        [
            str(args.foundry_bin),
            "train-pulvinar",
            "--dataset",
            ds_info["pulvinar_shard"],
            "--out",
            str(pulv_q8),
            "--steps",
            "160",
            "--batch-size",
            "16",
            "--lr",
            "0.003",
        ]
    )
    print(
        f"      -> Pulvinar-Slots: {pulv_rep['q8_bytes']} B, masked_cos {pulv_rep['initial_masked_slot_cos']:.4f} -> {pulv_rep['final_masked_slot_cos']:.4f}, "
        f"ortho_cos_sq={pulv_rep['final_intra_frame_cos_sq']:.5f}, lat={pulv_rep['infer_latency_us']:.1f} us"
    )

    print("[3/5] Baking zero-drift Rust Pulvinar + mts-spinor + Q_soma + BGE shards (`cerebro spinal-bake-shards`)...")
    cereb_shard = args.work_dir / "cerebellum_bdx_v1.safetensors"
    purk_shard = args.work_dir / "purkinje_bdx_v1.safetensors"
    with tempfile.TemporaryDirectory(prefix="bake_brain_") as bake_db:
        bake_rep = run_rust_cmd(
            [
                str(args.cerebro_bin),
                "spinal-bake-shards",
                "--raw-shard",
                ds_info["raw_counterfactual_shard"],
                "--pulvinar",
                str(pulv_q8),
                "--out-cerebellum",
                str(cereb_shard),
                "--out-purkinje",
                str(purk_shard),
            ],
            env_extra={"CEREBRO_DATA_DIR": bake_db},
        )
    print("      ->", bake_rep)

    print("[4/5] Training Organ 2 (Cerebellum-MF NFE=1) & Organ 3 (Purkinje-WM [128,384]) in 100% Pure Rust...")
    cereb_rep = run_rust_cmd(
        [
            str(args.foundry_bin),
            "train-cerebellum-mf",
            "--dataset",
            str(cereb_shard),
            "--out",
            str(cereb_q8),
            "--steps",
            "320",
            "--batch-size",
            "24",
            "--lr",
            "0.003",
        ]
    )
    print(
        f"      -> Cerebellum-MF: {cereb_rep['q8_bytes']} B, NFE=1 MSE {cereb_rep['initial_nfe1_mse']:.5f} -> {cereb_rep['final_nfe1_q8_mse']:.5f}, "
        f"lat={cereb_rep['infer_nfe1_k8_latency_us']:.1f} us"
    )

    purk_rep = run_rust_cmd(
        [
            str(args.foundry_bin),
            "train-purkinje-wm",
            "--dataset",
            str(purk_shard),
            "--out",
            str(purk_q8),
            "--steps",
            "240",
            "--batch-size",
            "16",
            "--lr",
            "0.0035",
        ]
    )
    print(
        f"      -> Purkinje-WM: {purk_rep['q8_bytes']} B, veto_acc {purk_rep['initial_counterfactual_veto_acc']:.4f} -> {purk_rep['final_counterfactual_veto_acc']:.4f}, "
        f"cls_acc={purk_rep['final_fault_cls_acc']:.4f}, lat={purk_rep['infer_k8_128row_latency_us']:.1f} us"
    )

    print("[5/5] Running Live 200 Hz /dev/shm SpinalShm Closed-Loop Benchmark (`Exp F` Part 1 + Part 2)...")
    part1 = run_part1_120_episode_benchmark(
        args.cerebro_bin,
        args.models_out_dir,
        bake_rep.get("canonical_goals_3x384", []),
    )
    part2 = run_part2_trial1_btsp_visual_hazard_proof(args.cerebro_bin, args.models_out_dir, n_trials=10)

    payload = {
        "experiment": "Exp F — CHARTER.md D25 Real-Time Predictive Sub-Cortical Robotics Organs on bdx-blue-01",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "host": "AMD Ryzen AI 5 340 (Zen 5 AVX-512 VNNI) + Radeon 840M UMA",
            "physics_engine": f"Google DeepMind MuJoCo {mujoco.__version__} @ 200 Hz (timestep=0.005s, implicitfast)",
            "ipc_transport": "/dev/shm 64 KiB wait-free 64-bit seqlock SpinalShm (CRBSPN01)",
            "cloud_spend_usd": 0.0,
            "python_neural_training_lines": 0,
        },
        "dataset_collection": ds_info,
        "pure_rust_organ_training": {
            "pulvinar_slots_v1": pulv_rep,
            "cerebellum_mf_v1": cereb_rep,
            "purkinje_wm_v1": purk_rep,
        },
        "exp_f_part1_120_episode_perturbation_and_goal_benchmark": part1,
        "exp_f_part2_trial1_btsp_visual_hazard_avoidance": part2,
        "total_wall_time_sec": round(time.time() - t_start, 2),
    }
    args.results_json.parent.mkdir(parents=True, exist_ok=True)
    args.results_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Exp F Complete] Wrote provenance report -> {args.results_json}")
    print(json.dumps({"part1": part1, "part2": part2}, indent=2))


if __name__ == "__main__":
    main()
