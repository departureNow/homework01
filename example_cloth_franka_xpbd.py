# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Cloth Franka XPBD (smooth / no solver switch)
###########################################################################

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

if __package__ is None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

import numpy as np
import warp as wp
from pxr import Usd

import newton
import newton.examples
import newton.usd
import newton.utils
from newton import ModelBuilder, eval_fk
from newton.solvers import SolverXPBD


@dataclass
class XPBDSmoothConfig:
    # 核心求解
    sim_substeps: int = 8
    iterations: int = 14
    soft_contact_relaxation: float = 0.65
    soft_body_relaxation: float = 0.72

    # 接触（cm 尺度）
    soft_contact_ke: float = 6.0e2
    soft_contact_kd: float = 5.0e-2
    soft_contact_mu: float = 0.08
    cloth_body_contact_margin: float = 0.16
    particle_radius: float = 0.15

    # 布料结构
    spring_ke: float = 1200.0
    spring_kd: float = 0.008
    edge_ke: float = 0.6
    edge_kd: float = 0.08

    # 平滑稳定项
    velocity_damping: float = 0.14
    max_velocity_cm_s: float = 420.0
    max_step_dx_cm: float = 1.4
    robot_qd_smooth: float = 0.15
    robot_qd_max: float = 2.8
    contact_ramp_frames: int = 80


@wp.kernel
def scale_positions(src: wp.array[wp.vec3], scale: float, dst: wp.array[wp.vec3]):
    i = wp.tid()
    dst[i] = src[i] * scale


@wp.kernel
def scale_body_transforms(src: wp.array[wp.transform], scale: float, dst: wp.array[wp.transform]):
    i = wp.tid()
    p = wp.transform_get_translation(src[i])
    q = wp.transform_get_rotation(src[i])
    dst[i] = wp.transform(p * scale, q)


@wp.kernel
def damp_and_clamp_particle_qd(
    qd: wp.array[wp.vec3],
    damping: float,
    vmax: float,
):
    i = wp.tid()
    v = qd[i] * (1.0 - damping)
    speed = wp.length(v)
    if speed > vmax and speed > 1.0e-8:
        v = v * (vmax / speed)
    qd[i] = v


@wp.kernel
def clamp_particle_step_dx(
    q_prev: wp.array[wp.vec3],
    q_new: wp.array[wp.vec3],
    qd_new: wp.array[wp.vec3],
    dt: float,
    max_dx: float,
):
    i = wp.tid()
    dx = q_new[i] - q_prev[i]
    d = wp.length(dx)
    if d > max_dx and d > 1.0e-8:
        q_new[i] = q_prev[i] + dx * (max_dx / d)
        qd_new[i] = (q_new[i] - q_prev[i]) / dt


@wp.kernel
def compute_ee_delta(
    body_q: wp.array[wp.transform],
    offset: wp.transform,
    body_id: int,
    bodies_per_world: int,
    target: wp.transform,
    ee_delta: wp.array[wp.spatial_vector],
):
    world_id = wp.tid()
    tf = body_q[bodies_per_world * world_id + body_id] * offset
    pos = wp.transform_get_translation(tf)
    pos_des = wp.transform_get_translation(target)
    pos_diff = pos_des - pos
    rot = wp.transform_get_rotation(tf)
    rot_des = wp.transform_get_rotation(target)
    ang_diff = rot_des * wp.quat_inverse(rot)
    ee_delta[world_id] = wp.spatial_vector(
        pos_diff[0], pos_diff[1], pos_diff[2], ang_diff[0], ang_diff[1], ang_diff[2]
    )


class Example:
    """
    仅 XPBD：无 VBD/PBD 切换开关。
    所有可调参数集中在 XPBDSmoothConfig，便于直接修改 XPBD 结果风格。
    """

    def __init__(self, viewer, args):
        self.viewer = viewer
        self.cfg = XPBDSmoothConfig()

        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = self.cfg.sim_substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.frame_count = 0
        self.viz_scale = 0.01  # cm -> m

        self.scene = ModelBuilder(gravity=-981.0)
        self.add_robot = True
        self.add_cloth = True
        self.enable_table_collision = True

        if self.add_robot:
            franka = ModelBuilder()
            self.create_articulation(franka)
            for i in range(len(franka.body_flags)):
                franka.body_flags[i] = int(newton.BodyFlags.KINEMATIC)
            self.scene.add_world(franka)
            self.bodies_per_world = franka.body_count
            self.dof_q_per_world = franka.joint_coord_count
            self.dof_qd_per_world = franka.joint_dof_count

        self.table_hx_cm = 40.0
        self.table_hy_cm = 40.0
        self.table_hz_cm = 10.0
        self.table_pos_cm = wp.vec3(0.0, -50.0, 10.0)
        self.table_shape_idx = -1
        if self.enable_table_collision:
            self.table_shape_idx = self.scene.shape_count
            self.scene.add_shape_box(
                -1,
                wp.transform(self.table_pos_cm, wp.quat_identity()),
                hx=self.table_hx_cm,
                hy=self.table_hy_cm,
                hz=self.table_hz_cm,
            )

        if self.add_cloth:
            shirt_usd_path = newton.examples.get_asset("unisex_shirt.usd")
            usd_stage = Usd.Stage.Open(shirt_usd_path)
            usd_prim = usd_stage.GetPrimAtPath("/root/shirt")
            shirt_mesh = newton.usd.get_mesh(usd_prim)
            vertices = [wp.vec3(v) for v in shirt_mesh.vertices]
            self.scene.add_cloth_mesh(
                vertices=vertices,
                indices=shirt_mesh.indices,
                rot=wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi),
                pos=wp.vec3(0.0, 70.0, 30.0),
                vel=wp.vec3(0.0, 0.0, 0.0),
                density=0.6,
                scale=1.0,
                edge_ke=self.cfg.edge_ke,
                edge_kd=self.cfg.edge_kd,
                add_springs=True,
                spring_ke=self.cfg.spring_ke,
                spring_kd=self.cfg.spring_kd,
                particle_radius=self.cfg.particle_radius,
            )

        self.scene.add_ground_plane()
        self.model = self.scene.finalize(requires_grad=False)
        self.model.set_gravity((0.0, 0.0, -981.0))
        self.model.particle_max_velocity = self.cfg.max_velocity_cm_s
        self.model.soft_contact_ke = self.cfg.soft_contact_ke
        self.model.soft_contact_kd = self.cfg.soft_contact_kd
        self.model.soft_contact_mu = self.cfg.soft_contact_mu

        if self.table_shape_idx >= 0:
            flags = self.model.shape_flags.numpy()
            flags[self.table_shape_idx] &= ~int(newton.ShapeFlags.VISIBLE)
            self.model.shape_flags = wp.array(flags, dtype=self.model.shape_flags.dtype, device=self.model.device)

        # Robot-shape contact
        shape_ke = self.model.shape_material_ke.numpy()
        shape_kd = self.model.shape_material_kd.numpy()
        shape_mu = self.model.shape_material_mu.numpy()
        shape_ke[...] = 2.0e3
        shape_kd[...] = 1.0e-3
        shape_mu[...] = 0.2
        self.model.shape_material_ke = wp.array(
            shape_ke, dtype=self.model.shape_material_ke.dtype, device=self.model.shape_material_ke.device
        )
        self.model.shape_material_kd = wp.array(
            shape_kd, dtype=self.model.shape_material_kd.dtype, device=self.model.shape_material_kd.device
        )
        self.model.shape_material_mu = wp.array(
            shape_mu, dtype=self.model.shape_material_mu.dtype, device=self.model.shape_material_mu.device
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        self.collision_pipeline = newton.CollisionPipeline(
            self.model, soft_contact_margin=self.cfg.cloth_body_contact_margin
        )
        self.contacts = self.collision_pipeline.contacts()

        self.solver = SolverXPBD(
            self.model,
            iterations=self.cfg.iterations,
            soft_contact_relaxation=self.cfg.soft_contact_relaxation,
            soft_body_relaxation=self.cfg.soft_body_relaxation,
        )
        self.solver.debug_nan = True

        if self.model.joint_count > 0:
            self.model.joint_enabled.zero_()
        if self.model.edge_count > 0:
            self.model.edge_rest_angle.zero_()

        self.joint_q_cpu = self.model.joint_q.numpy().copy()
        self.target_joint_qd_cpu = np.zeros(self.model.joint_dof_count, dtype=np.float32)
        self.prev_target_joint_qd_cpu = np.zeros_like(self.target_joint_qd_cpu)

        self.set_up_control()

        eval_fk(self.model, self.state_0.joint_q, self.model.joint_qd, self.state_0)
        if self.model.body_count > 0:
            wp.copy(self.state_1.body_q, self.state_0.body_q)
            wp.copy(self.state_1.body_qd, self.state_0.body_qd)

        # visualization helpers
        self.sim_shape_transform = self.model.shape_transform
        self.sim_shape_scale = self.model.shape_scale
        xform_np = self.model.shape_transform.numpy().copy()
        xform_np[:, :3] *= self.viz_scale
        self.viz_shape_transform = wp.array(xform_np, dtype=wp.transform, device=self.model.device)
        scale_np = self.model.shape_scale.numpy().copy()
        scale_np *= self.viz_scale
        self.viz_shape_scale = wp.array(scale_np, dtype=wp.vec3, device=self.model.device)

        self.viz_state = self.model.state()
        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(-0.6, 0.6, 1.24), -42.0, -58.0)

    # --------------------- robot control ---------------------

    def set_up_control(self):
        out_dim = 6
        in_dim = self.model.joint_dof_count

        def onehot(i, n):
            return wp.array([1.0 if j == i else 0.0 for j in range(n)], dtype=float)

        self.Jacobian_one_hots = [onehot(i, out_dim) for i in range(out_dim)]

        @wp.kernel
        def compute_body_out(
            body_q: wp.array[wp.transform],
            body_qd: wp.array[wp.spatial_vector],
            body_com: wp.array[wp.vec3],
            body_out: wp.array[float],
        ):
            ee_id = wp.static(self.endeffector_id)
            ee_offset = wp.static(wp.vec3(*self.endeffector_offset.p))
            x_wb = body_q[ee_id]
            r_world = wp.transform_vector(x_wb, ee_offset - body_com[ee_id])
            qd = body_qd[ee_id]
            omega = wp.spatial_bottom(qd)
            v_com = wp.spatial_top(qd)
            v_tip = v_com + wp.cross(omega, r_world)
            body_out[0] = v_tip[0]
            body_out[1] = v_tip[1]
            body_out[2] = v_tip[2]
            body_out[3] = omega[0]
            body_out[4] = omega[1]
            body_out[5] = omega[2]

        self.compute_body_out_kernel = compute_body_out
        self.temp_state_for_jacobian = self.model.state(requires_grad=True)
        self.body_out = wp.empty(out_dim, dtype=float, requires_grad=True)
        self.J_flat = wp.empty(out_dim * in_dim, dtype=float)
        self.ee_delta = wp.empty(1, dtype=wp.spatial_vector)
        self.initial_pose = self.model.joint_q.numpy().copy()

    def create_articulation(self, builder):
        asset_path = newton.utils.download_asset("franka_emika_panda")
        builder.add_urdf(
            str(asset_path / "urdf" / "fr3_franka_hand.urdf"),
            xform=wp.transform((-50.0, -50.0, 0.0), wp.quat_identity()),
            floating=False,
            scale=100,
            enable_self_collisions=False,
            collapse_fixed_joints=True,
            force_show_colliders=False,
        )
        builder.joint_q[:6] = [0.0, 0.0, 0.0, -1.59695, 0.0, 2.5307]

        # 精简关键帧：保持节奏平滑，避免激进控制引入布料高频激励
        self.robot_key_poses = np.array(
            [
                [3.0, 20.0, -55.0, 35.0, 0.9239, -0.3827, 0.0, 0.0, 0.8],
                [2.0, 20.0, -55.0, 22.0, 0.9239, -0.3827, 0.0, 0.0, 0.8],
                [2.0, 20.0, -55.0, 22.0, 0.9239, -0.3827, 0.0, 0.0, 0.1],
                [2.5, 0.0, -35.0, 32.0, 0.9239, -0.3827, 0.0, 0.0, 0.1],
                [1.5, 0.0, -35.0, 32.0, 0.9239, -0.3827, 0.0, 0.0, 0.8],
                [2.0, -20.0, -55.0, 35.0, 0.9239, -0.3827, 0.0, 0.0, 0.8],
            ],
            dtype=np.float32,
        )
        self.targets = self.robot_key_poses[:, 1:]
        self.transition_duration = self.robot_key_poses[:, 0]
        self.target = self.targets[0]
        self.robot_key_poses_time = np.cumsum(self.robot_key_poses[:, 0])
        self.endeffector_id = builder.body_count - 3
        self.endeffector_offset = wp.transform([0.0, 0.0, 22.0], wp.quat_identity())

    def compute_body_jacobian(self, model, joint_q, joint_qd):
        joint_q.requires_grad = True
        joint_qd.requires_grad = True
        in_dim = model.joint_dof_count

        tape = wp.Tape()
        with tape:
            eval_fk(model, joint_q, joint_qd, self.temp_state_for_jacobian)
            wp.launch(
                self.compute_body_out_kernel,
                1,
                inputs=[
                    self.temp_state_for_jacobian.body_q,
                    self.temp_state_for_jacobian.body_qd,
                    self.model.body_com,
                ],
                outputs=[self.body_out],
            )

        for i in range(6):
            tape.backward(grads={self.body_out: self.Jacobian_one_hots[i]})
            wp.copy(self.J_flat[i * in_dim : (i + 1) * in_dim], joint_qd.grad)
            tape.zero()

    def generate_control_joint_qd(self, state_in):
        if self.sim_time >= self.robot_key_poses_time[-1]:
            self.target_joint_qd_cpu[:] = 0.0
            self.prev_target_joint_qd_cpu[:] = 0.0
            return

        current_interval = np.searchsorted(self.robot_key_poses_time, self.sim_time)
        self.target = self.targets[current_interval]

        wp.launch(
            compute_ee_delta,
            dim=1,
            inputs=[
                state_in.body_q,
                self.endeffector_offset,
                self.endeffector_id,
                self.bodies_per_world,
                wp.transform(*self.target[:7]),
            ],
            outputs=[self.ee_delta],
        )

        self.compute_body_jacobian(self.model, state_in.joint_q, state_in.joint_qd)
        j = self.J_flat.numpy().reshape(-1, self.model.joint_dof_count)
        delta_target = self.ee_delta.numpy()[0]

        q = self.joint_q_cpu
        j_inv = np.linalg.pinv(j)
        i = np.eye(j.shape[1], dtype=np.float32)
        n = i - j_inv @ j
        q_des = q.copy()
        q_des[1:] = self.initial_pose[1:]
        delta_q = j_inv @ delta_target + n @ (q_des - q)
        delta_q[-2] = self.target[-1] * 4.0 - q[-2]
        delta_q[-1] = self.target[-1] * 4.0 - q[-1]

        # 控制平滑：去掉“突变开关感”，降低对布料的脉冲激励
        desired = np.clip(delta_q.astype(np.float32), -self.cfg.robot_qd_max, self.cfg.robot_qd_max)
        alpha = self.cfg.robot_qd_smooth
        self.target_joint_qd_cpu = (1.0 - alpha) * self.prev_target_joint_qd_cpu + alpha * desired
        self.prev_target_joint_qd_cpu[:] = self.target_joint_qd_cpu

    # --------------------- simulation ---------------------

    def _apply_xpbd_profile(self):
        # 接触参数使用缓启动，避免开局硬碰硬导致 jitter
        ramp = min(1.0, float(self.frame_count + 1) / max(1, self.cfg.contact_ramp_frames))
        self.model.soft_contact_ke = self.cfg.soft_contact_ke * ramp
        self.model.soft_contact_kd = self.cfg.soft_contact_kd
        self.model.soft_contact_mu = self.cfg.soft_contact_mu
        self.model.particle_max_velocity = self.cfg.max_velocity_cm_s

    def step(self):
        self.generate_control_joint_qd(self.state_0)
        self.simulate()
        self.sim_time += self.frame_dt
        self.frame_count += 1

    def simulate(self):
        self._apply_xpbd_profile()

        for _ in range(self.sim_substeps):
            self.joint_q_cpu += self.target_joint_qd_cpu * self.sim_dt
            self.state_0.joint_q.assign(self.joint_q_cpu)
            eval_fk(self.model, self.state_0.joint_q, self.model.joint_qd, self.state_0)

            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)

            if self.model.particle_count > 1 and self.model.particle_grid is not None:
                # HashGrid 的搜索半径必须 > 0
                if float(self.model.particle_max_radius) <= 0.0:
                    self.model.particle_max_radius = self.cfg.particle_radius

            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)

            # XPBD 平滑后处理：速度阻尼 + 位移限幅 + 再次速度限幅
            if self.model.particle_count > 0:
                wp.launch(
                    damp_and_clamp_particle_qd,
                    dim=self.model.particle_count,
                    inputs=[
                        self.state_1.particle_qd,
                        self.cfg.velocity_damping,
                        self.cfg.max_velocity_cm_s,
                    ],
                )
                wp.launch(
                    clamp_particle_step_dx,
                    dim=self.model.particle_count,
                    inputs=[
                        self.state_0.particle_q,
                        self.state_1.particle_q,
                        self.state_1.particle_qd,
                        self.sim_dt,
                        self.cfg.max_step_dx_cm,
                    ],
                )
                wp.launch(
                    damp_and_clamp_particle_qd,
                    dim=self.model.particle_count,
                    inputs=[
                        self.state_1.particle_qd,
                        self.cfg.velocity_damping,
                        self.cfg.max_velocity_cm_s,
                    ],
                )

            self.state_1.joint_q.assign(self.joint_q_cpu)
            self.state_0, self.state_1 = self.state_1, self.state_0

    # --------------------- rendering ---------------------

    def render(self):
        if self.viewer is None:
            return

        wp.launch(
            scale_positions,
            dim=self.model.particle_count,
            inputs=[self.state_0.particle_q, self.viz_scale],
            outputs=[self.viz_state.particle_q],
        )
        if self.model.body_count > 0:
            wp.launch(
                scale_body_transforms,
                dim=self.model.body_count,
                inputs=[self.state_0.body_q, self.viz_scale],
                outputs=[self.viz_state.body_q],
            )

        self.model.shape_transform = self.viz_shape_transform
        self.model.shape_scale = self.viz_shape_scale

        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.viz_state)
        self.viewer.end_frame()

        self.model.shape_transform = self.sim_shape_transform
        self.model.shape_scale = self.sim_shape_scale


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=3850)
    viewer, args = newton.examples.init(parser)

    example = Example(viewer, args)
    newton.examples.run(example, args)
