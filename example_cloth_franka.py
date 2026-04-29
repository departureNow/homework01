# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import sys
import time

if __package__ is None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom

import newton
import newton.examples
import newton.usd
import newton.utils
from newton import ModelBuilder, eval_fk
from newton.solvers import SolverVBD, SolverXPBD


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


@wp.kernel
def count_particle_self_contacts(
    grid: wp.uint64,
    particle_q: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    max_radius: float,
    cohesion: float,
    self_contact_count: wp.array[int],
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    if i == -1:
        return

    if (particle_flags[i] & int(newton.ParticleFlags.ACTIVE)) == 0:
        return

    x = particle_q[i]
    r_i = particle_radius[i]
    query = wp.hash_grid_query(grid, x, r_i + max_radius + cohesion)
    j = int(0)

    while wp.hash_grid_query_next(query, j):
        if j <= i:
            continue
        if (particle_flags[j] & int(newton.ParticleFlags.ACTIVE)) == 0:
            continue

        d = wp.length(x - particle_q[j])
        err = d - r_i - particle_radius[j]
        if err <= cohesion:
            wp.atomic_add(self_contact_count, 0, 1)


@wp.kernel
def stabilize_particles_near_table(
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    table_pos: wp.vec3,
    table_hx: float,
    table_hy: float,
    table_hz: float,
    min_clearance: float,
    detach_band: float,
    max_up_vz: float,
    max_down_vz: float,
):
    i = wp.tid()
    if (particle_flags[i] & int(newton.ParticleFlags.ACTIVE)) == 0:
        return

    p = particle_q[i]
    v = particle_qd[i]

    if p[0] < table_pos[0] - table_hx or p[0] > table_pos[0] + table_hx:
        return
    if p[1] < table_pos[1] - table_hy or p[1] > table_pos[1] + table_hy:
        return

    top_z = table_pos[2] + table_hz + min_clearance
    dz = p[2] - top_z

    if dz > detach_band:
        return

    pz = p[2]
    if pz < top_z:
        pz = top_z

    vz = v[2]
    if vz > max_up_vz:
        vz = max_up_vz
    if vz < -max_down_vz:
        vz = -max_down_vz

    particle_q[i] = wp.vec3(p[0], p[1], pz)
    particle_qd[i] = wp.vec3(v[0], v[1], vz)


class Example:
    def __init__(self, viewer, args):
        self.add_cloth = True
        self.add_robot = True

        self.sim_substeps = 5
        self.iterations = 10
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.frame_count = 0

        # solver scheduling
        self.solver_mode = getattr(args, "solver_mode", "alternate")
        self.vbd_interval = max(1, int(getattr(args, "vbd_interval", 10)))
        self.xpbd_interval = max(1, int(getattr(args, "xpbd_interval", 10)))
        self.start_solver = getattr(args, "start_solver", "vbd")

        self.current_frame_solver_name = self.start_solver
        self._last_frame_solver_name = None
        self.frames_since_solver_switch = 0
        self.solver_switch_count = 0
        self.vbd_step_count = 0
        self.xpbd_step_count = 0

        # fixes
        self.enable_xpbd_contact_fix = self.solver_mode in ("alternate", "xpbd_only")
        self.enable_vbd_layer_fix = self.solver_mode in ("vbd_only", "alternate")

        self.debug_mode = os.getenv("DEBUG_MODE", "all")
        print(f"[DEBUG MODE] {self.debug_mode}")

        self.enable_data_validation = True
        self.stop_on_validation_error = False

        # runtime guards (cm scale)
        self.max_abs_pos_cm = 1.0e4
        self.max_speed_cm_s = 1200.0
        self.max_delta_pos_cm = 10.0
        self.model_particle_max_velocity_cm_s = 1200.0

        # visualization scale
        self.viz_scale = 0.01

        # contact defaults
        self.cloth_particle_radius = 0.15
        self.cloth_body_contact_margin = 0.15
        self.soft_contact_ke = 8e2
        self.soft_contact_kd = 1e-2
        self.robot_contact_ke = 2e3
        self.robot_contact_kd = 1e-3
        self.robot_contact_mu = 0.2
        self.self_contact_friction = 0.0

        if self.enable_xpbd_contact_fix:
            self.cloth_particle_radius = 0.20
            self.cloth_body_contact_margin = 0.20
            self.soft_contact_ke = 2.0e3
            self.soft_contact_kd = 5.0e-2
            self.self_contact_friction = 0.35
            self.robot_contact_mu = 0.8
            print("[XPBD CONTACT FIX] enabled for modes using XPBD")

        # --- VBD layer fix (1/4 + 2/4)
        self.vbd_self_contact_radius = 0.30
        self.vbd_self_contact_margin = 0.36
        if self.enable_vbd_layer_fix:
            self.cloth_particle_radius = max(self.cloth_particle_radius, 0.22)
            print("[VBD CONTACT FIX] enabled for modes using VBD")

        # cloth elasticity
        self.spring_ke = 1500.0
        self.spring_kd = 0.005
        self.bending_ke = 1.0
        self.bending_kd = 0.05

        self.enable_table_collision = True
        self.scene = ModelBuilder(gravity=-981.0)
        self.viewer = viewer

        # robot
        if self.add_robot:
            franka = ModelBuilder()
            self.create_articulation(franka)
            for i in range(len(franka.body_flags)):
                franka.body_flags[i] = int(newton.BodyFlags.KINEMATIC)
            self.scene.add_world(franka)
            self.bodies_per_world = franka.body_count
            self.dof_q_per_world = franka.joint_coord_count
            self.dof_qd_per_world = franka.joint_dof_count

        # table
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

        # optional table-contact stabilizer (for both VBD/XPBD)
        self.enable_table_contact_hold = True
        self.table_min_clearance_cm = 0.01
        self.table_detach_band_cm = 0.30
        self.table_max_up_vz_cm_s = 3.0
        self.table_max_down_vz_cm_s = 150.0
        self.table_stabilize_contact_low_xpbd = 1800
        self.table_stabilize_contact_high_xpbd = 2200
        self.table_stabilize_contact_low_vbd = 1500
        self.table_stabilize_contact_high_vbd = 1900
        self.table_stabilize_active_xpbd = False
        self.table_stabilize_active_vbd = False
        self.solver_switch_warmup_frames = 3

        # load cloth mesh
        shirt_usd_path = newton.examples.get_asset("unisex_shirt.usd")
        usd_stage = Usd.Stage.Open(shirt_usd_path)
        usd_prim = usd_stage.GetPrimAtPath("/root/shirt")
        shirt_mesh = newton.usd.get_mesh(usd_prim)
        vertices = [wp.vec3(v) for v in shirt_mesh.vertices]

        if self.enable_data_validation:
            self.validate_usd_and_mesh(usd_stage, shirt_mesh.vertices, shirt_mesh.indices, str(shirt_usd_path))

        if self.add_cloth:
            self.scene.add_cloth_mesh(
                vertices=vertices,
                indices=shirt_mesh.indices,
                rot=wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi),
                pos=wp.vec3(0.0, 70.0, 30.0),
                vel=wp.vec3(0.0, 0.0, 0.0),
                density=0.5,
                scale=1.0,
                edge_ke=self.bending_ke,
                edge_kd=self.bending_kd,
                add_springs=True,
                spring_ke=self.spring_ke,
                spring_kd=self.spring_kd,
                particle_radius=self.cloth_particle_radius,
            )
            self.scene.color(include_bending=True)  # required by VBD

        self.scene.add_ground_plane()
        self.model = self.scene.finalize(requires_grad=False)

        if self.enable_data_validation:
            self.validate_model_arrays()

        self.model.set_gravity((0.0, 0.0, -981.0))
        self.model.particle_max_velocity = self.model_particle_max_velocity_cm_s

        # --- VBD layer fix (3/4): force particle contact search radius
        if self.enable_vbd_layer_fix:
            self.model.particle_max_radius = max(float(self.model.particle_max_radius), self.vbd_self_contact_radius)
            self.model.particle_cohesion = 0.0

        # hide table primitive shape render
        if self.table_shape_idx >= 0:
            flags = self.model.shape_flags.numpy()
            flags[self.table_shape_idx] &= ~int(newton.ShapeFlags.VISIBLE)
            self.model.shape_flags = wp.array(flags, dtype=self.model.shape_flags.dtype, device=self.model.device)

        # table viz
        self.table_viz_xform = wp.array(
            [
                wp.transform(
                    (
                        float(self.table_pos_cm[0]) * self.viz_scale,
                        float(self.table_pos_cm[1]) * self.viz_scale,
                        float(self.table_pos_cm[2]) * self.viz_scale,
                    ),
                    wp.quat_identity(),
                )
            ],
            dtype=wp.transform,
        )
        self.table_viz_scale = (
            self.table_hx_cm * self.viz_scale,
            self.table_hy_cm * self.viz_scale,
            self.table_hz_cm * self.viz_scale,
        )
        self.table_viz_color = wp.array([wp.vec3(0.5, 0.5, 0.5)], dtype=wp.vec3)

        # global contact material
        self.model.soft_contact_ke = self.soft_contact_ke
        self.model.soft_contact_kd = self.soft_contact_kd
        self.model.soft_contact_mu = self.self_contact_friction

        shape_ke = self.model.shape_material_ke.numpy()
        shape_kd = self.model.shape_material_kd.numpy()
        shape_mu = self.model.shape_material_mu.numpy()

        shape_ke[...] = self.robot_contact_ke
        shape_kd[...] = self.robot_contact_kd
        shape_mu[...] = self.robot_contact_mu

        if self.table_shape_idx >= 0:
            shape_ke[self.table_shape_idx] = 4.0e3
            shape_kd[self.table_shape_idx] = 8.0e-2
            shape_mu[self.table_shape_idx] = 1.0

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
        self.self_contact_count = wp.zeros(1, dtype=int, device=self.model.device)

        self.joint_q_cpu = self.model.joint_q.numpy().copy()
        self.target_joint_qd_cpu = np.zeros(self.model.joint_dof_count, dtype=np.float32)

        # separate pipelines
        self.vbd_contact_margin = self.cloth_body_contact_margin
        # Keep enough contact envelope in vbd_only to prevent table-contact dropouts.
        if self.solver_mode == "vbd_only":
            self.vbd_contact_margin = max(self.vbd_contact_margin, 0.20)

        self.collision_pipeline_vbd = newton.CollisionPipeline(
            self.model,
            soft_contact_margin=self.vbd_contact_margin,
        )
        self.contacts_vbd = self.collision_pipeline_vbd.contacts()

        self.xpbd_contact_margin = (
            max(self.cloth_body_contact_margin, 0.35)
            if self.enable_xpbd_contact_fix
            else self.cloth_body_contact_margin
        )
        self.collision_pipeline_xpbd = newton.CollisionPipeline(
            self.model,
            soft_contact_margin=self.xpbd_contact_margin,
        )
        self.contacts_xpbd = self.collision_pipeline_xpbd.contacts()

        self.contacts = self.contacts_vbd if self.start_solver == "vbd" else self.contacts_xpbd

        # solvers
        xpbd_iters = self.iterations
        xpbd_soft_contact_relax = 0.9
        if self.enable_xpbd_contact_fix:
            xpbd_iters = max(self.iterations, 14)
            xpbd_soft_contact_relax = 1.0

        self.solver_xpbd = SolverXPBD(
            self.model,
            iterations=xpbd_iters,
            soft_contact_relaxation=xpbd_soft_contact_relax,
            soft_body_relaxation=0.9,
        )
        self.solver_xpbd.debug_nan = True

        self.solver_vbd = SolverVBD(
            self.model,
            iterations=self.iterations,
            integrate_with_external_rigid_solver=False,
            particle_enable_self_contact=True,
            particle_self_contact_radius=self.vbd_self_contact_radius,
            particle_self_contact_margin=self.vbd_self_contact_margin,
            particle_topological_contact_filter_threshold=1,
            particle_rest_shape_contact_exclusion_radius=0.5,
            particle_vertex_contact_buffer_size=64,
            particle_edge_contact_buffer_size=96,
            particle_collision_detection_interval=1,
            rigid_contact_k_start=self.soft_contact_ke,
        )

        if self.model.joint_count > 0:
            self.model.joint_enabled.zero_()
        if self.add_cloth and self.model.edge_count > 0:
            self.model.edge_rest_angle.zero_()

        self.apply_debug_mode()
        if self.debug_mode not in ("springs_only", "bending_only", "no_contacts"):
            self.check_initial_contacts()

        print(
            "[HYBRID] mode=%s start=%s vbd_interval=%d xpbd_interval=%d | margins(vbd=%.3f, xpbd=%.3f)"
            % (
                self.solver_mode,
                self.start_solver,
                self.vbd_interval,
                self.xpbd_interval,
                self.vbd_contact_margin,
                self.xpbd_contact_margin,
            )
        )

        self.set_up_control()

        # viz shape scaling
        self.sim_shape_transform = self.model.shape_transform
        self.sim_shape_scale = self.model.shape_scale

        xform_np = self.model.shape_transform.numpy().copy()
        xform_np[:, :3] *= self.viz_scale
        self.viz_shape_transform = wp.array(xform_np, dtype=wp.transform, device=self.model.device)

        scale_np = self.model.shape_scale.numpy().copy()
        scale_np *= self.viz_scale
        self.viz_shape_scale = wp.array(scale_np, dtype=wp.vec3, device=self.model.device)

        if hasattr(self.viewer, "_shape_instances"):
            for shapes in self.viewer._shape_instances.values():
                xi = shapes.xforms.numpy()
                xi[:, :3] *= self.viz_scale
                shapes.xforms = wp.array(xi, dtype=wp.transform, device=shapes.device)
                sc = shapes.scales.numpy()
                sc *= self.viz_scale
                shapes.scales = wp.array(sc, dtype=wp.vec3, device=shapes.device)

        eval_fk(self.model, self.state_0.joint_q, self.model.joint_qd, self.state_0)
        if self.model.body_count > 0:
            wp.copy(self.state_1.body_q, self.state_0.body_q)

        self.viz_state = self.model.state()
        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(-0.6, 0.6, 1.24), -42.0, -58.0)

        self.print_frame_state()

    # --------------------- validation/debug helpers ---------------------

    def _handle_validation_error(self, msg: str):
        if self.stop_on_validation_error:
            raise RuntimeError(msg)
        print(msg)

    def validate_usd_and_mesh(self, usd_stage, vertices, indices, usd_path: str):
        mpu = float(UsdGeom.GetStageMetersPerUnit(usd_stage))
        if not np.isfinite(mpu) or mpu <= 0.0:
            self._handle_validation_error(f"[VALIDATION] invalid metersPerUnit={mpu} in {usd_path}")
            return
        if abs(mpu - 0.01) > 1e-6:
            print(f"[VALIDATION] warning: metersPerUnit={mpu}, expected 0.01")

        v = np.array([[float(p[0]), float(p[1]), float(p[2])] for p in vertices], dtype=np.float64)
        if v.ndim != 2 or v.shape[1] != 3:
            self._handle_validation_error(f"[VALIDATION] invalid vertex shape {v.shape}")
            return
        if not np.isfinite(v).all():
            self._handle_validation_error("[VALIDATION] vertices contain NaN/Inf")
            return

        tri = np.asarray(indices, dtype=np.int64)
        if tri.ndim == 1:
            if tri.size % 3 != 0:
                self._handle_validation_error("[VALIDATION] index count not divisible by 3")
                return
            tri = tri.reshape(-1, 3)
        elif not (tri.ndim == 2 and tri.shape[1] == 3):
            flat = tri.reshape(-1)
            if flat.size % 3 != 0:
                self._handle_validation_error(f"[VALIDATION] unexpected index shape {tri.shape}")
                return
            tri = flat.reshape(-1, 3)

        n = v.shape[0]
        if tri.min() < 0 or tri.max() >= n:
            self._handle_validation_error(
                f"[VALIDATION] triangle index out of range: min={tri.min()}, max={tri.max()}, n={n}"
            )
            return

        edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=0)
        edges = np.sort(edges, axis=1)
        edges = np.unique(edges, axis=0)

        edge_len = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
        area = 0.5 * np.linalg.norm(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), axis=1)

        print(
            "[VALIDATION] mesh ok | "
            f"verts={n}, tris={tri.shape[0]}, edges={edges.shape[0]}, "
            f"edge[min/med/max]=({edge_len.min():.3e}/{np.median(edge_len):.3e}/{edge_len.max():.3e}) cm, "
            f"area[min/med/max]=({area.min():.3e}/{np.median(area):.3e}/{area.max():.3e}) cm^2"
        )

    def validate_model_arrays(self):
        if self.model.particle_count > 0:
            invm = self.model.particle_inv_mass.numpy()
            print(f"[VALIDATION] inv_mass[min/med/max]=({invm.min():.3e}/{np.median(invm):.3e}/{invm.max():.3e})")
        if self.model.spring_count > 0:
            rest = self.model.spring_rest_length.numpy()
            print(f"[VALIDATION] spring_rest[min/med/max]=({rest.min():.3e}/{np.median(rest):.3e}/{rest.max():.3e})")

    def check_initial_contacts(self):
        self.collision_pipeline_vbd.collide(self.state_0, self.contacts_vbd)
        self.collision_pipeline_xpbd.collide(self.state_0, self.contacts_xpbd)

        vbd_soft = int(self.contacts_vbd.soft_contact_count.numpy()[0])
        vbd_rigid = int(self.contacts_vbd.rigid_contact_count.numpy()[0])
        xpbd_soft = int(self.contacts_xpbd.soft_contact_count.numpy()[0])
        xpbd_rigid = int(self.contacts_xpbd.rigid_contact_count.numpy()[0])

        print(f"[INIT CHECK] VBD contacts: soft={vbd_soft}, rigid={vbd_rigid}")
        print(f"[INIT CHECK] XPBD contacts: soft={xpbd_soft}, rigid={xpbd_rigid}")

        self.contacts = self.contacts_xpbd if self.start_solver == "xpbd" else self.contacts_vbd

    def _set_edge_bending(self, ke: float, kd: float):
        if self.model.edge_count <= 0:
            return
        eb = self.model.edge_bending_properties.numpy()
        eb[:, 0] = ke
        eb[:, 1] = kd
        self.model.edge_bending_properties = wp.array(
            eb, dtype=self.model.edge_bending_properties.dtype, device=self.model.edge_bending_properties.device
        )

    def apply_debug_mode(self):
        mode = self.debug_mode
        if mode == "all":
            print(f"[DEBUG MODE] {mode}")
            return

        if mode == "contacts_only":
            if self.model.spring_count > 0:
                self.model.spring_stiffness.zero_()
                self.model.spring_damping.zero_()
            self._set_edge_bending(0.0, 0.0)
        elif mode == "springs_only":
            self.model.soft_contact_ke = 0.0
            self.model.soft_contact_kd = 0.0
            self.model.soft_contact_mu = 0.0
            self.model.particle_max_radius = 0.0
            self._set_edge_bending(0.0, 0.0)
        elif mode == "bending_only":
            self.model.soft_contact_ke = 0.0
            self.model.soft_contact_kd = 0.0
            self.model.soft_contact_mu = 0.0
            self.model.particle_max_radius = 0.0
            if self.model.spring_count > 0:
                self.model.spring_stiffness.zero_()
                self.model.spring_damping.zero_()
        elif mode == "no_contacts":
            self.model.soft_contact_ke = 0.0
            self.model.soft_contact_kd = 0.0
            self.model.soft_contact_mu = 0.0
            self.model.particle_max_radius = 0.0
        elif mode == "no_springs":
            if self.model.spring_count > 0:
                self.model.spring_stiffness.zero_()
                self.model.spring_damping.zero_()
        elif mode == "no_bending":
            self._set_edge_bending(0.0, 0.0)
        else:
            print(f"[DEBUG MODE] unknown mode={mode}, fallback to all")
            self.debug_mode = "all"
            return

        print(f"[DEBUG MODE] {self.debug_mode}")

    def runtime_blowup_check(self, state, substep: int, stage: str, prev_state=None) -> bool:
        if self.model.particle_count <= 0:
            return False

        q = state.particle_q.numpy()
        qd = state.particle_qd.numpy()
        if (not np.isfinite(q).all()) or (not np.isfinite(qd).all()):
            print(f"[BLOWUP] non-finite at frame={self.frame_count} substep={substep} stage={stage}")
            return True

        q_abs_max = float(np.max(np.abs(q)))
        v_max = float(np.max(np.linalg.norm(qd, axis=1)))

        disp_max = 0.0
        if prev_state is not None:
            q_prev = prev_state.particle_q.numpy()
            if np.isfinite(q_prev).all():
                disp_max = float(np.max(np.linalg.norm(q - q_prev, axis=1)))

        if q_abs_max > self.max_abs_pos_cm or v_max > self.max_speed_cm_s or disp_max > self.max_delta_pos_cm:
            print(
                f"[BLOWUP] frame={self.frame_count} substep={substep} stage={stage} | "
                f"q_abs_max={q_abs_max:.3e} cm, v_max={v_max:.3e} cm/s, disp_max={disp_max:.3e} cm"
            )
            return True
        return False

    def clamp_particle_step(self):
        if self.model.particle_count <= 0:
            return

        q_prev = self.state_0.particle_q.numpy()
        q_new = self.state_1.particle_q.numpy()

        d = q_new - q_prev
        d_norm = np.linalg.norm(d, axis=1)
        scale = np.ones_like(d_norm)
        mask = d_norm > self.max_delta_pos_cm
        scale[mask] = self.max_delta_pos_cm / np.maximum(d_norm[mask], 1e-8)
        q_new = q_prev + d * scale[:, None]

        qd_new = (q_new - q_prev) / self.sim_dt
        v_norm = np.linalg.norm(qd_new, axis=1)
        v_scale = np.ones_like(v_norm)
        vmask = v_norm > self.max_speed_cm_s
        v_scale[vmask] = self.max_speed_cm_s / np.maximum(v_norm[vmask], 1e-8)
        qd_new = qd_new * v_scale[:, None]

        self.state_1.particle_q.assign(q_new.astype(np.float32))
        self.state_1.particle_qd.assign(qd_new.astype(np.float32))

    # --------------------- articulation/control ---------------------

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

        clamp_close = 0.1
        clamp_open = 0.8
        self.robot_key_poses = np.array(
            [
                [4.0, 31.0, -60.0, 32.0, 0.8536, -0.3536, 0.3536, -0.1464, clamp_open],
                [3.0, 31.0, -60.0, 20.0, 0.8536, -0.3536, 0.3536, -0.1464, clamp_open],
                [2.0, 31.0, -60.0, 20.0, 0.8536, -0.3536, 0.3536, -0.1464, clamp_close],
                [3.0, 20.0, -60.0, 30.0, 0.8536, -0.3536, 0.3536, -0.1464, clamp_close],
                [3.0, 5.0, -60.0, 30.0, 0.8536, -0.3536, 0.3536, -0.1464, clamp_open],
            ],
            dtype=np.float32,
        )

        self.targets = self.robot_key_poses[:, 1:]
        self.target = self.targets[0]
        self.robot_key_poses_time = np.cumsum(self.robot_key_poses[:, 0])

        self.endeffector_id = builder.body_count - 3
        self.endeffector_offset = wp.transform([0.0, 0.0, 22.0], wp.quat_identity())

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
            X_wb = body_q[ee_id]
            r_world = wp.transform_vector(X_wb, ee_offset - body_com[ee_id])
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

    def compute_body_jacobian(self, model, joint_q, joint_qd, include_rotation=False):
        joint_q.requires_grad = True
        joint_qd.requires_grad = True

        in_dim = model.joint_dof_count
        out_dim = 6 if include_rotation else 3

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

        for i in range(out_dim):
            tape.backward(grads={self.body_out: self.Jacobian_one_hots[i]})
            wp.copy(self.J_flat[i * in_dim : (i + 1) * in_dim], joint_qd.grad)
            tape.zero()

    def generate_control_joint_qd(self, state_in):
        if self.sim_time >= self.robot_key_poses_time[-1]:
            self.target_joint_qd_cpu[:] = 0.0
            return

        current_interval = np.searchsorted(self.robot_key_poses_time, self.sim_time)
        self.target = self.targets[current_interval]

        ik_start = time.perf_counter()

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

        jac_start = time.perf_counter()
        self.compute_body_jacobian(self.model, state_in.joint_q, state_in.joint_qd, include_rotation=True)
        jac_end = time.perf_counter()

        xfer_start = time.perf_counter()
        J = self.J_flat.numpy().reshape(-1, self.model.joint_dof_count)
        delta_target = self.ee_delta.numpy()[0]
        xfer_end = time.perf_counter()

        up_start = time.perf_counter()
        q = self.joint_q_cpu
        J_inv = np.linalg.pinv(J)
        I = np.eye(J.shape[1], dtype=np.float32)
        N = I - J_inv @ J

        q_des = q.copy()
        q_des[1:] = self.initial_pose[1:]
        delta_q = J_inv @ delta_target + N @ (q_des - q)

        if len(delta_q) >= 2:
            delta_q[-2] = self.target[-1] * 4.0 - q[-2]
            delta_q[-1] = self.target[-1] * 4.0 - q[-1]

        self.target_joint_qd_cpu = delta_q.astype(np.float32)
        up_end = time.perf_counter()

        if hasattr(self, "perf_timers"):
            self.perf_timers["ik_jac"] += (jac_end - jac_start) * 1000.0
            self.perf_timers["ik_xfer"] += (xfer_end - xfer_start) * 1000.0
            self.perf_timers["ik_up"] += (up_end - up_start) * 1000.0
            self.perf_timers["ik"] += (time.perf_counter() - ik_start) * 1000.0

    # --------------------- schedule + stepping ---------------------

    def _pick_solver_name_for_frame(self) -> str:
        if self.solver_mode == "vbd_only":
            return "vbd"
        if self.solver_mode == "xpbd_only":
            return "xpbd"

        cycle = self.vbd_interval + self.xpbd_interval
        idx = self.frame_count % cycle
        if self.start_solver == "vbd":
            return "vbd" if idx < self.vbd_interval else "xpbd"
        return "xpbd" if idx < self.xpbd_interval else "vbd"

    def _run_cloth_solver(self, solver_name: str, active_contacts):
        if solver_name == "vbd":
            if hasattr(self.solver_vbd, "rebuild_bvh"):
                self.solver_vbd.rebuild_bvh(self.state_0)
            t0 = time.perf_counter()
            self.solver_vbd.step(self.state_0, self.state_1, self.control, active_contacts, self.sim_dt)
            t1 = time.perf_counter()
            self.perf_timers["cloth_vbd"] += (t1 - t0) * 1000.0
            self.vbd_step_count += 1
        else:
            t0 = time.perf_counter()
            self.solver_xpbd.step(self.state_0, self.state_1, self.control, active_contacts, self.sim_dt)
            t1 = time.perf_counter()
            self.perf_timers["cloth_xpbd"] += (t1 - t0) * 1000.0
            self.xpbd_step_count += 1

    def _apply_table_contact_stabilizer(self, active_contacts):
        if not (self.enable_table_contact_hold and self.enable_table_collision and self.model.particle_count > 0):
            return

        soft_cnt = int(active_contacts.soft_contact_count.numpy()[0])
        if self.current_frame_solver_name == "vbd":
            low = self.table_stabilize_contact_low_vbd
            high = self.table_stabilize_contact_high_vbd
            active = self.table_stabilize_active_vbd
        else:
            low = self.table_stabilize_contact_low_xpbd
            high = self.table_stabilize_contact_high_xpbd
            active = self.table_stabilize_active_xpbd

        if soft_cnt < low:
            active = True
        elif soft_cnt > high:
            active = False

        if self.current_frame_solver_name == "vbd":
            self.table_stabilize_active_vbd = active
        else:
            self.table_stabilize_active_xpbd = active

        use_stabilizer = active or (self.frames_since_solver_switch < self.solver_switch_warmup_frames)
        if not use_stabilizer:
            return

        wp.launch(
            stabilize_particles_near_table,
            dim=self.model.particle_count,
            inputs=[
                self.state_1.particle_q,
                self.state_1.particle_qd,
                self.model.particle_flags,
                self.table_pos_cm,
                float(self.table_hx_cm),
                float(self.table_hy_cm),
                float(self.table_hz_cm),
                float(self.table_min_clearance_cm),
                float(self.table_detach_band_cm),
                float(self.table_max_up_vz_cm_s),
                float(self.table_max_down_vz_cm_s),
            ],
        )

    def print_frame_state(self):
        print(f"[frame {self.frame_count}] iterations={self.iterations}, dt={self.sim_dt:.6f}")
        if self.model.particle_count:
            q = self.state_0.particle_q.numpy()
            nan_count = int(np.isnan(q[:, :3]).any(axis=1).sum())
            print(f"[frame {self.frame_count}] cloth particles: count={len(q)}, nan_particles={nan_count}")
            print(f"  particle min xyz: ({q[:,0].min():.3f}, {q[:,1].min():.3f}, {q[:,2].min():.3f})")
            print(f"  particle max xyz: ({q[:,0].max():.3f}, {q[:,1].max():.3f}, {q[:,2].max():.3f})")
        else:
            print(f"[frame {self.frame_count}] cloth particles: none")

        soft_contacts = int(self.contacts.soft_contact_count.numpy()[0])
        rigid_contacts = int(self.contacts.rigid_contact_count.numpy()[0])

        self.self_contact_count.zero_()
        if self.model.particle_count > 1 and self.model.particle_grid is not None:
            wp.launch(
                count_particle_self_contacts,
                dim=self.model.particle_count,
                inputs=[
                    self.model.particle_grid.id,
                    self.state_0.particle_q,
                    self.model.particle_radius,
                    self.model.particle_flags,
                    float(self.model.particle_max_radius),
                    float(self.model.particle_cohesion),
                ],
                outputs=[self.self_contact_count],
            )
            self_contact_pairs = int(self.self_contact_count.numpy()[0])
        else:
            self_contact_pairs = 0

        print(f"  cloth self-contact pairs: {self_contact_pairs}")
        print(f"  cloth-rigid soft contacts: {soft_contacts}")
        print(f"  rigid contacts: {rigid_contacts}")

    def step(self):
        self.perf_timers = {
            "frame_start": time.perf_counter(),
            "ik": 0.0,
            "ik_xfer": 0.0,
            "ik_jac": 0.0,
            "ik_up": 0.0,
            "robot": 0.0,
            "collision": 0.0,
            "cloth": 0.0,
            "cloth_vbd": 0.0,
            "cloth_xpbd": 0.0,
            "total": 0.0,
        }

        self.current_frame_solver_name = self._pick_solver_name_for_frame()

        if self._last_frame_solver_name is not None and self.current_frame_solver_name != self._last_frame_solver_name:
            self.solver_switch_count += 1
            self.frames_since_solver_switch = 0
        else:
            self.frames_since_solver_switch += 1
        self._last_frame_solver_name = self.current_frame_solver_name

        self.generate_control_joint_qd(self.state_0)
        self.simulate()
        self.sim_time += self.frame_dt
        self.frame_count += 1

    def simulate(self):
        for substep in range(self.sim_substeps):
            robot_start = time.perf_counter()

            self.joint_q_cpu += self.target_joint_qd_cpu * self.sim_dt
            self.state_0.joint_q.assign(self.joint_q_cpu)
            eval_fk(self.model, self.state_0.joint_q, self.model.joint_qd, self.state_0)

            robot_end = time.perf_counter()
            self.perf_timers["robot"] += (robot_end - robot_start) * 1000.0

            col_start = time.perf_counter()
            if self.current_frame_solver_name == "xpbd":
                self.collision_pipeline_xpbd.collide(self.state_0, self.contacts_xpbd)
                active_contacts = self.contacts_xpbd
            else:
                self.collision_pipeline_vbd.collide(self.state_0, self.contacts_vbd)
                active_contacts = self.contacts_vbd
            col_end = time.perf_counter()
            self.perf_timers["collision"] += (col_end - col_start) * 1000.0

            self.contacts = active_contacts

            if self.debug_mode in ("springs_only", "bending_only", "no_contacts"):
                active_contacts.soft_contact_count.zero_()
                active_contacts.rigid_contact_count.zero_()

            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)

            if self.enable_data_validation and self.runtime_blowup_check(self.state_0, substep, "pre_solver", None):
                raise RuntimeError("Runtime blowup before solver.step")

            if self.model.particle_count > 1 and self.model.particle_grid is not None:
                if float(self.model.particle_max_radius) <= 0.0:
                    self.model.particle_max_radius = self.cloth_particle_radius

            cloth_start = time.perf_counter()
            self._run_cloth_solver(self.current_frame_solver_name, active_contacts)
            cloth_end = time.perf_counter()
            self.perf_timers["cloth"] += (cloth_end - cloth_start) * 1000.0

            self._apply_table_contact_stabilizer(active_contacts)

            self.clamp_particle_step()

            if self.enable_data_validation and self.runtime_blowup_check(
                self.state_1, substep, "post_solver", self.state_0
            ):
                raise RuntimeError("Runtime blowup after solver.step")

            self.state_1.joint_q.assign(self.joint_q_cpu)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _print_perf_stats(self):
        total = self.perf_timers["total"]
        fps = 1000.0 / total if total > 0.0 else 0.0

        mode_desc = self.solver_mode
        if self.solver_mode == "alternate":
            mode_desc = f"alternate(start={self.start_solver},vbd={self.vbd_interval}f,xpbd={self.xpbd_interval}f)"

        print(
            f"[Perf] frame={self.frame_count} fps={fps:.1f} mode={mode_desc} active={self.current_frame_solver_name} | "
            f"IK={self.perf_timers['ik']:.1f}ms "
            f"Robot={self.perf_timers['robot']:.1f}ms "
            f"Collision={self.perf_timers['collision']:.1f}ms "
            f"Cloth={self.perf_timers['cloth']:.1f}ms(vbd={self.perf_timers['cloth_vbd']:.1f},xpbd={self.perf_timers['cloth_xpbd']:.1f}) "
            f"Switch={self.solver_switch_count} Steps[vbd={self.vbd_step_count},xpbd={self.xpbd_step_count}] "
            f"Total={total:.1f}ms"
        )

    def render(self):
        if self.viewer is None:
            return

        self.print_frame_state()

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
        self.viewer.log_shapes(
            "/table",
            newton.GeoType.BOX,
            self.table_viz_scale,
            self.table_viz_xform,
            self.table_viz_color,
        )
        self.viewer.end_frame()

        self.model.shape_transform = self.sim_shape_transform
        self.model.shape_scale = self.sim_shape_scale

        self.perf_timers["total"] = (time.perf_counter() - self.perf_timers["frame_start"]) * 1000.0
        self._print_perf_stats()

    def test_final(self):
        p_lower = wp.vec3(-36.0, -95.0, -5.0)
        p_upper = wp.vec3(36.0, 5.0, 56.0)
        newton.examples.test_particle_state(
            self.state_0,
            "particles are within a reasonable volume",
            lambda q, qd: newton.math.vec_inside_limits(q, p_lower, p_upper),
        )
        newton.examples.test_particle_state(
            self.state_0,
            "particle velocities are within a reasonable range",
            lambda q, qd: max(abs(qd)) < 200.0,
        )
        newton.examples.test_body_state(
            self.model,
            self.state_0,
            "body velocities are within a reasonable range",
            lambda q, qd: max(abs(qd)) < 70.0,
        )


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=3850)

    parser.add_argument(
        "--solver-mode",
        type=str,
        choices=["alternate", "xpbd_only", "vbd_only"],
        default="alternate",
        help="cloth solver mode",
    )
    parser.add_argument("--vbd-interval", type=int, default=10, help="alternate mode: consecutive VBD frames")
    parser.add_argument("--xpbd-interval", type=int, default=10, help="alternate mode: consecutive XPBD frames")
    parser.add_argument(
        "--start-solver",
        type=str,
        choices=["vbd", "xpbd"],
        default="vbd",
        help="alternate mode: first solver in cycle",
    )

    viewer, args = newton.examples.init(parser)
    example = Example(viewer, args)
    newton.examples.run(example, args)
