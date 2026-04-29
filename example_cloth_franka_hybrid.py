#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026
# SPDX-License-Identifier: Apache-2.0

"""
XPBD + VBD Hybrid Cloth Franka Demo

This demo is based on:
- example_cloth_franka.py (VBD cloth + Featherstone robot)
- example_cloth_franka_xpbd.py (XPBD cloth behavior, if available in your tree)

It reuses the original Franka+cloth scene setup and robot controller, while
switching cloth solver per substep according to configurable intervals.

Example:
    python -m newton.examples cloth_franka_hybrid --vbd-interval 2 --xpbd-interval 1
"""

from __future__ import annotations

import argparse

import newton
import newton.examples
from newton.solvers import SolverVBD, SolverXPBD

try:
    # If used inside the newton examples package.
    from .example_cloth_franka import Example as VBDFrankaExample
except ImportError:
    # If executed as a standalone script in the same directory.
    from example_cloth_franka import Example as VBDFrankaExample


class Example(VBDFrankaExample):
    """
    Hybrid cloth solver demo:
    - Robot is still solved by Featherstone (same as the original example).
    - Cloth solver alternates between VBD and XPBD at substep granularity.
    """

    def __init__(self, viewer, args):
        self.vbd_interval = max(0, int(args.vbd_interval))
        self.xpbd_interval = max(0, int(args.xpbd_interval))
        self.start_solver = args.start_solver
        self.print_solver_every = max(0, int(args.print_solver_every))
        self.hybrid_step_counter = 0

        if self.vbd_interval == 0 and self.xpbd_interval == 0:
            raise ValueError("vbd_interval and xpbd_interval cannot both be 0")

        # Build full scene and robot controller from original VBD example.
        # capture() is overridden below, so no static CUDA graph is created.
        super().__init__(viewer, args)

        if self.cloth_solver is None:
            raise RuntimeError("This hybrid demo requires cloth to be enabled")

        # Recreate VBD with configurable iteration count while keeping
        # contact/self-contact settings aligned with the original example.
        self.vbd_solver = SolverVBD(
            self.model,
            iterations=max(1, int(args.vbd_iterations)),
            integrate_with_external_rigid_solver=True,
            particle_self_contact_radius=self.particle_self_contact_radius,
            particle_self_contact_margin=self.particle_self_contact_margin,
            particle_topological_contact_filter_threshold=1,
            particle_rest_shape_contact_exclusion_radius=0.5,
            particle_enable_self_contact=True,
            particle_vertex_contact_buffer_size=16,
            particle_edge_contact_buffer_size=20,
            particle_collision_detection_interval=-1,
            rigid_contact_k_start=self.soft_contact_ke,
        )

        # XPBD cloth solver; shares same model/state and contact pipeline.
        self.xpbd_solver = SolverXPBD(
            self.model,
            iterations=max(1, int(args.xpbd_iterations)),
        )

        # Keep attribute name for compatibility with inherited methods.
        self.cloth_solver = self.vbd_solver

        print(
            "[Hybrid] schedule:",
            self._schedule_description(),
            f"(vbd_iter={args.vbd_iterations}, xpbd_iter={args.xpbd_iterations})",
        )

    def capture(self):
        """
        Disable CUDA graph capture for this demo.

        Solver switching is dynamic across substeps; a single captured graph
        would freeze one branch and break alternation behavior.
        """
        self.graph = None

    def _schedule_description(self) -> str:
        if self.start_solver == "vbd":
            return f"{self.vbd_interval}xVBD -> {self.xpbd_interval}xXPBD (repeat)"
        return f"{self.xpbd_interval}xXPBD -> {self.vbd_interval}xVBD (repeat)"

    def _current_solver_name(self) -> str:
        cycle = self.vbd_interval + self.xpbd_interval
        phase = self.hybrid_step_counter % cycle

        if self.start_solver == "vbd":
            vbd_first = phase < self.vbd_interval
            return "vbd" if vbd_first else "xpbd"

        xpbd_first = phase < self.xpbd_interval
        return "xpbd" if xpbd_first else "vbd"

    def _step_cloth_solver(self):
        solver_name = self._current_solver_name()

        if solver_name == "vbd":
            # Keep VBD collision structures in sync with the latest state.
            # In hybrid mode, XPBD may run in previous substeps of the same frame,
            # so rebuilding only once per frame can leave stale contacts and cause
            # cloth-table contact loss when switching back to VBD.
            self.vbd_solver.rebuild_bvh(self.state_0)
            self.vbd_solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
            )
        else:
            self.xpbd_solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
            )

        if self.print_solver_every > 0 and (self.hybrid_step_counter % self.print_solver_every == 0):
            print(f"[Hybrid] substep={self.hybrid_step_counter:06d}, solver={solver_name}")

        self.hybrid_step_counter += 1

    def simulate(self):
        for _step in range(self.sim_substeps):
            # Robot sim (same as original)
            self.state_0.clear_forces()
            self.state_1.clear_forces()

            self.viewer.apply_forces(self.state_0)

            if self.add_robot:
                particle_count = self.model.particle_count
                self.model.particle_count = 0
                self.model.gravity.assign(self.gravity_zero)

                self.model.shape_contact_pair_count = 0
                self.state_0.joint_qd.assign(self.target_joint_qd)
                self.robot_solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
                self.state_0.particle_f.zero_()

                self.model.particle_count = particle_count
                self.model.gravity.assign(self.gravity_earth)

            # Cloth-body collision update
            self.collision_pipeline.collide(self.state_0, self.contacts)

            # Hybrid alternation: VBD / XPBD
            self._step_cloth_solver()

            self.state_0, self.state_1 = self.state_1, self.state_0
            self.sim_time += self.sim_dt


def add_hybrid_args(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--vbd-interval",
        type=int,
        default=2,
        help="Number of consecutive substeps to run VBD in each cycle",
    )
    parser.add_argument(
        "--xpbd-interval",
        type=int,
        default=1,
        help="Number of consecutive substeps to run XPBD in each cycle",
    )
    parser.add_argument(
        "--start-solver",
        type=str,
        default="vbd",
        choices=["vbd", "xpbd"],
        help="Which solver runs first in each cycle",
    )
    parser.add_argument(
        "--vbd-iterations",
        type=int,
        default=5,
        help="VBD solver iterations",
    )
    parser.add_argument(
        "--xpbd-iterations",
        type=int,
        default=5,
        help="XPBD solver iterations",
    )
    parser.add_argument(
        "--print-solver-every",
        type=int,
        default=0,
        help="Print current solver every N substeps (0 to disable)",
    )


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=3850)
    add_hybrid_args(parser)
    viewer, args = newton.examples.init(parser)

    example = Example(viewer, args)
    newton.examples.run(example, args)
