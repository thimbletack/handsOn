import numpy as np


class ParticleSystem:
    def __init__(self, num_particles, base_radius, thickness, aspect):
        self.num_particles = num_particles
        self.base_radius = base_radius
        self.thickness = thickness
        self.aspect = aspect

        self.mode = "scatter"
        self.transition = 0.0  # 0 = scatter, 1 = donut

        # =========================
        # INITIAL POSITIONS
        # =========================
        self.positions = (np.random.rand(self.num_particles, 2).astype("f4") * 2 - 1)

        # =========================
        # VELOCITIES (DVD STYLE)
        # =========================
        angle = np.random.rand(self.num_particles) * 2 * np.pi
        speed = 0.35
        self.velocities = np.column_stack((
            np.cos(angle),
            np.sin(angle)
        )) * speed

        # =========================
        # DONUT PARAMETERS
        # =========================
        self.angles = np.random.rand(self.num_particles) * 2 * np.pi
        self.radius_offset = np.random.normal(
            0.0,
            self.thickness * 0.25,
            self.num_particles
        )

    def set_mode(self, mode):
        self.mode = mode

    def update(self, frame_time):
        # =========================
        # ASYMMETRIC TRANSITION
        # =========================
        if self.mode == "donut":
            # Pelan saat masuk donut
            self.transition = min(self.transition + frame_time * 0.7, 1.0)
        else:
            # Cepat saat balik ke scatter
            self.transition = max(self.transition - frame_time * 1.8, 0.0)

        # =========================
        # SCATTER MOTION (DVD STYLE)
        # =========================
        self.positions += self.velocities * frame_time

        for axis in (0, 1):
            over = self.positions[:, axis] > 1.0
            under = self.positions[:, axis] < -1.0

            self.positions[over, axis] = 1.0
            self.positions[under, axis] = -1.0

            self.velocities[over | under, axis] *= -1.0

        # =========================
        # DONUT TARGET
        # =========================
        self.angles += 1.5 * frame_time
        radii = self.base_radius + self.radius_offset

        donut_x = (np.cos(self.angles) * radii) / self.aspect
        donut_y = np.sin(self.angles) * radii

        donut_positions = np.column_stack((donut_x, donut_y))

        # =========================
        # SMOOTH MORPH (EASING)
        # =========================
        t = self.transition
        t = t * t * (3 - 2 * t)  # smoothstep easing

        self.positions = (
            self.positions * (1.0 - t)
            + donut_positions * t
        )

        return self.positions
