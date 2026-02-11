import numpy as np


class SlimeBlob:
    def __init__(self, num_particles):
        self.num_particles = num_particles
        self.velocities = np.zeros((num_particles, 2))

    def update(self, positions, target, frame_time):
        if target is None:
            return positions

        # =============================
        # NORMALIZE 0-1 → -1 to 1
        # =============================
        tx = target[0] * 2 - 1
        ty = 1 - target[1] * 2  # IMPORTANT: flip Y

        target_gl = np.array([tx, ty])

        # =============================
        # FORCE TOWARD TARGET
        # =============================
        direction = target_gl - positions
        force = direction * 4.0  # tarik lebih kuat

        self.velocities += force * frame_time
        self.velocities *= 0.88  # viscosity

        positions += self.velocities * frame_time
        return positions
