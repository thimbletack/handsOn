import numpy as np


class SlimeJelly:
    def __init__(self, num_particles):
        self.velocities = np.zeros((num_particles, 2))
        self.mass = np.random.uniform(0.8, 1.2, (num_particles, 1))

    def update(self, positions, target, frame_time):
        if target is None:
            return positions

        tx = target[0] * 2 - 1
        ty = 1 - target[1] * 2
        target_gl = np.array([tx, ty])

        direction = target_gl - positions

        # Force beda beda tiap partikel
        spring = direction * 3.0 / self.mass

        # Tambah micro wobble biar tidak rigid
        wobble = (np.random.randn(*positions.shape) * 0.3)

        self.velocities += (spring + wobble) * frame_time
        self.velocities *= 0.92

        positions += self.velocities * frame_time
        return positions
