import numpy as np


class SlimeMelt:
    def __init__(self, num_particles):
        self.velocities = np.random.randn(num_particles, 2) * 0.3

    def update(self, positions, target, frame_time):
        if target is None:
            return positions

        tx = target[0] * 2 - 1
        ty = 1 - target[1] * 2
        target_gl = np.array([tx, ty])

        direction = target_gl - positions
        distance = np.linalg.norm(direction, axis=1, keepdims=True) + 0.001

        attract = direction / distance * 2.0

        chaos = np.random.randn(*positions.shape) * 0.8

        self.velocities += (attract + chaos) * frame_time
        self.velocities *= 0.88

        positions += self.velocities * frame_time
        return positions
