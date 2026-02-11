import numpy as np


class SlimeMagnet:
    def __init__(self, num_particles):
        self.num_particles = num_particles

    def update(self, positions, target, frame_time):
        if target is None:
            return positions

        tx = target[0] * 2 - 1
        ty = 1 - target[1] * 2
        target_gl = np.array([tx, ty])

        direction = target_gl - positions
        distance = np.linalg.norm(direction, axis=1, keepdims=True) + 0.001

        force = direction / distance * 1.2

        positions += force * frame_time
        return positions
