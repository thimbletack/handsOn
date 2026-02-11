import moderngl
import moderngl_window
import numpy as np
import time

from moderngl_window import WindowConfig
from particles import ParticleSystem
from hand_tracking import HandTracker

#from slime_blob import SlimeBlob
#from slime_magnet import SlimeMagnet
from slime_jelly import SlimeJelly
#from slime_melt import SlimeMelt


class ParticleApp(WindowConfig):
    gl_version = (3, 3)
    title = "HandsOn Gesture Donut + Slime"
    window_size = (1280, 720)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.wnd.vsync = False
        self.ENABLE_GESTURE = True

        # =============================
        # Hand Tracking
        # =============================
        if self.ENABLE_GESTURE:
            self.hand_tracker = HandTracker()

        # =============================
        # Particle System
        # =============================
        self.num_particles = 5000
        self.base_radius = 0.55
        self.thickness = 0.5

        self.particles = ParticleSystem(
            self.num_particles,
            self.base_radius,
            self.thickness,
            self.wnd.aspect_ratio
        )

        # =============================
        # Slime Mode
        # =============================
        #self.slime = SlimeBlob(self.num_particles)
        # self.slime = SlimeMagnet(self.num_particles)
        self.slime = SlimeJelly(self.num_particles)
        #self.slime = SlimeMelt(self.num_particles)

        # =============================
        # Mode State
        # =============================
        self.current_mode = "scatter"
        self.gesture_timer = 0.0
        self.required_hold_time = 0.2

        # =============================
        # FPS Counter
        # =============================
        self.last_fps_print = time.time()

        # =============================
        # GPU Setup
        # =============================
        self.positions = self.particles.positions
        self.vbo = self.ctx.buffer(self.positions.astype("f4").tobytes())

        self.prog = self.ctx.program(
            vertex_shader="""
                #version 330
                in vec2 in_position;
                void main() {
                    gl_Position = vec4(in_position, 0.0, 1.0);
                    gl_PointSize = 3.0;
                }
            """,
            fragment_shader="""
                #version 330
                out vec4 fragColor;
                void main() {
                    float dist = length(gl_PointCoord - vec2(0.5));
                    float alpha = 1.0 - smoothstep(0.3, 0.5, dist);
                    fragColor = vec4(0.9, 0.2, 1.0, alpha);
                }
            """,
        )

        self.vao = self.ctx.vertex_array(
            self.prog,
            [(self.vbo, "2f", "in_position")]
        )

    def on_render(self, time_now, frame_time):
        gesture = self.hand_tracker.get_gesture()
        print("Gesture:", gesture)
        self.ctx.clear(0.0, 0.0, 0.0)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ADDITIVE_BLENDING

        # =============================
        # FPS Monitor
        # =============================
        if frame_time > 0:
            current_time = time.time()
            if current_time - self.last_fps_print > 1.0:
                print(f"FPS: {1.0 / frame_time:.1f}")
                self.last_fps_print = current_time

        gesture = None
        index_pos = None

        if self.ENABLE_GESTURE:
            gesture = self.hand_tracker.get_gesture()
            index_pos = self.hand_tracker.get_index_position()

        # =============================
        # MODE LOGIC
        # =============================
        target_mode = self.current_mode

        if gesture == "open_palm":
            target_mode = "donut"
        elif gesture == "two_finger":
            target_mode = "slime"
        else:
            target_mode = "scatter"

        if target_mode != self.current_mode:
            self.gesture_timer += frame_time
            if self.gesture_timer >= self.required_hold_time:
                self.current_mode = target_mode
                self.particles.set_mode(
                    "donut" if target_mode == "donut" else "scatter"
                )
                self.gesture_timer = 0.0
        else:
            self.gesture_timer = 0.0

        # =============================
        # UPDATE PARTICLES
        # =============================
        if self.current_mode == "slime":
            # Slime sepenuhnya kontrol posisi
            self.positions = self.slime.update(
                self.positions,
                index_pos,
                frame_time
            )
        else:
            # Scatter / Donut pakai particle system
            self.positions = self.particles.update(frame_time)


        self.vbo.write(self.positions.astype("f4").tobytes())
        self.vao.render(mode=moderngl.POINTS)


if __name__ == "__main__":
    moderngl_window.run_window_config(ParticleApp)
