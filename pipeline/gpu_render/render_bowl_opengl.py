"""Headless OpenGL 3.3 Core renderer for the 3D surround-view bowl.

Production & research capabilities:
- Reads LUT dimensions, float16/float32 dtype, bowl extents, and camera paths
  from ``gpu_assets/meta.json``.
- Samples LUT and blendMask textures with ``GL_NEAREST`` (camera images stay
  ``GL_LINEAR``) so invalid sentinel UVs never bleed across seams.
- Supports double-buffered PBO async texture streaming (``--use-pbo``).
- Supports live per-frame gain updates (``--online-gain``) driving ``uGain[4]``.
- Supports 3D vehicle chassis proxy (``--show-car``) and Ackermann steering
  trajectories (``--steer-deg``).
- Supports production infotainment viewports: ``orbit``, ``chase``,
  ``topdown``, and ``split`` (top-down + 3D chase side by side).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from typing import Dict, Mapping, Optional, Tuple

import cv2
import glfw
import glm
import numpy as np
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_BLEND,
    GL_CLAMP_TO_EDGE,
    GL_COLOR_ATTACHMENT0,
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_ATTACHMENT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_COMPONENT24,
    GL_DEPTH_TEST,
    GL_ELEMENT_ARRAY_BUFFER,
    GL_FALSE,
    GL_FLOAT,
    GL_FRAGMENT_SHADER,
    GL_FRAMEBUFFER,
    GL_FRAMEBUFFER_COMPLETE,
    GL_HALF_FLOAT,
    GL_LINEAR,
    GL_NEAREST,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_PACK_ALIGNMENT,
    GL_PIXEL_UNPACK_BUFFER,
    GL_R16F,
    GL_R32F,
    GL_RED,
    GL_RENDERBUFFER,
    GL_RENDERER,
    GL_RG,
    GL_RG16F,
    GL_RG32F,
    GL_RGB,
    GL_RGB16F,
    GL_RGB32F,
    GL_RGBA,
    GL_RGBA16F,
    GL_RGBA32F,
    GL_RGBA8,
    GL_SRC_ALPHA,
    GL_STATIC_DRAW,
    GL_STREAM_DRAW,
    GL_TEXTURE0,
    GL_TEXTURE1,
    GL_TEXTURE2,
    GL_TEXTURE3,
    GL_TEXTURE4,
    GL_TEXTURE5,
    GL_TEXTURE6,
    GL_TEXTURE7,
    GL_TEXTURE8,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRIANGLES,
    GL_UNPACK_ALIGNMENT,
    GL_UNSIGNED_BYTE,
    GL_UNSIGNED_INT,
    GL_VENDOR,
    GL_VERSION,
    GL_VERTEX_SHADER,
    glActiveTexture,
    glBindBuffer,
    glBindFramebuffer,
    glBindRenderbuffer,
    glBindTexture,
    glBindVertexArray,
    glBlendFunc,
    glBufferData,
    glBufferSubData,
    glCheckFramebufferStatus,
    glClear,
    glClearColor,
    glDeleteBuffers,
    glDeleteVertexArrays,
    glDrawElements,
    glEnable,
    glEnableVertexAttribArray,
    glFinish,
    glFramebufferRenderbuffer,
    glFramebufferTexture2D,
    glGenBuffers,
    glGenFramebuffers,
    glGenRenderbuffers,
    glGenTextures,
    glGenVertexArrays,
    glGetString,
    glGetUniformLocation,
    glPixelStorei,
    glReadPixels,
    glRenderbufferStorage,
    glTexImage2D,
    glTexParameteri,
    glTexSubImage2D,
    glUniform1i,
    glUniform3f,
    glUniformMatrix4fv,
    glUseProgram,
    glVertexAttribPointer,
    glViewport,
)
from OpenGL.GL.shaders import compileProgram, compileShader

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from svm.adas import (
    build_adas_gl_ribbons,
    build_vehicle_proxy_mesh,
    compute_ackermann_trajectories,
)
from svm.io import ProjectPaths, load_json, load_lut, load_obj
from svm.photometric import OnlineGainCompensator

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
WINDOW_TITLE = "Open-3D-Surround-View: GPU Renderer"

CAMERA_SHORT_TO_FULL = (
    ("Front", "Cam_Front"),
    ("Back", "Cam_Back"),
    ("Left", "Cam_Left"),
    ("Right", "Cam_Right"),
)


def _compile_shader_program(vert_path: str, frag_path: str) -> int:
    with open(vert_path, "r", encoding="utf-8") as f:
        vert_src = f.read()
    with open(frag_path, "r", encoding="utf-8") as f:
        frag_src = f.read()
    return compileProgram(
        compileShader(vert_src, GL_VERTEX_SHADER),
        compileShader(frag_src, GL_FRAGMENT_SHADER),
        validate=False,
    )


def _create_texture(
    img_data: np.ndarray, is_float: bool = False, filter_mode: int = GL_LINEAR
) -> int:
    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter_mode)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter_mode)

    height, width = img_data.shape[:2]
    ch = img_data.shape[2] if img_data.ndim == 3 else 1
    is_f16 = is_float and img_data.dtype == np.float16
    if is_f16:
        fmt_map = {
            1: (GL_RED, GL_R16F),
            2: (GL_RG, GL_RG16F),
            3: (GL_RGB, GL_RGB16F),
            4: (GL_RGBA, GL_RGBA16F),
        }
        dtype = GL_HALF_FLOAT
    else:
        fmt_map = {
            1: (GL_RED, GL_R32F if is_float else GL_RED),
            2: (GL_RG, GL_RG32F if is_float else GL_RG),
            3: (GL_RGB, GL_RGB32F if is_float else GL_RGB),
            4: (GL_RGBA, GL_RGBA32F if is_float else GL_RGBA),
        }
        dtype = GL_FLOAT if is_float else GL_UNSIGNED_BYTE
    input_fmt, internal_fmt = fmt_map[ch]
    contiguous = np.ascontiguousarray(img_data)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexImage2D(GL_TEXTURE_2D, 0, internal_fmt, width, height, 0, input_fmt, dtype, contiguous)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex_id


def _load_binary_texture(
    filepath: str,
    shape: tuple[int, int, int],
    filter_mode: int = GL_NEAREST,
    lut_dtype: str = "float32",
) -> int:
    np_dtype = np.float16 if lut_dtype == "float16" else np.float32
    data = np.fromfile(filepath, dtype=np_dtype).reshape(shape)
    data = np.flipud(data)
    return _create_texture(data, is_float=True, filter_mode=filter_mode)


def _load_camera_bgr(images_dir: str, full_name: str, short_name: str) -> np.ndarray:
    candidates = [
        os.path.join(images_dir, f"{full_name}.png"),
        os.path.join(images_dir, f"{full_name}.jpg"),
        os.path.join(images_dir, f"{short_name.lower()}.jpg"),
        os.path.join(images_dir, f"{short_name.lower()}.png"),
    ]
    for path in candidates:
        if os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                return img
    raise FileNotFoundError(f"Could not find camera image for {full_name} in {images_dir}")


def _upload_overlay_buffers(
    verts: np.ndarray, indices: np.ndarray
) -> Tuple[int, int, int, int]:
    vao = glGenVertexArrays(1)
    glBindVertexArray(vao)
    vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)
    ebo = glGenBuffers(1)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
    stride = 9 * 4
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * 4))
    glEnableVertexAttribArray(1)
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(6 * 4))
    glEnableVertexAttribArray(2)
    glBindVertexArray(0)
    return int(vao), int(vbo), int(ebo), int(len(indices))


class GPUBowlSession:
    """Reusable headless OpenGL 3.3 Core surround-view rendering session."""

    def __init__(
        self,
        data_dir: str | None = None,
        images_dir: str | None = None,
        width: int = WINDOW_WIDTH,
        height: int = WINDOW_HEIGHT,
        unlit: bool = False,
        use_pbo: bool = False,
        online_gain: bool = False,
        online_gain_per_channel: bool = False,
        show_car: bool = False,
        topdown_half_extent_m: Optional[float] = None,
    ) -> None:
        self.paths = ProjectPaths.default(data_dir)
        if not os.path.exists(self.paths.gpu_meta_json):
            raise FileNotFoundError(
                f"Missing {self.paths.gpu_meta_json}. Run export_gpu_assets.py first."
            )
        self.meta = load_json(self.paths.gpu_meta_json)
        self.lut_w = int(self.meta["lut_width"])
        self.lut_h = int(self.meta["lut_height"])
        self.lut_dtype = str(self.meta.get("lut_dtype", "float32"))
        self.resolved_images_dir = os.path.abspath(images_dir or self.meta["images_dir"])
        self.bowl_x_range = self.meta.get("bowl_x_range", [-5.0, 5.0])
        self.bowl_y_range = self.meta.get("bowl_y_range", [-5.0, 5.0])
        self.bowl_radius = float(self.meta.get("bowl_max_radius", 4.8))
        self.gains_rgb = self.meta.get("camera_gains_rgb", {})

        self.fb_w = int(width)
        self.fb_h = int(height)
        self.unlit = bool(unlit)
        self.use_pbo = bool(use_pbo)
        self.show_car = bool(show_car)
        self.topdown_half_extent_m = (
            float(topdown_half_extent_m) if topdown_half_extent_m is not None else None
        )

        self.gain_tracker: Optional[OnlineGainCompensator] = None
        if online_gain or online_gain_per_channel:
            luts = {
                full: load_lut(os.path.join(self.paths.bowl_luts_dir, f"lut_bowl_{full}.npz"))
                for _, full in CAMERA_SHORT_TO_FULL
            }
            self.gain_tracker = OnlineGainCompensator(
                luts,
                cameras=[full for _, full in CAMERA_SHORT_TO_FULL],
                per_channel=bool(online_gain_per_channel),
            )

        self._window = None
        self._pbo_ids: list[tuple[int, int]] = []
        self._pbo_toggle = 0
        self._adas_buffers: Optional[Tuple[int, int, int, int]] = None
        self._cached_steer_key: Optional[Tuple[float, bool]] = None

    def __enter__(self) -> "GPUBowlSession":
        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
        glfw.window_hint(glfw.COCOA_RETINA_FRAMEBUFFER, glfw.FALSE)
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)

        self._window = glfw.create_window(self.fb_w, self.fb_h, WINDOW_TITLE, None, None)
        if not self._window:
            glfw.terminate()
            raise RuntimeError("Failed to create headless OpenGL 3.3 Core window")

        glfw.make_context_current(self._window)
        glfw.swap_interval(0)

        fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, fbo)
        fbo_color = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, fbo_color)
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA8, self.fb_w, self.fb_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, None
        )
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glFramebufferTexture2D(
            GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, fbo_color, 0
        )
        fbo_depth = glGenRenderbuffers(1)
        glBindRenderbuffer(GL_RENDERBUFFER, fbo_depth)
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, self.fb_w, self.fb_h)
        glFramebufferRenderbuffer(
            GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, fbo_depth
        )
        if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Offscreen framebuffer is incomplete")
        glViewport(0, 0, self.fb_w, self.fb_h)

        vendor = glGetString(GL_VENDOR)
        renderer = glGetString(GL_RENDERER)
        version = glGetString(GL_VERSION)
        self.renderer_name = renderer.decode() if renderer else "unknown"
        print("--- OpenGL Hardware Info ---")
        print("Vendor:  ", vendor.decode() if vendor else "unknown")
        print("Renderer:", self.renderer_name)
        print("Version: ", version.decode() if version else "unknown")
        print(f"LUT fmt:  {self.lut_dtype} | PBO: {self.use_pbo}")
        print("----------------------------")

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        shader_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shaders")
        self.bowl_prog = _compile_shader_program(
            os.path.join(shader_dir, "svm_bowl.vert"),
            os.path.join(shader_dir, "svm_bowl.frag"),
        )
        self.overlay_prog = _compile_shader_program(
            os.path.join(shader_dir, "overlay.vert"),
            os.path.join(shader_dir, "overlay.frag"),
        )

        vertices, indices = load_obj(self.paths.bowl_obj_path)
        self.bowl_index_count = len(indices)
        self.bowl_vao = glGenVertexArrays(1)
        glBindVertexArray(self.bowl_vao)
        vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
        ebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
        stride = 8 * 4
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(5 * 4))
        glEnableVertexAttribArray(2)
        glBindVertexArray(0)

        self._car_buffers = None
        if self.show_car:
            cv_verts, cv_idx = build_vehicle_proxy_mesh(
                car_length=config.CAR_LENGTH, car_width=config.CAR_WIDTH
            )
            self._car_buffers = _upload_overlay_buffers(cv_verts, cv_idx)

        lut_shape = (self.lut_h, self.lut_w, 2)
        tex_lut_front = _load_binary_texture(
            os.path.join(self.paths.gpu_assets_dir, "lut_Front.bin"), lut_shape, GL_NEAREST, self.lut_dtype
        )
        tex_lut_back = _load_binary_texture(
            os.path.join(self.paths.gpu_assets_dir, "lut_Back.bin"), lut_shape, GL_NEAREST, self.lut_dtype
        )
        tex_lut_left = _load_binary_texture(
            os.path.join(self.paths.gpu_assets_dir, "lut_Left.bin"), lut_shape, GL_NEAREST, self.lut_dtype
        )
        tex_lut_right = _load_binary_texture(
            os.path.join(self.paths.gpu_assets_dir, "lut_Right.bin"), lut_shape, GL_NEAREST, self.lut_dtype
        )
        tex_blend_mask = _load_binary_texture(
            os.path.join(self.paths.gpu_assets_dir, "blend_mask.bin"),
            (self.lut_h, self.lut_w, 4),
            GL_NEAREST,
            self.lut_dtype,
        )

        self.default_bgr_frames = {
            full: _load_camera_bgr(self.resolved_images_dir, full, short)
            for short, full in CAMERA_SHORT_TO_FULL
        }
        cam_rgbs = [
            np.ascontiguousarray(cv2.cvtColor(self.default_bgr_frames[full], cv2.COLOR_BGR2RGB))
            for _, full in CAMERA_SHORT_TO_FULL
        ]
        self.cam_tex_ids = [
            _create_texture(img, is_float=False, filter_mode=GL_LINEAR) for img in cam_rgbs
        ]

        if self.use_pbo:
            for unit_idx, (tex_id, img) in enumerate(zip(self.cam_tex_ids, cam_rgbs)):
                p0, p1 = glGenBuffers(2)
                for pid in (p0, p1):
                    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pid)
                    glBufferData(GL_PIXEL_UNPACK_BUFFER, img.nbytes, img, GL_STREAM_DRAW)
                # Prime texture unpack path once so Metal-OpenGL PBOs are committed before frame 0
                glActiveTexture(GL_TEXTURE0 + unit_idx)
                glBindTexture(GL_TEXTURE_2D, tex_id)
                glTexSubImage2D(
                    GL_TEXTURE_2D, 0, 0, 0, img.shape[1], img.shape[0], GL_RGB, GL_UNSIGNED_BYTE, ctypes.c_void_p(0)
                )
                glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
                self._pbo_ids.append((int(p0), int(p1)))
            glFinish()

        glUseProgram(self.bowl_prog)
        for name, unit in (
            ("textureFront", 0),
            ("textureBack", 1),
            ("textureLeft", 2),
            ("textureRight", 3),
            ("lutFront", 4),
            ("lutBack", 5),
            ("lutLeft", 6),
            ("lutRight", 7),
            ("blendMask", 8),
        ):
            glUniform1i(glGetUniformLocation(self.bowl_prog, name), unit)

        glUniform1i(glGetUniformLocation(self.bowl_prog, "uEnableLighting"), 0 if self.unlit else 1)
        self._gain_locs = [
            glGetUniformLocation(self.bowl_prog, f"uGain[{gi}]") for gi in range(4)
        ]
        for gi, (short, _) in enumerate(CAMERA_SHORT_TO_FULL):
            g = self.gains_rgb.get(short, [1.0, 1.0, 1.0])
            glUniform3f(self._gain_locs[gi], *[float(v) for v in g])

        self._bowl_mvp = (
            glGetUniformLocation(self.bowl_prog, "model"),
            glGetUniformLocation(self.bowl_prog, "view"),
            glGetUniformLocation(self.bowl_prog, "projection"),
        )
        self._ov_mvp = (
            glGetUniformLocation(self.overlay_prog, "model"),
            glGetUniformLocation(self.overlay_prog, "view"),
            glGetUniformLocation(self.overlay_prog, "projection"),
            glGetUniformLocation(self.overlay_prog, "uLit"),
        )

        bindings = [
            (GL_TEXTURE0, self.cam_tex_ids[0]),
            (GL_TEXTURE1, self.cam_tex_ids[1]),
            (GL_TEXTURE2, self.cam_tex_ids[2]),
            (GL_TEXTURE3, self.cam_tex_ids[3]),
            (GL_TEXTURE4, tex_lut_front),
            (GL_TEXTURE5, tex_lut_back),
            (GL_TEXTURE6, tex_lut_left),
            (GL_TEXTURE7, tex_lut_right),
            (GL_TEXTURE8, tex_blend_mask),
        ]
        for unit, tex_id in bindings:
            glActiveTexture(unit)
            glBindTexture(GL_TEXTURE_2D, tex_id)

        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        glfw.terminate()

    def _ensure_adas_mesh(self, steer_deg: float, reverse: bool) -> None:
        key = (round(float(steer_deg), 2), bool(reverse))
        if self._cached_steer_key == key and self._adas_buffers is not None:
            return
        if self._adas_buffers is not None:
            vao, vbo, ebo, _ = self._adas_buffers
            glDeleteVertexArrays(1, [vao])
            glDeleteBuffers(2, [vbo, ebo])
        traj = compute_ackermann_trajectories(
            steering_deg=steer_deg,
            reverse=reverse,
            car_length=config.CAR_LENGTH,
            car_width=config.CAR_WIDTH,
            wheelbase=config.CAR_WHEELBASE,
            track_width=config.CAR_TRACK_WIDTH,
            rear_axle_x=config.CAR_REAR_AXLE_X,
        )
        verts, idx = build_adas_gl_ribbons(traj)
        self._adas_buffers = _upload_overlay_buffers(verts, idx)
        self._cached_steer_key = key

    def _matrices_for_view(
        self, mode: str, frame_idx: int, vp_w: int, vp_h: int
    ) -> Tuple[glm.mat4, glm.mat4, glm.mat4]:
        aspect = vp_w / float(max(vp_h, 1))
        if mode == "topdown":
            model = glm.rotate(glm.mat4(1.0), glm.radians(90.0), glm.vec3(0.0, 0.0, 1.0))
            view = glm.translate(glm.mat4(1.0), glm.vec3(0.0, 0.0, -100.0))
            if self.topdown_half_extent_m is not None:
                half_x = self.topdown_half_extent_m
                half_y = self.topdown_half_extent_m
            else:
                half_x = 0.5 * (self.bowl_x_range[1] - self.bowl_x_range[0])
                half_y = 0.5 * (self.bowl_y_range[1] - self.bowl_y_range[0])
            grid_aspect = half_y / max(half_x, 1e-6)
            if abs(aspect - grid_aspect) > 1e-3:
                if aspect >= grid_aspect:
                    half_y = half_x * aspect
                else:
                    half_x = half_y / max(aspect, 1e-6)
            projection = glm.ortho(-half_y, half_y, -half_x, half_x, 0.1, 400.0)
            return model, view, projection

        if mode == "chase":
            model = glm.mat4(1.0)
            eye = glm.vec3(-0.88 * self.bowl_radius, 0.14 * self.bowl_radius, 0.58 * self.bowl_radius)
            view = glm.lookAt(eye, glm.vec3(-1.1, 0.0, 0.20), glm.vec3(0.0, 0.0, 1.0))
            projection = glm.perspective(
                glm.radians(46.0), aspect, 0.1, 10.0 * self.bowl_radius + 100.0
            )
            return model, view, projection

        # Default "orbit" view
        model = glm.mat4(1.0)
        model = glm.rotate(model, glm.radians(-62.0), glm.vec3(1.0, 0.0, 0.0))
        spin_angle = 30.0 + (frame_idx * 0.25)
        model = glm.rotate(model, glm.radians(spin_angle), glm.vec3(0.0, 0.0, 1.0))
        view = glm.translate(glm.mat4(1.0), glm.vec3(0.0, -0.5, -2.8 * self.bowl_radius))
        projection = glm.perspective(
            glm.radians(48.0), aspect, 0.1, 10.0 * self.bowl_radius + 100.0
        )
        return model, view, projection

    def _draw_pass(
        self,
        mode: str,
        frame_idx: int,
        vp_x: int,
        vp_y: int,
        vp_w: int,
        vp_h: int,
        steer_deg: Optional[float],
    ) -> None:
        glViewport(vp_x, vp_y, vp_w, vp_h)
        model, view, proj = self._matrices_for_view(mode, frame_idx, vp_w, vp_h)

        glUseProgram(self.bowl_prog)
        glUniformMatrix4fv(self._bowl_mvp[0], 1, GL_FALSE, glm.value_ptr(model))
        glUniformMatrix4fv(self._bowl_mvp[1], 1, GL_FALSE, glm.value_ptr(view))
        glUniformMatrix4fv(self._bowl_mvp[2], 1, GL_FALSE, glm.value_ptr(proj))
        glBindVertexArray(self.bowl_vao)
        glDrawElements(GL_TRIANGLES, self.bowl_index_count, GL_UNSIGNED_INT, None)

        if self._car_buffers is not None or steer_deg is not None:
            glUseProgram(self.overlay_prog)
            glUniformMatrix4fv(self._ov_mvp[0], 1, GL_FALSE, glm.value_ptr(model))
            glUniformMatrix4fv(self._ov_mvp[1], 1, GL_FALSE, glm.value_ptr(view))
            glUniformMatrix4fv(self._ov_mvp[2], 1, GL_FALSE, glm.value_ptr(proj))

            if self._car_buffers is not None:
                vao, _, _, count = self._car_buffers
                glUniform1i(self._ov_mvp[3], 1)
                glBindVertexArray(vao)
                glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, None)

            if steer_deg is not None and self._adas_buffers is not None:
                vao, _, _, count = self._adas_buffers
                glUniform1i(self._ov_mvp[3], 0)
                glBindVertexArray(vao)
                glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, None)

    def draw_frame(
        self,
        frame_idx: int = 0,
        bgr_frames: Optional[Mapping[str, np.ndarray]] = None,
        do_upload: bool = True,
        view_mode: str = "orbit",
        steer_deg: Optional[float] = None,
        reverse: bool = True,
    ) -> None:
        src_bgr = bgr_frames if bgr_frames is not None else self.default_bgr_frames

        if self.gain_tracker is not None:
            gains_bgr = self.gain_tracker.update(src_bgr)
            glUseProgram(self.bowl_prog)
            for gi, (_, full) in enumerate(CAMERA_SHORT_TO_FULL):
                g = gains_bgr[full]
                # Convert BGR gain to RGB for shader uGain[i]
                glUniform3f(self._gain_locs[gi], float(g[2]), float(g[1]), float(g[0]))

        if do_upload:
            for unit_idx, (tex_id, (_, full)) in enumerate(zip(self.cam_tex_ids, CAMERA_SHORT_TO_FULL)):
                rgb = np.ascontiguousarray(cv2.cvtColor(src_bgr[full], cv2.COLOR_BGR2RGB))
                glActiveTexture(GL_TEXTURE0 + unit_idx)
                glBindTexture(GL_TEXTURE_2D, tex_id)
                if self.use_pbo:
                    pid = self._pbo_ids[unit_idx][self._pbo_toggle]
                    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pid)
                    glBufferData(GL_PIXEL_UNPACK_BUFFER, rgb.nbytes, rgb, GL_STREAM_DRAW)
                    glTexSubImage2D(
                        GL_TEXTURE_2D, 0, 0, 0, rgb.shape[1], rgb.shape[0], GL_RGB, GL_UNSIGNED_BYTE, ctypes.c_void_p(0)
                    )
                    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
                else:
                    glTexSubImage2D(
                        GL_TEXTURE_2D, 0, 0, 0, rgb.shape[1], rgb.shape[0], GL_RGB, GL_UNSIGNED_BYTE, rgb
                    )
            if self.use_pbo:
                self._pbo_toggle ^= 1

        if steer_deg is not None:
            self._ensure_adas_mesh(steer_deg, reverse)

        glClearColor(0.08, 0.08, 0.1, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        if view_mode == "split":
            left_w = self.fb_w // 2
            right_w = self.fb_w - left_w
            self._draw_pass("topdown", frame_idx, 0, 0, left_w, self.fb_h, steer_deg)
            self._draw_pass("chase", frame_idx, left_w, 0, right_w, self.fb_h, steer_deg)
        else:
            self._draw_pass(view_mode, frame_idx, 0, 0, self.fb_w, self.fb_h, steer_deg)

    def read_bgr(self) -> np.ndarray:
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        data = glReadPixels(0, 0, self.fb_w, self.fb_h, GL_RGB, GL_UNSIGNED_BYTE)
        image = np.frombuffer(data, dtype=np.uint8).reshape(self.fb_h, self.fb_w, 3)
        return cv2.cvtColor(np.flipud(image), cv2.COLOR_RGB2BGR)


def render_gpu_bowl(
    data_dir: str | None = None,
    images_dir: str | None = None,
    num_frames: int = 120,
    unlit: bool = False,
    top_down: bool = False,
    view_mode: Optional[str] = None,
    upload_per_frame: bool = True,
    use_pbo: bool = False,
    online_gain: bool = False,
    online_gain_per_channel: bool = False,
    steer_deg: Optional[float] = None,
    reverse: bool = True,
    show_car: bool = False,
    width: int = WINDOW_WIDTH,
    height: int = WINDOW_HEIGHT,
) -> dict:
    active_view = view_mode or ("topdown" if top_down else "orbit")
    paths = ProjectPaths.default(data_dir)

    with GPUBowlSession(
        data_dir=data_dir,
        images_dir=images_dir,
        width=width,
        height=height,
        unlit=unlit,
        use_pbo=use_pbo,
        online_gain=online_gain,
        online_gain_per_channel=online_gain_per_channel,
        show_car=show_car,
    ) as sess:
        # Warm-up frame
        sess.draw_frame(
            frame_idx=0, do_upload=upload_per_frame, view_mode=active_view,
            steer_deg=steer_deg, reverse=reverse,
        )
        glFinish()

        start = time.perf_counter()
        for i in range(num_frames):
            sess.draw_frame(
                frame_idx=i, do_upload=upload_per_frame, view_mode=active_view,
                steer_deg=steer_deg, reverse=reverse,
            )
        glFinish()
        elapsed = time.perf_counter() - start
        fps = num_frames / max(elapsed, 1e-9)

        mode_label = (
            ("pbo-upload+draw" if use_pbo else "upload+draw")
            if upload_per_frame
            else "static draw-only"
        )
        if online_gain or online_gain_per_channel:
            mode_label += "+online_gain"
        print(f"GPU benchmark ({mode_label}, {active_view}): {num_frames} frames in {elapsed:.3f}s ({fps:.2f} FPS)")

        image_bgr = sess.read_bgr()
        os.makedirs(paths.gpu_debug_dir, exist_ok=True)
        out_name = (
            "gpu_topdown.png"
            if active_view == "topdown"
            else (f"gpu_{active_view}.png" if active_view != "orbit" else "gpu_preview.png")
        )
        out_path = os.path.join(paths.gpu_debug_dir, out_name)
        cv2.imwrite(out_path, image_bgr)
        print(f"Saved GPU render -> {out_path}")

        return {
            "output_path": out_path,
            "fps": fps,
            "elapsed_s": elapsed,
            "frames": num_frames,
            "upload_per_frame": upload_per_frame,
            "use_pbo": use_pbo,
            "lut_dtype": sess.lut_dtype,
            "view_mode": active_view,
            "renderer": sess.renderer_name,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render 3D bowl via OpenGL 3.3 Core shaders.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument("--images-dir", default=None, help="Override camera source images directory")
    parser.add_argument("--frames", type=int, default=120, help="Frames to render for benchmark")
    parser.add_argument("--unlit", action="store_true", help="Disable lighting for exact color match")
    parser.add_argument("--top-down", action="store_true", help="Render orthographic top-down view")
    parser.add_argument(
        "--view-mode",
        choices=("orbit", "chase", "topdown", "split"),
        default=None,
        help="Infotainment camera preset (split = top-down + 3D chase side by side)",
    )
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="Skip per-frame texture upload (measures draw-only speed)",
    )
    parser.add_argument("--use-pbo", action="store_true", help="Use double-buffered PBO DMA upload")
    parser.add_argument("--online-gain", action="store_true", help="Update uGain[4] dynamically per frame")
    parser.add_argument(
        "--online-gain-per-channel",
        action="store_true",
        help="Update per-channel RGB uGain[4] dynamically per frame",
    )
    parser.add_argument("--steer-deg", type=float, default=None, help="Overlay Ackermann trajectory (deg)")
    parser.add_argument("--forward", action="store_true", help="Draw forward trajectory instead of reverse")
    parser.add_argument("--show-car", action="store_true", help="Render 3D sedan proxy mesh inside bowl")
    args = parser.parse_args(argv)
    render_gpu_bowl(
        data_dir=args.data_dir,
        images_dir=args.images_dir,
        num_frames=args.frames,
        unlit=args.unlit,
        top_down=args.top_down,
        view_mode=args.view_mode,
        upload_per_frame=not args.static_only,
        use_pbo=args.use_pbo,
        online_gain=args.online_gain,
        online_gain_per_channel=args.online_gain_per_channel,
        steer_deg=args.steer_deg,
        reverse=not args.forward,
        show_car=args.show_car,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
