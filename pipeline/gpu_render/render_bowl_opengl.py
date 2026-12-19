"""Headless OpenGL 3.3 Core renderer for the 3D surround-view bowl.

Key fixes for research/reproducibility:
- Reads LUT dimensions and camera source directory from ``gpu_assets/meta.json``
  instead of hardcoding 1000x1000 and ``data/sample/``.
- Samples LUT and blendMask textures with ``GL_NEAREST`` (camera images stay
  ``GL_LINEAR``) so invalid sentinel UVs never bleed across seams.
- Uses proper non-premultiplied alpha blending and bowl-local overhead lighting,
  with an ``--unlit`` mode for exact photometric comparison against CPU output.
- Benchmarks both real per-frame texture upload (``glTexSubImage2D`` +
  ``glFinish``) and static draw-only throughput so numbers are apples-to-apples.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time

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
    GL_LINEAR,
    GL_NEAREST,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_PACK_ALIGNMENT,
    GL_R32F,
    GL_RED,
    GL_RENDERBUFFER,
    GL_RENDERER,
    GL_RG,
    GL_RG32F,
    GL_RGB,
    GL_RGB32F,
    GL_RGBA,
    GL_RGBA32F,
    GL_RGBA8,
    GL_SRC_ALPHA,
    GL_STATIC_DRAW,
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
    glCheckFramebufferStatus,
    glClear,
    glClearColor,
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

from svm.io import ProjectPaths, load_json, load_obj

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
WINDOW_TITLE = "Open-3D-Surround-View: GPU Renderer"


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
    fmt_map = {
        1: (GL_RED, GL_R32F if is_float else GL_RED),
        2: (GL_RG, GL_RG32F if is_float else GL_RG),
        3: (GL_RGB, GL_RGB32F if is_float else GL_RGB),
        4: (GL_RGBA, GL_RGBA32F if is_float else GL_RGBA),
    }
    input_fmt, internal_fmt = fmt_map[ch]
    dtype = GL_FLOAT if is_float else GL_UNSIGNED_BYTE
    contiguous = np.ascontiguousarray(img_data)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexImage2D(GL_TEXTURE_2D, 0, internal_fmt, width, height, 0, input_fmt, dtype, contiguous)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex_id


def _load_binary_texture(
    filepath: str, shape: tuple[int, int, int], filter_mode: int = GL_NEAREST
) -> int:
    data = np.fromfile(filepath, dtype=np.float32).reshape(shape)
    # Flip vertically from NumPy top-left origin to OpenGL bottom-left origin
    data = np.flipud(data)
    return _create_texture(data, is_float=True, filter_mode=filter_mode)


def _load_camera_rgb(images_dir: str, full_name: str, short_name: str) -> np.ndarray:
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
                return np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    raise FileNotFoundError(f"Could not find camera image for {full_name} in {images_dir}")


def render_gpu_bowl(
    data_dir: str | None = None,
    images_dir: str | None = None,
    num_frames: int = 120,
    unlit: bool = False,
    top_down: bool = False,
    upload_per_frame: bool = True,
    width: int = WINDOW_WIDTH,
    height: int = WINDOW_HEIGHT,
) -> dict:
    paths = ProjectPaths.default(data_dir)
    if not os.path.exists(paths.gpu_meta_json):
        raise FileNotFoundError(
            f"Missing {paths.gpu_meta_json}. Run export_gpu_assets.py first."
        )
    meta = load_json(paths.gpu_meta_json)
    lut_w = int(meta["lut_width"])
    lut_h = int(meta["lut_height"])
    resolved_images_dir = os.path.abspath(images_dir or meta["images_dir"])
    bowl_x_range = meta.get("bowl_x_range", [-5.0, 5.0])
    bowl_y_range = meta.get("bowl_y_range", [-5.0, 5.0])
    bowl_radius = float(meta.get("bowl_max_radius", 4.8))
    gains_rgb = meta.get("camera_gains_rgb", {})

    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
    glfw.window_hint(glfw.COCOA_RETINA_FRAMEBUFFER, glfw.FALSE)
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)

    window = glfw.create_window(width, height, WINDOW_TITLE, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create headless OpenGL 3.3 Core window")

    try:
        glfw.make_context_current(window)
        glfw.swap_interval(0)

        # Render into an explicit offscreen FBO so output resolution is strictly
        # deterministic across headless Linux (Xvfb), Windows, and macOS Retina.
        fb_w, fb_h = int(width), int(height)
        fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, fbo)
        fbo_color = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, fbo_color)
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA8, fb_w, fb_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, None
        )
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glFramebufferTexture2D(
            GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, fbo_color, 0
        )
        fbo_depth = glGenRenderbuffers(1)
        glBindRenderbuffer(GL_RENDERBUFFER, fbo_depth)
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, fb_w, fb_h)
        glFramebufferRenderbuffer(
            GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, fbo_depth
        )
        if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Offscreen framebuffer is incomplete")
        glViewport(0, 0, fb_w, fb_h)

        vendor = glGetString(GL_VENDOR)
        renderer = glGetString(GL_RENDERER)
        version = glGetString(GL_VERSION)
        print("--- OpenGL Hardware Info ---")
        print("Vendor:  ", vendor.decode() if vendor else "unknown")
        print("Renderer:", renderer.decode() if renderer else "unknown")
        print("Version: ", version.decode() if version else "unknown")
        print("----------------------------")

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        shader_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shaders")
        program = _compile_shader_program(
            os.path.join(shader_dir, "svm_bowl.vert"),
            os.path.join(shader_dir, "svm_bowl.frag"),
        )

        vertices, indices = load_obj(paths.bowl_obj_path)
        vao = glGenVertexArrays(1)
        glBindVertexArray(vao)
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

        lut_shape = (lut_h, lut_w, 2)
        tex_lut_front = _load_binary_texture(
            os.path.join(paths.gpu_assets_dir, "lut_Front.bin"), lut_shape, GL_NEAREST
        )
        tex_lut_back = _load_binary_texture(
            os.path.join(paths.gpu_assets_dir, "lut_Back.bin"), lut_shape, GL_NEAREST
        )
        tex_lut_left = _load_binary_texture(
            os.path.join(paths.gpu_assets_dir, "lut_Left.bin"), lut_shape, GL_NEAREST
        )
        tex_lut_right = _load_binary_texture(
            os.path.join(paths.gpu_assets_dir, "lut_Right.bin"), lut_shape, GL_NEAREST
        )
        tex_blend_mask = _load_binary_texture(
            os.path.join(paths.gpu_assets_dir, "blend_mask.bin"),
            (lut_h, lut_w, 4),
            GL_NEAREST,
        )

        cam_imgs = [
            _load_camera_rgb(resolved_images_dir, "Cam_Front", "Front"),
            _load_camera_rgb(resolved_images_dir, "Cam_Back", "Back"),
            _load_camera_rgb(resolved_images_dir, "Cam_Left", "Left"),
            _load_camera_rgb(resolved_images_dir, "Cam_Right", "Right"),
        ]
        cam_tex_ids = [_create_texture(img, is_float=False, filter_mode=GL_LINEAR) for img in cam_imgs]

        glUseProgram(program)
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
            glUniform1i(glGetUniformLocation(program, name), unit)

        glUniform1i(glGetUniformLocation(program, "uEnableLighting"), 0 if unlit else 1)
        for gi, short in enumerate(("Front", "Back", "Left", "Right")):
            g = gains_rgb.get(short, [1.0, 1.0, 1.0])
            glUniform3f(glGetUniformLocation(program, f"uGain[{gi}]"), *[float(v) for v in g])
        model_loc = glGetUniformLocation(program, "model")
        view_loc = glGetUniformLocation(program, "view")
        proj_loc = glGetUniformLocation(program, "projection")

        bindings = [
            (GL_TEXTURE0, cam_tex_ids[0]),
            (GL_TEXTURE1, cam_tex_ids[1]),
            (GL_TEXTURE2, cam_tex_ids[2]),
            (GL_TEXTURE3, cam_tex_ids[3]),
            (GL_TEXTURE4, tex_lut_front),
            (GL_TEXTURE5, tex_lut_back),
            (GL_TEXTURE6, tex_lut_left),
            (GL_TEXTURE7, tex_lut_right),
            (GL_TEXTURE8, tex_blend_mask),
        ]
        for unit, tex_id in bindings:
            glActiveTexture(unit)
            glBindTexture(GL_TEXTURE_2D, tex_id)

        def _draw_one(frame_idx: int, do_upload: bool) -> None:
            if do_upload:
                for unit_idx, (tex_id, img) in enumerate(zip(cam_tex_ids, cam_imgs)):
                    glActiveTexture(GL_TEXTURE0 + unit_idx)
                    glBindTexture(GL_TEXTURE_2D, tex_id)
                    glTexSubImage2D(
                        GL_TEXTURE_2D,
                        0,
                        0,
                        0,
                        img.shape[1],
                        img.shape[0],
                        GL_RGB,
                        GL_UNSIGNED_BYTE,
                        img,
                    )

            glClearColor(0.08, 0.08, 0.1, 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

            if top_down:
                # Align vehicle +X (forward) to screen up and +Y (left) to screen left
                model = glm.rotate(glm.mat4(1.0), glm.radians(90.0), glm.vec3(0.0, 0.0, 1.0))
                # Ortho extents match the bowl texture grid exactly (screen up = +X,
                # screen left = +Y), so the top-down render is pixel-aligned with
                # bowl_texture.png when rendered at the LUT resolution.
                view = glm.translate(glm.mat4(1.0), glm.vec3(0.0, 0.0, -100.0))
                half_x = 0.5 * (bowl_x_range[1] - bowl_x_range[0])
                half_y = 0.5 * (bowl_y_range[1] - bowl_y_range[0])
                projection = glm.ortho(-half_y, half_y, -half_x, half_x, 0.1, 400.0)
            else:
                model = glm.mat4(1.0)
                model = glm.rotate(model, glm.radians(-62.0), glm.vec3(1.0, 0.0, 0.0))
                spin_angle = 30.0 + (frame_idx * 0.25)
                model = glm.rotate(model, glm.radians(spin_angle), glm.vec3(0.0, 0.0, 1.0))
                view = glm.translate(glm.mat4(1.0), glm.vec3(0.0, -0.5, -2.8 * bowl_radius))
                projection = glm.perspective(
                    glm.radians(48.0), fb_w / float(fb_h), 0.1, 10.0 * bowl_radius + 100.0
                )

            glUniformMatrix4fv(model_loc, 1, GL_FALSE, glm.value_ptr(model))
            glUniformMatrix4fv(view_loc, 1, GL_FALSE, glm.value_ptr(view))
            glUniformMatrix4fv(proj_loc, 1, GL_FALSE, glm.value_ptr(projection))
            glBindVertexArray(vao)
            glDrawElements(GL_TRIANGLES, len(indices), GL_UNSIGNED_INT, None)

        # Warm-up frame
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        _draw_one(0, do_upload=upload_per_frame)
        glFinish()

        start = time.perf_counter()
        for i in range(num_frames):
            _draw_one(i, do_upload=upload_per_frame)
        glFinish()
        elapsed = time.perf_counter() - start
        fps = num_frames / max(elapsed, 1e-9)

        mode_label = "upload+draw" if upload_per_frame else "static draw-only"
        print(f"GPU benchmark ({mode_label}): {num_frames} frames in {elapsed:.3f}s ({fps:.2f} FPS)")

        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        data = glReadPixels(0, 0, fb_w, fb_h, GL_RGB, GL_UNSIGNED_BYTE)
        image = np.frombuffer(data, dtype=np.uint8).reshape(fb_h, fb_w, 3)
        image_bgr = cv2.cvtColor(np.flipud(image), cv2.COLOR_RGB2BGR)

        os.makedirs(paths.gpu_debug_dir, exist_ok=True)
        out_name = "gpu_topdown.png" if top_down else "gpu_preview.png"
        out_path = os.path.join(paths.gpu_debug_dir, out_name)
        cv2.imwrite(out_path, image_bgr)
        print(f"Saved GPU render -> {out_path}")

        return {
            "output_path": out_path,
            "fps": fps,
            "elapsed_s": elapsed,
            "frames": num_frames,
            "upload_per_frame": upload_per_frame,
            "renderer": renderer.decode() if renderer else "unknown",
        }
    finally:
        glfw.terminate()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render 3D bowl via OpenGL 3.3 Core shaders.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument("--images-dir", default=None, help="Override camera source images directory")
    parser.add_argument("--frames", type=int, default=120, help="Frames to render for benchmark")
    parser.add_argument("--unlit", action="store_true", help="Disable lighting for exact color match")
    parser.add_argument("--top-down", action="store_true", help="Render orthographic top-down view")
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="Skip per-frame glTexSubImage2D upload (measures draw-only speed)",
    )
    args = parser.parse_args(argv)
    render_gpu_bowl(
        data_dir=args.data_dir,
        images_dir=args.images_dir,
        num_frames=args.frames,
        unlit=args.unlit,
        top_down=args.top_down,
        upload_per_frame=not args.static_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
