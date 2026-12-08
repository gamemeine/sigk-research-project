"""Contains `sharp video` CLI implementation for frame-by-frame video synthesis.

For licensing see accompanying LICENSE file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import click
import imageio.v2 as iio
import numpy as np
import torch
from PIL import Image

from sharp.models import PredictorParams, create_predictor
from sharp.utils import camera, gsplat, io
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import BackgroundColor, Gaussians3D
from sharp.utils.gaussians import save_ply as save_ply_file

from .predict import DEFAULT_MODEL_URL, predict_image

LOGGER = logging.getLogger(__name__)


def resolve_output_video_path(input_path: Path, output_path: Path) -> Path:
    """Resolve output video file path from a file or directory target."""
    video_extensions = {ext.lower() for ext in io.get_supported_video_extensions()}
    if output_path.suffix.lower() in video_extensions:
        return output_path
    return output_path / f"{input_path.stem}.mp4"


def compute_fixed_view_camera(
    gaussians: Gaussians3D,
    resolution_px: tuple[int, int],
    f_px: float,
    offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    relative_offset: bool = False,
    lookat_mode: camera.LookAtMode = "point",
    focus_depth_m: float | None = None,
) -> tuple[camera.CameraInfo, float, torch.Tensor]:
    """Compute fixed-offset camera parameters for rendering a frame's Gaussians."""
    width, height = resolution_px
    intrinsics = torch.tensor(
        [
            [f_px, 0.0, (width - 1) / 2.0, 0.0],
            [0.0, f_px, (height - 1) / 2.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    camera_model = camera.create_camera_model(
        gaussians,
        intrinsics,
        resolution_px=resolution_px,
        lookat_mode=lookat_mode,
    )

    if focus_depth_m is not None:
        if focus_depth_m <= 0.0:
            raise ValueError(f"focus_depth_m must be > 0, got {focus_depth_m}.")
        resolved_focus_depth = float(focus_depth_m)
    else:
        resolved_focus_depth = float(
            max(camera_model.min_depth_focus, camera_model.depth_quantiles.focus)
        )

    camera_model.lookat_point = (0.0, 0.0, resolved_focus_depth)

    if relative_offset:
        max_offset = camera.compute_max_offset(
            gaussians,
            camera.TrajectoryParams(),
            resolution_px=resolution_px,
            f_px=f_px,
        )
        eye_pos = torch.tensor(
            [
                offset_xyz[0] * float(max_offset[0]),
                offset_xyz[1] * float(max_offset[1]),
                offset_xyz[2] * float(max_offset[2]),
            ],
            dtype=torch.float32,
        )
    else:
        eye_pos = torch.tensor(offset_xyz, dtype=torch.float32)

    if lookat_mode == "point" and float(eye_pos[2]) >= resolved_focus_depth - 1e-3:
        raise ValueError(
            f"Camera Z offset ({float(eye_pos[2]):.3f}m) must be smaller than focus depth "
            f"({resolved_focus_depth:.3f}m) when lookat_mode='point'. "
            "Use --lookat-mode ahead, increase --focus-depth, or reduce --offset-z."
        )

    camera_info = camera_model.compute(eye_pos)
    return camera_info, resolved_focus_depth, eye_pos


def _prepare_comparison_frame(
    original_rgb: np.ndarray,
    rendered_rgb: np.ndarray,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    """Concatenate original and rendered RGB frames side by side."""
    if original_rgb.shape[1] != target_width or original_rgb.shape[0] != target_height:
        original_resized = np.asarray(
            Image.fromarray(original_rgb).resize(
                (target_width, target_height), Image.Resampling.BILINEAR
            )
        )
    else:
        original_resized = original_rgb
    return np.concatenate((original_resized, rendered_rgb), axis=1)


@click.command()
@click.option(
    "-i",
    "--input-path",
    type=click.Path(path_type=Path, exists=True),
    help="Path to an input video file or a directory of ordered frame images.",
    required=True,
)
@click.option(
    "-o",
    "--output-path",
    type=click.Path(path_type=Path),
    help="Output video path (.mp4) or output directory.",
    required=True,
)
@click.option(
    "-c",
    "--checkpoint-path",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Path to the .pt checkpoint. If omitted, downloads the default model.",
    required=False,
)
@click.option(
    "--offset-x",
    type=float,
    default=0.0,
    show_default=True,
    help="Fixed camera X offset in meters (or scene-relative units with --relative-offset).",
)
@click.option(
    "--offset-y",
    type=float,
    default=0.0,
    show_default=True,
    help="Fixed camera Y offset in meters (or scene-relative units with --relative-offset).",
)
@click.option(
    "--offset-z",
    type=float,
    default=0.0,
    show_default=True,
    help="Fixed camera Z offset in meters (or scene-relative units with --relative-offset).",
)
@click.option(
    "--relative-offset",
    is_flag=True,
    default=False,
    help="Interpret offsets relative to compute_max_offset on the reference frame.",
)
@click.option(
    "--lookat-mode",
    type=click.Choice(["point", "ahead"]),
    default="point",
    show_default=True,
    help="Camera orientation mode: 'point' aims at focus depth, 'ahead' translates only.",
)
@click.option(
    "--focus-depth",
    type=float,
    default=None,
    help="Explicit focus depth in meters for lookat-mode='point'. Defaults to frame-0 quantile.",
)
@click.option(
    "--lock-focus/--no-lock-focus",
    default=True,
    show_default=True,
    help="Lock camera focus depth and relative offset scale to the first frame.",
)
@click.option(
    "--focal-length-mm",
    type=float,
    default=None,
    help="35mm-equivalent focal length in mm (defaults to EXIF for images, else 30mm).",
)
@click.option(
    "--focal-length-px",
    type=float,
    default=None,
    help="Explicit pixel focal length override (takes precedence over --focal-length-mm).",
)
@click.option(
    "--fps",
    type=float,
    default=None,
    help="Output video FPS (defaults to input video FPS, or 30.0 for image folders).",
)
@click.option(
    "--start-frame",
    type=int,
    default=0,
    show_default=True,
    help="Zero-based index of the first frame to process.",
)
@click.option(
    "--max-frames",
    type=int,
    default=None,
    help="Maximum number of frames to process.",
)
@click.option(
    "--background-color",
    type=click.Choice(["black", "white"]),
    default="black",
    show_default=True,
    help="Background color used during Gaussian splat rendering.",
)
@click.option(
    "--save-depth/--no-save-depth",
    default=False,
    show_default=True,
    help="Also write rendered depth video (<output>.depth.mp4).",
)
@click.option(
    "--comparison/--no-comparison",
    "with_comparison",
    default=False,
    show_default=True,
    help="Also write side-by-side comparison video (<output>.comparison.mp4).",
)
@click.option(
    "--save-frames",
    is_flag=True,
    default=False,
    help="Also save individual rendered PNG frames in a 'frames' subdirectory.",
)
@click.option(
    "--save-ply",
    "with_ply",
    is_flag=True,
    default=False,
    help="Also save per-frame .ply Gaussians in a 'ply' subdirectory.",
)
@click.option(
    "--device",
    type=str,
    default="default",
    show_default=True,
    help="Device to run Gaussian prediction on. ['default', 'cpu', 'mps', 'cuda']",
)
@click.option("-v", "--verbose", is_flag=True, help="Activate debug logs.")
def video_cli(
    input_path: Path,
    output_path: Path,
    checkpoint_path: Path | None,
    offset_x: float,
    offset_y: float,
    offset_z: float,
    relative_offset: bool,
    lookat_mode: Literal["point", "ahead"],
    focus_depth: float | None,
    lock_focus: bool,
    focal_length_mm: float | None,
    focal_length_px: float | None,
    fps: float | None,
    start_frame: int,
    max_frames: int | None,
    background_color: BackgroundColor,
    save_depth: bool,
    with_comparison: bool,
    save_frames: bool,
    with_ply: bool,
    device: str,
    verbose: bool,
) -> None:
    """Reproduce a video frame by frame using SHARP 3DGS prediction and fixed-offset rendering."""
    logging_utils.configure(logging.DEBUG if verbose else logging.INFO)

    if not torch.cuda.is_available():
        LOGGER.error("Rendering Gaussians with gsplat requires CUDA.")
        raise click.ClickException("CUDA is required for `sharp video` rendering.")

    if fps is not None and fps <= 0.0:
        raise click.BadParameter("FPS must be positive.", param_hint="--fps")

    if device == "default":
        predict_device = torch.device("cuda")
    else:
        predict_device = torch.device(device)
    render_device = torch.device("cuda")
    LOGGER.info("Using prediction device %s and rendering device %s.", predict_device, render_device)

    resolved_fps = fps
    if resolved_fps is None:
        if input_path.is_file():
            supported_video_exts = {ext.lower() for ext in io.get_supported_video_extensions()}
            if input_path.suffix.lower() not in supported_video_exts:
                raise click.BadParameter(
                    f"Unsupported video extension '{input_path.suffix}'. "
                    f"Supported extensions: {sorted(supported_video_exts)}",
                    param_hint="-i/--input-path",
                )
            resolved_fps = io.get_video_fps(input_path, default_fps=30.0)
        else:
            resolved_fps = 30.0

    video_output_path = resolve_output_video_path(input_path, output_path)
    frames_dir = video_output_path.parent / "frames"
    ply_dir = video_output_path.parent / "ply"

    if checkpoint_path is None:
        LOGGER.info("No checkpoint provided. Downloading default model from %s", DEFAULT_MODEL_URL)
        state_dict = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=True)
    else:
        LOGGER.info("Loading checkpoint from %s", checkpoint_path)
        state_dict = torch.load(checkpoint_path, weights_only=True)

    gaussian_predictor = create_predictor(PredictorParams())
    gaussian_predictor.load_state_dict(state_dict)
    gaussian_predictor.eval()
    gaussian_predictor.to(predict_device)

    renderer = gsplat.GSplatRenderer(color_space="linearRGB", background_color=background_color)
    offset_xyz = (offset_x, offset_y, offset_z)

    video_writer: io.VideoWriter | None = None
    comparison_writer = None
    cached_camera_info: camera.CameraInfo | None = None
    cached_extrinsics_gpu: torch.Tensor | None = None
    cached_intrinsics_gpu: torch.Tensor | None = None
    last_geometry: tuple[int, int, float] | None = None
    processed_count = 0

    try:
        with torch.no_grad():
            for frame in io.iter_input_frames(
                input_path=input_path,
                focal_length_mm=focal_length_mm,
                focal_length_px=focal_length_px,
                start_frame=start_frame,
                max_frames=max_frames,
            ):
                height, width = frame.image.shape[:2]
                LOGGER.info("Processing frame %d (%s, %dx%d).", frame.index, frame.name, width, height)

                gaussians = predict_image(
                    gaussian_predictor,
                    frame.image,
                    frame.f_px,
                    predict_device,
                )

                geometry = (width, height, frame.f_px)
                if cached_camera_info is None or not lock_focus or last_geometry != geometry:
                    cached_camera_info, resolved_focus, eye_pos = compute_fixed_view_camera(
                        gaussians=gaussians,
                        resolution_px=(width, height),
                        f_px=frame.f_px,
                        offset_xyz=offset_xyz,
                        relative_offset=relative_offset,
                        lookat_mode=lookat_mode,
                        focus_depth_m=focus_depth,
                    )
                    cached_extrinsics_gpu = cached_camera_info.extrinsics[None].to(render_device)
                    cached_intrinsics_gpu = cached_camera_info.intrinsics[None].to(render_device)
                    if last_geometry is None:
                        LOGGER.info(
                            "Fixed camera configured: offset=(%.4f, %.4f, %.4f)m, "
                            "lookat_mode=%s, focus_depth=%.3fm, output=%dx%d @ %.2f fps.",
                            float(eye_pos[0]),
                            float(eye_pos[1]),
                            float(eye_pos[2]),
                            lookat_mode,
                            resolved_focus,
                            cached_camera_info.width,
                            cached_camera_info.height,
                            resolved_fps,
                        )
                    last_geometry = geometry

                assert cached_camera_info is not None
                assert cached_extrinsics_gpu is not None
                assert cached_intrinsics_gpu is not None

                if video_writer is None:
                    video_writer = io.VideoWriter(
                        video_output_path,
                        fps=resolved_fps,
                        render_depth=save_depth,
                    )
                    if with_comparison:
                        comparison_path = video_output_path.with_suffix(".comparison.mp4")
                        comparison_writer = iio.get_writer(comparison_path, fps=resolved_fps)
                    if with_ply:
                        ply_dir.mkdir(parents=True, exist_ok=True)

                rendering_output = renderer(
                    gaussians.to(render_device),
                    extrinsics=cached_extrinsics_gpu,
                    intrinsics=cached_intrinsics_gpu,
                    image_width=cached_camera_info.width,
                    image_height=cached_camera_info.height,
                )
                color_u8 = (
                    rendering_output.color[0].clamp(0.0, 1.0).permute(1, 2, 0) * 255.0
                ).to(dtype=torch.uint8)
                depth = rendering_output.depth[0]
                video_writer.add_frame(color_u8, depth)

                if comparison_writer is not None or save_frames:
                    rendered_np = color_u8.detach().cpu().numpy()
                    if comparison_writer is not None:
                        comparison_np = _prepare_comparison_frame(
                            frame.image,
                            rendered_np,
                            cached_camera_info.width,
                            cached_camera_info.height,
                        )
                        comparison_writer.append_data(comparison_np)
                    if save_frames:
                        io.save_image(rendered_np, frames_dir / f"{frame.name}.png")

                if with_ply:
                    save_ply_file(
                        gaussians,
                        frame.f_px,
                        (height, width),
                        ply_dir / f"{frame.name}.ply",
                    )

                processed_count += 1
    finally:
        if video_writer is not None:
            video_writer.close()
        if comparison_writer is not None:
            comparison_writer.close()

    if processed_count == 0:
        LOGGER.warning("No frames were processed from %s.", input_path)
    else:
        LOGGER.info("Finished writing %d frames to %s.", processed_count, video_output_path)
