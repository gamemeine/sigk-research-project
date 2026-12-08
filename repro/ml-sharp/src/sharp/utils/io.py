"""Contains image IO.

For licensing see accompanying LICENSE file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

from __future__ import annotations

import dataclasses
import io
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any, Protocol

import imageio.v2 as iio
import numpy as np
import pillow_heif
import torch
from PIL import ExifTags, Image, TiffTags

from .vis import METRIC_DEPTH_MAX_CLAMP_METER, colorize_depth

LOGGER = logging.getLogger(__name__)


# NOTE: unused, kept for reference.
Image.MAX_IMAGE_PIXELS = 200000000


def load_rgb(
    path: Path, auto_rotate: bool = True, remove_alpha: bool = True
) -> tuple[np.ndarray, list[bytes] | None, float]:
    """Load an RGB image."""
    LOGGER.debug(f"Loading image {path} ...")

    if path.suffix.lower() in [".heic"]:
        heif_file = pillow_heif.open_heif(path, convert_hdr_to_8bit=True)
        img_pil = heif_file.to_pillow()
    else:
        img_pil = Image.open(path)

    img_exif = extract_exif(img_pil)
    icc_profile = img_pil.info.get("icc_profile", None)

    # Rotate the image.
    if auto_rotate:
        exif_orientation = img_exif.get("Orientation", 1)
        if exif_orientation == 3:
            img_pil = img_pil.transpose(Image.ROTATE_180)
        elif exif_orientation == 6:
            img_pil = img_pil.transpose(Image.ROTATE_270)
        elif exif_orientation == 8:
            img_pil = img_pil.transpose(Image.ROTATE_90)
        elif exif_orientation != 1:
            LOGGER.warning(f"Ignoring image orientation {exif_orientation}.")

    # Extract the focal length.
    f_35mm = img_exif.get("FocalLengthIn35mmFilm", img_exif.get("FocalLenIn35mmFilm", None))
    if f_35mm is None or f_35mm < 1:
        f_35mm = img_exif.get("FocalLength", None)
        if f_35mm is None:
            LOGGER.warn(f"Did not find focallength in exif data of {path} - Setting to 30mm.")
            f_35mm = 30.0
        if f_35mm < 10.0:
            LOGGER.info("Found focal length below 10mm, assuming it's not for 35mm.")
            # This is a very crude approximation.
            f_35mm *= 8.4

    img = np.asarray(img_pil)
    # Convert to RGB if single channel.
    if img.ndim < 3 or img.shape[2] == 1:
        img = np.dstack((img, img, img))

    if remove_alpha:
        img = img[:, :, :3]

    LOGGER.debug(f"\tHxW: {img.shape[0]}x{img.shape[1]}")
    LOGGER.debug(f"\tfocal length @ 35mm film: {f_35mm}mm")
    f_px = convert_focallength(img.shape[1], img.shape[0], f_35mm)
    LOGGER.debug(f"\tfocal length: {f_px:.2f}px")

    return img, icc_profile, f_px


def extract_exif(img_pil: Image.Image) -> dict[str, Any]:
    """Return exif information as a dictionary."""
    # Get full exif description from get_ifd(0x8769):
    # cf https://pillow.readthedocs.io/en/stable/releasenotes/8.2.0.html#image-getexif-exif-and-gps-ifd # noqa
    img_exif = img_pil.getexif().get_ifd(0x8769)
    exif_dict = {ExifTags.TAGS[k]: v for k, v in img_exif.items() if k in ExifTags.TAGS}

    # https://pillow.readthedocs.io/en/stable/_modules/PIL/TiffTags.html# # noqa
    tiff_tags = img_pil.getexif()
    tiff_dict = {TiffTags.TAGS_V2[k].name: v for k, v in tiff_tags.items() if k in TiffTags.TAGS_V2}
    return {**exif_dict, **tiff_dict}


def convert_focallength(width: float, height: float, f_mm: float = 30) -> float:
    """Converts a focal length given in mm to pixels."""
    return f_mm * np.sqrt(width**2.0 + height**2.0) / np.sqrt(36**2 + 24**2)


def save_image(
    image: np.ndarray,
    output_path: Path,
    icc_profile: list[bytes] | None = None,
    jpeg_quality: int = 92,
) -> None:
    """Save image to given path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    extensions_to_format = Image.registered_extensions()
    try:
        format = extensions_to_format[output_path.suffix.lower()]
    except KeyError:
        raise ValueError(f"Unsupported output format {output_path.suffix}.")

    with output_path.open("wb") as file_handle:
        write_image(
            image,
            file_handle,
            format,
            icc_profile=icc_profile,
            jpeg_quality=jpeg_quality,
        )


def write_image(
    image: np.ndarray,
    output_io: IO[bytes],
    format="jpg",
    icc_profile: list[bytes] | None = None,
    jpeg_quality: int = 92,
):
    """Write image to binary stream."""
    pil_config = {}
    if format == "JPEG":
        pil_config["quality"] = jpeg_quality

    image_pil = Image.fromarray(image)

    # Workaround to error [io.UnsupportedOperation: seek].
    if format == "TIFF":
        bytes_io = io.BytesIO()
        image_pil.save(bytes_io, format="TIFF")
        bytes_io.seek(0)
        output_io.write(bytes_io.read())
        return

    image_pil.save(output_io, format, icc_profile=icc_profile, **pil_config)


def get_supported_image_extensions(with_heic: bool = True) -> list[str]:
    """Return supported image extensions."""
    exts = Image.registered_extensions()
    supported_extensions = {ex for ex, f in exts.items() if f in Image.OPEN}
    if with_heic:
        supported_extensions.add(".heic")

    supported_extensions_upper = {ex.upper() for ex in supported_extensions}
    return list(supported_extensions | supported_extensions_upper)


def get_supported_video_extensions() -> list[str]:
    """Return supported video extensions."""
    supported_extensions = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    supported_extensions_upper = {ext.upper() for ext in supported_extensions}
    return list(supported_extensions | supported_extensions_upper)


@dataclasses.dataclass(frozen=True)
class FrameInput:
    """Single video frame with pixel focal length and metadata."""

    image: np.ndarray
    f_px: float
    index: int
    name: str


def _natural_sort_key(text: str) -> list[int | str]:
    """Return a sort key that orders embedded numbers numerically."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def list_sorted_image_paths(input_dir: Path) -> list[Path]:
    """List supported image files in a directory using natural filename order."""
    extensions = {ext.lower() for ext in get_supported_image_extensions()}
    image_paths = [
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    ]
    return sorted(image_paths, key=lambda path: _natural_sort_key(path.name))


def _normalize_rgb_frame(frame: np.ndarray) -> np.ndarray:
    """Ensure a frame array has shape (H, W, 3) with uint8 dtype."""
    arr = np.asarray(frame)
    if arr.ndim < 3 or arr.shape[2] == 1:
        arr = np.dstack((arr, arr, arr))
    elif arr.shape[2] > 3:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def get_video_fps(video_path: Path, default_fps: float = 30.0) -> float:
    """Read FPS metadata from a video file, falling back to default_fps."""
    reader = iio.get_reader(video_path)
    try:
        meta = reader.get_meta_data()
        fps_value = meta.get("fps", default_fps)
        fps = float(fps_value) if fps_value else default_fps
        return fps if fps > 0 else default_fps
    finally:
        reader.close()


def iter_input_frames(
    input_path: Path,
    focal_length_mm: float | None = None,
    focal_length_px: float | None = None,
    start_frame: int = 0,
    max_frames: int | None = None,
) -> Iterator[FrameInput]:
    """Stream frames from a video file or a naturally sorted directory of images."""
    if start_frame < 0:
        raise ValueError(f"start_frame must be >= 0, got {start_frame}.")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be > 0 when provided, got {max_frames}.")

    if input_path.is_dir():
        image_paths = list_sorted_image_paths(input_path)
        end_frame = None if max_frames is None else start_frame + max_frames
        selected_paths = image_paths[start_frame:end_frame]
        for offset, image_path in enumerate(selected_paths):
            image, _, exif_f_px = load_rgb(image_path)
            height, width = image.shape[:2]
            if focal_length_px is not None:
                f_px = float(focal_length_px)
            elif focal_length_mm is not None:
                f_px = float(convert_focallength(width, height, focal_length_mm))
            else:
                f_px = float(exif_f_px)
            yield FrameInput(
                image=image,
                f_px=f_px,
                index=start_frame + offset,
                name=image_path.stem,
            )
        return

    if input_path.is_file():
        supported_video_exts = {ext.lower() for ext in get_supported_video_extensions()}
        if input_path.suffix.lower() not in supported_video_exts:
            raise ValueError(
                f"Unsupported video extension '{input_path.suffix}'. "
                f"Supported extensions: {sorted(supported_video_exts)}"
            )
        reader = iio.get_reader(input_path)
        yielded = 0
        try:
            for idx, raw_frame in enumerate(reader):
                if idx < start_frame:
                    continue
                if max_frames is not None and yielded >= max_frames:
                    break
                frame = _normalize_rgb_frame(raw_frame)
                height, width = frame.shape[:2]
                if focal_length_px is not None:
                    f_px = float(focal_length_px)
                else:
                    f_mm = 30.0 if focal_length_mm is None else focal_length_mm
                    f_px = float(convert_focallength(width, height, f_mm))
                yielded += 1
                yield FrameInput(
                    image=frame,
                    f_px=f_px,
                    index=idx,
                    name=f"frame_{idx:05d}",
                )
        finally:
            reader.close()
        return

    raise FileNotFoundError(f"Input path does not exist: {input_path}")


class OutputWriter(Protocol):
    """Protocol for writing output to disk."""

    def add_frame(self, image: torch.Tensor, depth: torch.Tensor | None = None) -> None:
        """Add a single frame to output."""
        ...

    def close(self) -> None:
        """Finish writing."""
        ...


class VideoWriter(OutputWriter):
    """Output writer for video output."""

    def __init__(self, output_path: Path, fps: float = 30.0, render_depth: bool = True) -> None:
        """Initialize VideoWriter."""
        output_path.parent.mkdir(exist_ok=True, parents=True)
        self.output_path = output_path
        self.image_writer = iio.get_writer(output_path, fps=fps)

        self.max_depth_estimate = None
        self.depth_writer = None
        if render_depth:
            self.depth_writer = iio.get_writer(output_path.with_suffix(".depth.mp4"), fps=fps)

    def add_frame(self, image: torch.Tensor, depth: torch.Tensor | None = None) -> None:
        """Add a single frame to output."""
        image_np = image.detach().cpu().numpy()
        self.image_writer.append_data(image_np)

        if self.depth_writer is not None and depth is not None:
            if self.max_depth_estimate is None:
                self.max_depth_estimate = depth.max().item()

            colored_depth_pt = colorize_depth(
                depth,
                min(self.max_depth_estimate, METRIC_DEPTH_MAX_CLAMP_METER),  # type: ignore[call-overload]
            )
            colored_depth_np = colored_depth_pt.squeeze(0).permute(1, 2, 0).cpu().numpy()
            self.depth_writer.append_data(colored_depth_np)

    def close(self) -> None:
        """Finish writing."""
        self.image_writer.close()
        if self.depth_writer is not None:
            self.depth_writer.close()
