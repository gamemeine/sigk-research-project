"""Unit tests for frame-by-frame video synthesis helpers and CLI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from click.testing import CliRunner
from PIL import Image

from sharp.cli.video import (
    _prepare_comparison_frame,
    compute_fixed_view_camera,
    resolve_output_video_path,
    video_cli,
)
from sharp.utils import io
from sharp.utils.gaussians import Gaussians3D
from sharp.utils.gsplat import RenderingOutputs


def _make_dummy_gaussians(num_points: int = 16, z_value: float = 3.0) -> Gaussians3D:
    """Create a small dummy Gaussians3D scene for camera and rendering tests."""
    means = torch.zeros((1, num_points, 3), dtype=torch.float32)
    means[0, :, 2] = z_value
    means[0, :, 0] = torch.linspace(-0.5, 0.5, num_points)
    quats = torch.zeros((1, num_points, 4), dtype=torch.float32)
    quats[0, :, 0] = 1.0
    scales = torch.full((1, num_points, 3), 0.05, dtype=torch.float32)
    colors = torch.full((1, num_points, 3), 0.5, dtype=torch.float32)
    opacities = torch.full((1, num_points), 0.9, dtype=torch.float32)
    return Gaussians3D(
        mean_vectors=means,
        singular_values=scales,
        quaternions=quats,
        colors=colors,
        opacities=opacities,
    )


def test_list_sorted_image_paths_natural_order(tmp_path: Path) -> None:
    """Natural sorting keeps frame_2 before frame_10 and ignores subdirectories."""
    for name in ["frame_10.png", "frame_2.png", "frame_1.png", "notes.txt"]:
        if name.endswith(".png"):
            Image.new("RGB", (16, 12), color=(10, 20, 30)).save(tmp_path / name)
        else:
            (tmp_path / name).write_text("ignore")
    nested = tmp_path / "nested"
    nested.mkdir()
    Image.new("RGB", (16, 12)).save(nested / "frame_0.png")

    paths = io.list_sorted_image_paths(tmp_path)
    assert [p.name for p in paths] == ["frame_1.png", "frame_2.png", "frame_10.png"]


def test_iter_input_frames_directory_slice_and_focal(tmp_path: Path) -> None:
    """Directory streaming yields naturally ordered slices with focal length overrides."""
    for idx in range(5):
        img = np.full((12, 16, 3), idx * 40, dtype=np.uint8)
        Image.fromarray(img).save(tmp_path / f"frame_{idx}.png")

    frames = list(
        io.iter_input_frames(
            tmp_path,
            focal_length_px=500.0,
            start_frame=1,
            max_frames=2,
        )
    )
    assert [f.index for f in frames] == [1, 2]
    assert [f.name for f in frames] == ["frame_1", "frame_2"]
    assert all(f.f_px == 500.0 for f in frames)
    assert frames[0].image.shape == (12, 16, 3)


def test_video_writer_without_depth_closes_cleanly(tmp_path: Path) -> None:
    """VideoWriter works and closes cleanly when render_depth=False."""
    fake_writer = MagicMock()
    with patch("sharp.utils.io.iio.get_writer", return_value=fake_writer):
        writer = io.VideoWriter(tmp_path / "out.mp4", fps=24.0, render_depth=False)
        writer.add_frame(torch.zeros((12, 16, 3), dtype=torch.uint8))
        writer.close()

    fake_writer.append_data.assert_called_once()
    fake_writer.close.assert_called_once()


def test_resolve_output_video_path() -> None:
    """Resolves both explicit video file targets and directory targets."""
    assert resolve_output_video_path(Path("clip.mp4"), Path("out/result.mp4")) == Path(
        "out/result.mp4"
    )
    assert resolve_output_video_path(Path("frames_dir"), Path("out_dir")) == Path(
        "out_dir/frames_dir.mp4"
    )


def test_compute_fixed_view_camera_identity_and_offset() -> None:
    """Zero offset produces identity extrinsics; invalid point-mode Z raises ValueError."""
    gaussians = _make_dummy_gaussians(z_value=3.0)

    cam_zero, focus_depth, eye_pos = compute_fixed_view_camera(
        gaussians,
        resolution_px=(16, 12),
        f_px=20.0,
        offset_xyz=(0.0, 0.0, 0.0),
        lookat_mode="point",
    )
    assert focus_depth == pytest.approx(3.0)
    assert torch.allclose(eye_pos, torch.zeros(3))
    assert torch.allclose(cam_zero.extrinsics, torch.eye(4), atol=1e-5)

    cam_shift, _, eye_shift = compute_fixed_view_camera(
        gaussians,
        resolution_px=(16, 12),
        f_px=20.0,
        offset_xyz=(0.5, 0.0, 0.0),
        relative_offset=True,
        lookat_mode="ahead",
    )
    assert eye_shift[0] > 0.0
    assert torch.allclose(cam_shift.extrinsics[:3, :3], torch.eye(3), atol=1e-5)

    with pytest.raises(ValueError, match="must be smaller than focus depth"):
        compute_fixed_view_camera(
            gaussians,
            resolution_px=(16, 12),
            f_px=20.0,
            offset_xyz=(0.0, 0.0, 3.0),
            lookat_mode="point",
        )


def test_video_cli_end_to_end_mocked(tmp_path: Path) -> None:
    """CLI streams ordered frames through predictor and renderer into output video."""
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for idx in range(3):
        Image.new("RGB", (16, 12), color=(idx * 50, 20, 40)).save(
            frames_dir / f"frame_{idx:03d}.png"
        )

    checkpoint_path = tmp_path / "fake.pt"
    checkpoint_path.write_bytes(b"")
    output_video = tmp_path / "out" / "novel.mp4"

    dummy_gaussians = _make_dummy_gaussians(z_value=3.0)
    fake_predictor = MagicMock()
    fake_predictor.to.return_value = fake_predictor

    fake_renderer = MagicMock()
    fake_renderer.return_value = RenderingOutputs(
        color=torch.full((1, 3, 12, 16), 0.5, dtype=torch.float32),
        depth=torch.full((1, 1, 12, 16), 3.0, dtype=torch.float32),
        alpha=torch.ones((1, 1, 12, 16), dtype=torch.float32),
    )

    fake_writer = MagicMock()
    fake_comp_writer = MagicMock()

    with (
        patch("sharp.cli.video.torch.cuda.is_available", return_value=True),
        patch("sharp.cli.video.torch.load", return_value={}),
        patch("sharp.cli.video.create_predictor", return_value=fake_predictor),
        patch("sharp.cli.video.predict_image", return_value=dummy_gaussians) as mock_predict,
        patch("sharp.cli.video.gsplat.GSplatRenderer", return_value=fake_renderer),
        patch("sharp.cli.video.save_ply_file") as mock_save_ply,
        patch("sharp.utils.io.iio.get_writer", side_effect=[fake_writer, fake_comp_writer]),
    ):
        runner = CliRunner()
        result = runner.invoke(
            video_cli,
            [
                "-i",
                str(frames_dir),
                "-o",
                str(output_video),
                "-c",
                str(checkpoint_path),
                "--offset-x",
                "0.1",
                "--comparison",
                "--save-frames",
                "--save-ply",
            ],
        )

    assert result.exit_code == 0, result.output
    assert mock_predict.call_count == 3
    assert fake_renderer.call_count == 3
    assert mock_save_ply.call_count == 3
    assert fake_writer.append_data.call_count == 3
    assert fake_comp_writer.append_data.call_count == 3
    assert (output_video.parent / "frames" / "frame_002.png").exists()


def test_iter_input_frames_video_file_mocked(tmp_path: Path) -> None:
    """Video file streaming slices start_frame/max_frames and normalizes channels."""
    video_path = tmp_path / "sample.mp4"
    video_path.write_bytes(b"")

    raw_frames = [
        np.full((10, 14, 4), i * 20, dtype=np.uint8) for i in range(4)
    ]
    fake_reader = MagicMock()
    fake_reader.__iter__.return_value = iter(raw_frames)

    with patch("sharp.utils.io.iio.get_reader", return_value=fake_reader):
        frames = list(io.iter_input_frames(video_path, start_frame=1, max_frames=2))

    assert [f.index for f in frames] == [1, 2]
    assert [f.name for f in frames] == ["frame_00001", "frame_00002"]
    assert frames[0].image.shape == (10, 14, 3)
    fake_reader.close.assert_called_once()


def test_prepare_comparison_frame_resizes_mismatched_input() -> None:
    """Comparison helper resizes odd-dimension originals to match even rendered size."""
    orig = np.zeros((11, 15, 3), dtype=np.uint8)
    rendered = np.ones((12, 16, 3), dtype=np.uint8)
    comp = _prepare_comparison_frame(orig, rendered, target_width=16, target_height=12)
    assert comp.shape == (12, 32, 3)
