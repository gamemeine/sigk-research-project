#!/usr/bin/env python3
import argparse
import json
import logging
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v3 as iio
import numpy as np
import torch
from imageio.v2 import get_writer
from rich import print as rich_print
from rich.logging import RichHandler
from rich.table import Table

from fovvideovdp import (
    prepare_render,
    read_split,
    render_clips,
    rgb_bytes,
    score_video,
    select_frames,
    summarize_video_scores,
)


logger = logging.getLogger(__name__)


def print_results(result):
    table = Table(title=f"{result['scene']} / {result['split']} / step {result['global_step']}")
    table.add_column("Scope")
    for label in ("Frames", "PSNR ↑ (dB)", "SSIM ↑", "LPIPS ↓", "JOD ↑"):
        table.add_column(label, justify="right")

    video = result["fovvideovdp"]
    psnr = result["psnr_db"]
    table.add_row(
        "Overall",
        str(video["frames"]),
        f"{psnr:.2f}" if isinstance(psnr, float) else psnr,
        f"{result['ssim']:.3f}",
        f"{result['lpips']:.3f}",
        f"{video['jod']:.3f}",
    )
    for camera in video["per_camera"]:
        table.add_row(
            f"Camera {camera['camera']}", str(camera["frames"]), "—", "—", "—",
            f"{camera['jod']:.3f}",
        )
    rich_print(table)


def write_videos(output_dir, references, renders, fps):
    output_dir.mkdir(parents=True, exist_ok=True)
    names = ("gt.mp4", "render.mp4", "comparison.mp4")
    writer_options = {"fps": fps, "codec": "libx264", "macro_block_size": 2}

    with TemporaryDirectory(dir=output_dir) as temp_dir:
        paths = [Path(temp_dir) / name for name in names]
        with (
            get_writer(paths[0], **writer_options) as gt_writer,
            get_writer(paths[1], **writer_options) as render_writer,
            get_writer(paths[2], **writer_options) as comparison_writer,
        ):
            for reference, render in zip(references, renders, strict=True):
                gt_writer.append_data(reference)
                render_writer.append_data(render)
                comparison_writer.append_data(np.concatenate((reference, render), axis=1))
        for path in paths:
            path.replace(output_dir / path.name)

    return {Path(name).stem: str(output_dir / name) for name in names}


def update_image_metrics(metrics, reference, render, frame_name, mask_root, split, has_bg):
    target = torch.from_numpy(reference[..., :3]).to(render) / 255.0
    mask = torch.ones_like(target[..., 0])
    if reference.shape[-1] == 4:
        mask = torch.from_numpy(reference[..., 3]).to(render) / 255.0

    frame_file = f"{frame_name}.png"
    if split == "val":
        covisible = iio.imread(mask_root / "covisible" / "1x" / "val" / frame_file)
        mask *= torch.from_numpy(covisible).to(render) / 255.0
    if not has_bg:
        foreground = iio.imread(mask_root / "track_anything" / "1x" / frame_file)
        mask *= torch.from_numpy(foreground).to(render) / 255.0
    if not mask.any():
        return False

    for metric in metrics.values():
        metric.update(render[None], target[None], mask[None])
    return True


@torch.inference_mode()
def main(args):
    from flow3d.metrics import mLPIPS, mPSNR, mSSIM

    frames = select_frames(read_split(args.data_dir, args.split), args.camera)[:args.frames]
    if not frames:
        raise ValueError(f"No matching {args.split} frames. Check --camera or use --split train.")
    cameras = sorted({frame[0] for frame in frames})
    logger.info(
        "Evaluating %s (%s): %d frames from cameras %s",
        args.data_dir.name, args.split, len(frames), ", ".join(map(str, cameras)),
    )
    logger.info("Loading checkpoint from %s", args.work_dir / "checkpoints" / "last.ckpt")
    model, Ks, w2cs, checkpoint_path, global_step = prepare_render(args, frames)
    results_dir = (
        Path(__file__).resolve().parent / "results" / args.data_dir.name / f"step_{global_step}"
    )
    metrics = {"psnr_db": mPSNR().cuda(), "ssim": mSSIM().cuda(), "lpips": mLPIPS().cuda()}
    mask_root = args.data_dir / "flow3d_preprocessed"
    video_scores = []
    scored_frames = 0
    for clip, pairs in render_clips(args.data_dir, frames, model, Ks, w2cs):
        camera, start, _ = clip[0]
        end = clip[-1][1]
        logger.info("Camera %s: rendering frames %d–%d (%d frames)", camera, start, end, len(clip))
        references, renders = [], []
        for (_, _, frame_name), reference, render in pairs:
            references.append(reference[..., :3].copy())
            renders.append(rgb_bytes(render))
            scored_frames += update_image_metrics(
                metrics, reference, render, frame_name, mask_root, args.split, model.has_bg
            )

        logger.info("Camera %s: scoring FovVideoVDP for frames %d–%d", camera, start, end)
        video_score = score_video(args.data_dir, clip, references, renders, args.display)
        if args.save_video:
            output_dir = results_dir / f"{args.split}_cam{camera}_{start:05d}-{end:05d}"
            video_score["videos"] = write_videos(output_dir, references, renders, video_score["fps"])
        video_scores.append(video_score)

    if scored_frames == 0:
        raise ValueError("No selected frames have pixels inside the evaluation mask.")
    scores = {}
    for name, metric in metrics.items():
        score = metric.compute().item()
        scores[name] = "Infinity" if math.isinf(score) else score

    result = {
        "scene": args.data_dir.name,
        "checkpoint": str(checkpoint_path),
        "global_step": global_step,
        "split": args.split,
        "cameras": cameras,
        "selected_frames": len(frames),
        "scored_frames": scored_frames,
        "mask": "valid_and_covisible" if args.split == "val" else "valid",
        "foreground_only": not model.has_bg,
        "fovvideovdp": summarize_video_scores(video_scores),
        **scores,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    camera_label = "-".join(map(str, cameras))
    result_path = results_dir / f"{args.split}_cam{camera_label}_{len(frames)}frames.json"
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_results(result)
    logger.info("Saved full results to %s", result_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate image quality on a preprocessed iPhone scene.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Preprocessed iPhone scene.")
    parser.add_argument("--work-dir", type=Path, required=True, help="Trained scene directory.")
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument(
        "--camera", type=int, nargs="+", action="extend",
        help="Evaluate these camera IDs. Default: all cameras in the split.",
    )
    parser.add_argument("--frames", type=int, help="Limit evaluation to the first N selected frames.")
    parser.add_argument("--display", default="standard_fhd", help="FovVideoVDP display preset.")
    parser.add_argument("--save-video", action="store_true", help="Save reference, render, and comparison MP4s.")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 2:
        parser.error("--frames must be at least 2")
    logging.basicConfig(format="%(message)s", handlers=[RichHandler(show_path=False)])
    logger.setLevel(logging.INFO)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "external" / "shape-of-motion"))
    main(args)
