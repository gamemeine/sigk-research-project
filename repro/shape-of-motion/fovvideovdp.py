#!/usr/bin/env python3
import argparse
import json
import os
import sys
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import yaml


def read_split(data_dir, split):
    return json.loads((data_dir / "splits" / f"{split}.json").read_text())


def select_frames(split, cameras):
    frames = zip(split["camera_ids"], split["time_ids"], split["frame_names"], strict=True)
    if cameras is not None:
        missing = sorted(set(cameras) - set(split["camera_ids"]))
        if missing:
            raise ValueError(f"No frames in the selected split for camera IDs {missing}.")
    return sorted(frame for frame in frames if cameras is None or frame[0] in cameras)


def load_checkpoint(path):
    safe_globals = [np.core.multiarray.scalar, np.dtype]
    safe_globals += [type(np.dtype(kind)) for kind in (np.int32, np.int64, np.float32, np.float64)]
    with torch.serialization.safe_globals(safe_globals):
        return torch.load(path, map_location="cpu", weights_only=True)


def get_validation_cameras(data_dir, train, frame_names, model):
    from flow3d.data.colmap import get_colmap_camera_params
    from flow3d.transforms import solve_procrustes

    colmap_dir = str(data_dir / "flow3d_preprocessed" / "colmap" / "sparse")
    train_Ks, train_w2cs = get_colmap_camera_params(
        colmap_dir, [f"{name}.png" for name in train["frame_names"]]
    )
    train_Ks = torch.from_numpy(train_Ks[:, :3, :3]).to(model.Ks)
    if not torch.allclose(train_Ks, model.Ks, rtol=1e-4, atol=1e-3):
        raise ValueError("Training intrinsics in the checkpoint do not match the dataset's COLMAP cameras.")

    raw_w2cs = torch.from_numpy(train_w2cs).to(model.w2cs)
    raw_centers = torch.linalg.inv(raw_w2cs)[:, :3, 3].contiguous()
    model_centers = torch.linalg.inv(model.w2cs)[:, :3, 3].contiguous()
    (rotation, offset, scale), _ = solve_procrustes(raw_centers, model_centers, rot_type="mat")
    aligned_centers = scale * (raw_centers @ rotation.T + offset)
    center_rmse = (aligned_centers - model_centers).square().sum(-1).mean().sqrt()
    path_radius = (model_centers - model_centers.mean(0)).square().sum(-1).mean().sqrt()
    aligned_rotations = raw_w2cs[:, :3, :3] @ rotation.T
    if not (
        center_rmse < 0.01 * path_radius
        and torch.allclose(aligned_rotations, model.w2cs[:, :3, :3], atol=0.01)
    ):
        raise ValueError("Could not align the dataset's COLMAP cameras to the checkpoint.")

    Ks, w2cs = get_colmap_camera_params(colmap_dir, [f"{name}.png" for name in frame_names])
    c2ws = torch.linalg.inv(torch.from_numpy(w2cs).to(model.w2cs))
    c2ws[:, :3, :3] = rotation @ c2ws[:, :3, :3]
    c2ws[:, :3, 3] = scale * (c2ws[:, :3, 3] @ rotation.T + offset)
    return torch.from_numpy(Ks[:, :3, :3]), torch.linalg.inv(c2ws)


def prepare_render(args, frames):
    from flow3d.scene_model import SceneModel

    train = read_split(args.data_dir, "train")
    _, time_ids, frame_names = zip(*frames, strict=True)
    checkpoint_path = args.work_dir / "checkpoints" / "last.ckpt"
    checkpoint = load_checkpoint(checkpoint_path)
    model = SceneModel.init_from_state_dict(checkpoint["model"]).eval()
    config_path = args.work_dir / "cfg.yaml"
    config = yaml.safe_load(config_path.read_text()) if config_path.is_file() else {}
    model.use_2dgs = config.get("use_2dgs", False)
    if train["time_ids"] != list(range(model.num_frames)):
        raise ValueError("Checkpoint frames do not match the complete training sequence.")
    if min(time_ids) < 0 or max(time_ids) >= model.num_frames:
        raise ValueError("Selected frames fall outside the checkpoint's time range.")

    if args.split == "train":
        Ks = model.Ks[list(time_ids)]
        w2cs = model.w2cs[list(time_ids)]
    else:
        Ks, w2cs = get_validation_cameras(args.data_dir, train, frame_names, model)

    model = model.cuda()
    return model, Ks.to(model.Ks), w2cs.to(model.w2cs), checkpoint_path, checkpoint.get("global_step")


def render_pairs(data_dir, frames, model, Ks, w2cs):
    for frame, K, w2c in zip(frames, Ks, w2cs, strict=True):
        _, time_id, frame_name = frame
        reference = iio.imread(data_dir / "rgb" / "1x" / f"{frame_name}.png")
        height, width = reference.shape[:2]
        render = model.render(time_id, w2c[None], K[None], (width, height))["img"][0]
        yield frame, reference, render


def render_clips(data_dir, frames, model, Ks, w2cs):
    for _, run in groupby(enumerate(frames), key=lambda item: (item[1][0], item[1][1] - item[0])):
        indices, clip = zip(*run, strict=True)
        start, stop = indices[0], indices[-1] + 1
        yield clip, render_pairs(data_dir, clip, model, Ks[start:stop], w2cs[start:stop])


def rgb_bytes(render):
    return render.clamp(0, 1).mul(255).round().byte().cpu().numpy()


def score_video(data_dir, clip, references, renders, display, *, fps=None):
    from pyfvvdp import fvvdp

    if fps is None:
        fps = float(json.loads((data_dir / "extra.json").read_text())["fps"])
    camera_ids, time_ids, _ = zip(*clip, strict=True)
    height, width = references[0].shape[:2]
    metric = fvvdp(display_name=display, color_space="sRGB", device=torch.device(os.environ.get("MOSCA_FOV_DEVICE", "cuda")))
    score, _ = metric.predict(
        np.stack(renders), np.stack(references), dim_order="FHWC", frames_per_second=fps
    )
    return {
        "metric": "FovVideoVDP",
        "version": version("pyfvvdp"),
        "jod": float(score),
        "camera": camera_ids[0],
        "time_ids": [time_ids[0], time_ids[-1]],
        "frames": len(clip),
        "fps": fps,
        "resolution": [width, height],
        "display": display,
        "region": "full_rgb_frame",
    }


def summarize_video_scores(scores):
    def weighted_jod(clips):
        frames = sum(clip["frames"] for clip in clips)
        jod = sum(clip["jod"] * clip["frames"] for clip in clips) / frames
        return {"jod": jod, "frames": frames}

    by_camera = groupby(
        sorted(scores, key=lambda clip: clip["camera"]), key=lambda clip: clip["camera"]
    )
    return {
        **weighted_jod(scores),
        "aggregation": "frame_weighted_mean_of_clip_jod",
        "per_camera": [
            {"camera": camera, **weighted_jod(list(clips))}
            for camera, clips in by_camera
        ],
        "clips": scores,
    }


@torch.inference_mode()
def main(args):
    split = read_split(args.data_dir, args.split)
    frames = select_frames(split, args.camera)[:args.frames]
    if not frames:
        raise ValueError(f"No matching {args.split} frames. Check --camera or use --split train.")
    model, Ks, w2cs, checkpoint_path, global_step = prepare_render(args, frames)

    video_scores = []
    for clip, pairs in render_clips(args.data_dir, frames, model, Ks, w2cs):
        references, renders = [], []
        for _, reference, render in pairs:
            references.append(reference[..., :3].copy())
            renders.append(rgb_bytes(render))
        video_scores.append(score_video(args.data_dir, clip, references, renders, args.display))

    print(json.dumps({
        "scene": args.data_dir.name,
        "checkpoint": str(checkpoint_path),
        "global_step": global_step,
        "split": args.split,
        "selected_frames": len(frames),
        "fovvideovdp": summarize_video_scores(video_scores),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Score all selected iPhone frames with FovVideoVDP on GPU."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Preprocessed iPhone scene.")
    parser.add_argument("--work-dir", type=Path, required=True, help="Trained scene directory.")
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument(
        "--camera", type=int, nargs="+", action="extend",
        help="Evaluate these camera IDs. Default: all cameras in the split.",
    )
    parser.add_argument("--frames", type=int, help="Limit evaluation to the first N selected frames.")
    parser.add_argument("--display", default="standard_fhd")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 2:
        parser.error("--frames must be at least 2")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "external" / "shape-of-motion"))
    main(args)
