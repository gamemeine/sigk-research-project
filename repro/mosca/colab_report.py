import argparse
import json
import os
import traceback
import shutil
import sys
from datetime import datetime
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as iio
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MOSCA = ROOT / "external" / "mosca"
sys.path.insert(0, str(ROOT / "repro" / "shape-of-motion"))

from fovvideovdp import score_video, summarize_video_scores


def copy_artifacts(run, output):
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for name in ("photometric_cam.pth", "photometric_s_model_native_add3.pth",
                 "photometric_d_model_native_add3.pth"):
        shutil.copy2(run / name, checkpoints / name)
    for name in ("fit_commandline_args.txt", "fps_eval.txt", "pck5.txt"):
        if (run / name).is_file():
            shutil.copy2(run / name, output / name)


def read_benchmark(dataset, scene, run, output):
    if dataset == "iphone":
        report = run / "tto_dycheck_metrics.xlsx"
        table = pd.read_excel(report)
        overall = table.loc[table["fn"] == "AVE"].iloc[0]
        frames = table.loc[table["fn"] != "AVE"].copy()
        references = MOSCA / "data" / "iphone" / scene / "test_images"
        protocol = "DyCheck / TTO / covisibility mask"
        metrics = ("mpsnr", "mssim", "mlpips")
    else:
        report = run / "tto_test_report" / "nvidia_render_metrics.xlsx"
        table = pd.read_excel(report)
        overall = table.loc[table["time"] == "ave"].iloc[0]
        frames = table.loc[table["time"] != "ave"].copy()
        frames["fn"] = frames["time"].map(lambda time: f"v000_t{int(time):03d}.png")
        references = MOSCA / "eval_utils" / "nvidia_rodynrf_gt" / scene
        protocol = "RoDynRF / TTO / fixed v000"
        metrics = ("psnr", "ssim", "lpips")

    frames = frames.loc[:, ["fn", *metrics]]
    frames.to_csv(output / "per_frame.csv", index=False)
    shutil.copy2(report, output / report.name)
    return frames, overall, references, protocol, metrics


def frame_id(name):
    camera, time = Path(name).stem.split("_")
    return int(camera.removeprefix("v")), int(time.removeprefix("t"))


def metric_value(value):
    number = float(value)
    return number if np.isfinite(number) else str(number)


def write_comparisons(frames, references_dir, renders_dir, output, fps, score_fov):
    scores = []
    videos = []
    resolution = None
    for _, group in groupby(enumerate(frames), key=lambda item: (item[1][0], item[1][1] - item[0])):
        clip = tuple(frame for _, frame in group)
        camera, start, _ = clip[0]
        end = clip[-1][1]
        name = f"cam{camera}_{start:05d}-{end:05d}_comparison.mp4"
        references, renders = [], []
        with iio.get_writer(output / name, fps=fps, codec="libx264", macro_block_size=2) as video:
            for _, _, filename in clip:
                reference = iio.imread(references_dir / filename)[..., :3]
                render = iio.imread(renders_dir / filename)[..., :3]
                if reference.shape != render.shape:
                    raise ValueError(f"Frame size mismatch for {filename}")
                resolution = list(reference.shape[1::-1])
                video.append_data(np.concatenate((reference, render), axis=1))
                if score_fov and len(clip) > 1:
                    references.append(reference)
                    renders.append(render)
        if references:
            try:
                scores.append(score_video(references_dir, clip, references, renders, "standard_fhd", fps=fps))
            except Exception:
                (output / "fovvideovdp_error.log").open("a").write(traceback.format_exc())
                scores.clear()
                score_fov = False
        videos.append((len(clip), name))
    videos = [name for _, name in sorted(videos, key=lambda item: -item[0])]
    return videos, summarize_video_scores(scores) if scores else None, resolution


def collect_benchmark(args):
    frames, overall, references, protocol, metrics = read_benchmark(
        args.dataset, args.scene, args.work_dir, args.output_dir
    )
    if frames.empty or frames["fn"].duplicated().any():
        raise ValueError("The evaluation must contain a nonempty set of unique frames")
    frames["camera"] = frames["fn"].map(lambda name: frame_id(name)[0])
    ordered_frames = sorted((*frame_id(name), name) for name in frames["fn"])
    iphone = args.dataset == "iphone"
    videos, fov, resolution = write_comparisons(
        ordered_frames, references, args.work_dir / "tto_test", args.output_dir,
        fps=30 if iphone else 12, score_fov=iphone and os.environ.get("MOSCA_FOV", "1") == "1",
    )
    if (args.output_dir / "fovvideovdp_error.log").exists():
        fov = None
    camera_scores = {item["camera"]: item["jod"] for item in fov["per_camera"]} if fov else {}
    rows = [
        {"camera": "all", "frames": len(frames), **{key: metric_value(overall[key]) for key in metrics},
         "fovvideovdp_jod": fov["jod"] if fov else None}
    ]
    for camera, group in frames.groupby("camera"):
        rows.append(
            {"camera": int(camera), "frames": len(group),
             **{key: metric_value(group[key].mean()) for key in metrics},
             "fovvideovdp_jod": camera_scores.get(camera)}
        )

    return {"protocol": protocol, "resolution": resolution, "rows": rows, "videos": videos,
            "fovvideovdp": fov}


def collect_demo(run, output):
    videos = ("3D_moving.mp4", "training_moving.mp4")
    for name in videos:
        shutil.copy2(run / "viz" / name, output / name)
    return {"videos": list(videos)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("iphone", "nvidia", "demo"), required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output_dir
    completed_report = destination / "report.json"
    if completed_report.is_file():
        raise FileExistsError(completed_report)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        args.output_dir = Path(temporary)
        copy_artifacts(args.work_dir, args.output_dir)
        shutil.copy2(args.profile, args.output_dir / args.profile.name)
        if args.dataset == "demo":
            results = collect_demo(args.work_dir, args.output_dir)
        else:
            results = collect_benchmark(args)
        report = {"dataset": args.dataset, "scene": args.scene, "profile": args.profile.stem,
                  "run": args.work_dir.name, **results}
        (args.output_dir / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

        if completed_report.is_file():
            raise FileExistsError(completed_report)
        if destination.exists():
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            destination.rename(destination.with_name(f"{destination.name}-partial-{timestamp}"))
        args.output_dir.rename(destination)


if __name__ == "__main__":
    main()
