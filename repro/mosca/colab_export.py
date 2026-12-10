from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def download_results(output_directory, project_root):
    from google.colab import files

    output_directory = Path(output_directory)
    project_root = Path(project_root)
    mosca = project_root / "external" / "mosca"
    entries = {
        Path("wyniki") / path.relative_to(output_directory): path
        for path in output_directory.rglob("*") if path.is_file() and path.stat().st_size
    }

    final_models = {
        "photometric_cam.pth",
        "photometric_s_model_native_add3.pth",
        "photometric_d_model_native_add3.pth",
    }
    run_patterns = (
        "*.log", "*.mp4", "*.xlsx", "photometric_*.pth", "bundle/bundle*.pth",
        "mosca/mosca.pth", "viz/*.mp4", "tto_test/*.png", "tto_test_report/*.xlsx",
        "tto_test_report/*.txt", "fit_commandline_args.txt", "fps_eval.txt", "pck5.txt",
    )
    workspaces = sorted([*mosca.glob("data/*/*"), *mosca.glob("demo/*")])
    complete_runs = []
    for workspace in workspaces:
        candidates = [workspace / "preprocess.log"]
        for run in sorted(workspace.glob("logs/*")):
            run_files = {
                path for pattern in run_patterns for path in run.glob(pattern)
                if path.is_file() and path.stat().st_size
            }
            if final_models <= {path.name for path in run_files if path.parent == run}:
                complete_runs.append(run.relative_to(mosca))
            candidates.extend(run_files)
        for path in candidates:
            if path.is_file() and path.stat().st_size:
                entries[Path("przebiegi") / path.relative_to(mosca)] = path

    models = [path for path in entries if path.suffix == ".pth"]
    metrics = [path for path in entries if path.suffix in {".xlsx", ".csv"}
               or path.name in {"report.json", "nvidia_render_metrics.txt"}]
    videos = [path for path in entries if path.suffix == ".mp4"]
    renders = [path for path in entries if path.suffix == ".png"]
    print(f"Komplety końcowych checkpointów w przebiegach: {len(complete_runs)}")
    for run in complete_runs:
        print(run.as_posix())
    print(f"Pliki .pth: {len(models)} | Raporty i metryki: {len(metrics)} | "
          f"Filmy: {len(videos)} | Klatki: {len(renders)}")
    if not (models or metrics or videos or renders):
        print("Brak plików wynikowych w tej sesji. ZIP nie został utworzony.")
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    archive_path = project_root.parent / f"mosca-wyniki-{stamp}.zip"
    with ZipFile(archive_path, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name, path in sorted(entries.items()):
            archive.write(path, name.as_posix())
    print(f"{archive_path} ({archive_path.stat().st_size / 2**20:.1f} MiB)")
    files.download(str(archive_path))


if __name__ == "__main__":
    project_root = Path(globals().get("root", "/content/mosca-project"))
    default_output = Path("/content/drive/MyDrive/mosca-results/mosca-a100")
    if not default_output.is_dir():
        default_output = Path("/content/mosca-results/mosca-a100")
    download_results(globals().get("output_root", default_output), project_root)
