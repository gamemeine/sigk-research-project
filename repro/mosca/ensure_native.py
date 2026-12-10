import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

EXTENSIONS = (
    ("simple-knn", "simple_knn._C"),
    ("diff-gaussian-rasterization-alphadep", "diff_gaussian_rasterization._C"),
    ("diff-gaussian-rasterization-alphadep-add3", "diff_gaussian_rasterization_add3._C"),
)


def configure_paths(native_root, site):
    paths = [str(native_root / name) for name, _ in EXTENSIONS if (native_root / name).is_dir()]
    path = site / "mosca_native_v4.pth"
    path.write_text("import sys; sys.path[:0] = " + repr(paths) + "\n", encoding="utf-8")


def probe(module, directory=None):
    code = ("import importlib, pathlib, sys, torch; "
            "m=importlib.import_module(sys.argv[1]); print(m.__file__, flush=True); "
            "assert not sys.argv[2] or pathlib.Path(m.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[2]).resolve())")
    return subprocess.run([sys.executable, "-u", "-c", code, module, str(directory or "")],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    native_root = Path(sys.prefix) / "native-modules-v4"
    native_root.mkdir(exist_ok=True)
    site = Path(sysconfig.get_path("purelib"))
    configure_paths(native_root, site)
    for name, module in EXTENSIONS:
        target = native_root / name
        result = probe(module)
        print(f"=== {module} ===\n{result.stdout}", flush=True)
        if result.returncode == 0 and not args.force:
            print("Existing extension: PASS", flush=True)
            continue
        package = source / "lib_render" / name
        if not (package / "setup.py").is_file():
            raise FileNotFoundError(package / "setup.py")
        shutil.rmtree(package / "build", ignore_errors=True)
        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=native_root) as tmp:
            build_target = Path(tmp) / "packages"
            command = [sys.executable, "-m", "pip", "install", "--verbose", "--no-deps",
                       "--no-build-isolation", "--no-cache-dir", "--ignore-installed",
                       "--target", str(build_target), str(package)]
            print(" ".join(command), flush=True)
            subprocess.run(command, cwd=package, check=True)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(build_target)
            code = ("import sys, pathlib, importlib, torch; sys.path.insert(0,sys.argv[2]); "
                    "m=importlib.import_module(sys.argv[1]); print(m.__file__); "
                    "assert pathlib.Path(m.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[2]).resolve())")
            subprocess.run([sys.executable, "-u", "-c", code, module, str(build_target)], env=env, check=True)
            if target.exists():
                shutil.rmtree(target)
            build_target.rename(target)
        configure_paths(native_root, site)
        result = probe(module, target)
        print(result.stdout, flush=True)
        if result.returncode:
            raise RuntimeError(f"Native extension unavailable after build: {module}")
    for _, module in EXTENSIONS:
        result = probe(module)
        print(f"FINAL {module}:\n{result.stdout}", flush=True)
        if result.returncode:
            raise RuntimeError(f"Native extension unavailable: {module}")

if __name__ == "__main__":
    main()
