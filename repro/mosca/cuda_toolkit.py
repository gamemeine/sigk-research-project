import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = 'https://developer.download.nvidia.com/compute/cuda/redist'
COMPONENTS = ('cuda_nvcc', 'cuda_cudart', 'cuda_cccl', 'cuda_nvrtc', 'libcublas',
              'libcusparse', 'libcusolver', 'libcurand', 'libcufft')


def download(url, destination):
    subprocess.run(['curl', '-fL', '--retry', '4', '--retry-all-errors', '--connect-timeout', '30',
                    '-o', str(destination), url], check=True)


def install(version, prefix):
    prefix = Path(prefix).resolve()
    prefix.mkdir(parents=True, exist_ok=True)
    stamps = prefix / '.components'
    stamps.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=prefix.parent) as tmp:
        tmp = Path(tmp)
        manifest = tmp / 'manifest.json'
        download(f'{BASE}/redistrib_{version}.json', manifest)
        data = json.loads(manifest.read_text())
        components = list(COMPONENTS)
        if version.startswith('12.'):
            components.append('libnvjitlink')
        for name in components:
            entry = data[name]['linux-x86_64']
            stamp = stamps / name
            if stamp.is_file() and stamp.read_text() == entry['sha256']:
                continue
            archive = tmp / 'component.tar.xz'
            print(f'CUDA {version}: {name}', flush=True)
            download(f"{BASE}/{entry['relative_path']}", archive)
            with archive.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else digest(stream)
            if actual != entry['sha256']:
                raise RuntimeError(f'Checksum mismatch: {name}')
            subprocess.run(['tar', '-xf', str(archive), '--strip-components=1', '-C', str(prefix)], check=True)
            stamp.write_text(actual)
            archive.unlink()
    if (prefix / 'lib').is_dir() and not (prefix / 'lib64').exists():
        (prefix / 'lib64').symlink_to('lib', target_is_directory=True)
    if not (prefix / 'bin/nvcc').is_file():
        raise RuntimeError('CUDA installation missing nvcc')
    subprocess.run([str(prefix / 'bin/nvcc'), '--version'], check=True)


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


if __name__ == '__main__':
    install(*sys.argv[1:])
