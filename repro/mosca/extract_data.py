import json
import sys
import zipfile
from pathlib import Path, PurePosixPath


def extract_scenes(archive_path, destination, scenes):
    destination = Path(destination).resolve()
    requested = {tuple(scene) for scene in scenes}
    found = set()
    with zipfile.ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if not parts or PurePosixPath(entry.filename).is_absolute() or '..' in parts:
                raise ValueError(f'Invalid archive member: {entry.filename}')
            if len(parts) >= 3 and parts[:1] == ('data',) and parts[1] in ('iphone', 'nvidia', 'sintel', 'tum'):
                scene = parts[1:3]
                if scene not in requested:
                    continue
                if len(parts) >= 4 and parts[3] == 'images':
                    found.add(scene)
            target = destination.joinpath(*parts)
            if not target.resolve().is_relative_to(destination):
                raise ValueError(f'Invalid extraction path: {entry.filename}')
            archive.extract(entry, destination)
    missing = requested - found
    if missing:
        raise ValueError(f'Missing scenes in data archive: {sorted(missing)}')
    for dataset, scene in requested:
        workspace = destination / 'data' / dataset / scene
        if not any((workspace / 'images').iterdir()):
            raise ValueError(f'No input frames: {workspace}')
        (workspace / '.downloaded').touch()


if __name__ == '__main__':
    extract_scenes(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]))
