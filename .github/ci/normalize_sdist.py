"""Repack a local Python source archive without host ownership or build timestamps."""

import argparse
import gzip
import io
import tarfile
from pathlib import Path, PurePosixPath


def normalized_bytes(path: Path, epoch: int) -> bytes:
    out = io.BytesIO()
    seen = set()
    with (
        tarfile.open(path, "r:gz") as source,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=epoch) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as target,
    ):
        for entry in sorted(source.getmembers(), key=lambda item: item.name):
            member = PurePosixPath(entry.name)
            if (
                not member.parts
                or member.is_absolute()
                or ".." in member.parts
                or "\\" in entry.name
                or member in seen
            ):
                raise ValueError("invalid or duplicate distribution member")
            if not (entry.isfile() or entry.isdir()):
                raise ValueError("expected only files and directories")
            seen.add(member)
            clean = tarfile.TarInfo(entry.name)
            clean.mtime = epoch
            clean.mode = 0o755 if entry.isdir() or entry.mode & 0o111 else 0o644
            clean.type = entry.type
            clean.size = entry.size
            target.addfile(clean, source.extractfile(entry) if entry.isfile() else None)
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--epoch", type=int, required=True)
    args = parser.parse_args()
    payload = normalized_bytes(args.source, args.epoch)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    with (args.output_dir / args.source.name).open("xb") as output:
        output.write(payload)
