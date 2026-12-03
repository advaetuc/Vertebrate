"""Refresh SHA256SUMS.txt beside the Vertebrate release ZIPs."""
import argparse
import hashlib
import tempfile
from pathlib import Path


def update_checksums(directory: Path) -> str:
    archives = sorted(path for path in directory.glob("Vertebrate-*.zip") if path.is_file())
    if not archives:
        raise FileNotFoundError(f"No Vertebrate ZIPs in {directory}")

    lines = []
    for archive in archives:
        with archive.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        lines.append(f"{digest}  {archive.name}\n")
    contents = "".join(lines)

    with tempfile.TemporaryDirectory(dir=directory) as staging:
        manifest = Path(staging) / "SHA256SUMS.txt"
        manifest.write_text(contents, encoding="utf-8", newline="\n")
        manifest.replace(directory / manifest.name)
    return contents


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    print(update_checksums(args.directory), end="")


if __name__ == "__main__":
    main()
