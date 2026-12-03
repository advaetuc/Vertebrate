"""Collect third-party license files from the active Python environment."""
import argparse
import re
import shutil
import sys
from importlib.metadata import distributions
from pathlib import Path

PREFIXES = ("LICENSE", "COPYING", "NOTICE")


def directory_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip(".-") or "unknown"


def collect_licenses(out: Path) -> tuple[int, int]:
    """Copy recorded license files and write an index of installed packages."""
    packages = sorted(
        ((dist.metadata, dist) for dist in distributions()),
        key=lambda pair: (pair[0].get("Name", "").casefold(), pair[0].get("Version", "")),
    )
    out.mkdir(parents=True, exist_ok=True)
    index = ["Installed package licenses", "Package | Version | License metadata | Files", ""]
    used_folders = set()
    file_count = 0
    for metadata, dist in packages:
        name = metadata.get("Name") or "Unknown"
        version = metadata.get("Version") or "Unknown"
        folder_stem = f"{directory_name(name)}-{directory_name(version)}"
        folder = folder_stem
        suffix = 2
        while folder.casefold() in used_folders:
            folder = f"{folder_stem}-{suffix}"
            suffix += 1
        used_folders.add(folder.casefold())

        copied = []
        used_names = {"license.metadata.txt"}
        for entry in sorted(dist.files or (), key=str):
            if not entry.name.upper().startswith(PREFIXES):
                continue
            source = Path(dist.locate_file(entry))
            if not source.is_file():
                continue
            basename = entry.name
            suffix = 2
            while basename.casefold() in used_names:
                basename = f"{suffix}-{entry.name}"
                suffix += 1
            used_names.add(basename.casefold())
            relative = Path(folder) / basename
            destination = out / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            copied.append(relative.as_posix())

        label = " ".join(metadata.get("License-Expression", "").split())
        license_text = metadata.get("License", "").strip()
        if "\n" in license_text or len(license_text) > 200:
            relative = Path(folder) / "LICENSE.metadata.txt"
            (out / folder).mkdir(parents=True, exist_ok=True)
            (out / relative).write_text(license_text + "\n", encoding="utf-8")
            copied.append(relative.as_posix())
            license_text = "See LICENSE.metadata.txt"
        classifiers = [
            value.removeprefix("License :: ") for value in metadata.get_all("Classifier", [])
            if value.startswith("License :: ")
        ]
        license_info = " / ".join(value for value in (label, license_text, *classifiers) if value)
        index.append(f"{name} | {version} | {license_info or 'Unspecified'} | {', '.join(copied) or 'None found'}")
        file_count += len(copied)

    (out / "INDEX.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
    return len(packages), file_count


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_out = Path(__file__).resolve().parents[1] / "build" / "licenses"
    parser.add_argument("--out", type=Path, default=default_out, help="Output directory (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        packages, files = collect_licenses(args.out)
    except OSError as exc:
        print(f"License collection failed: {exc}", file=sys.stderr)
        return 1
    print(f"Indexed {packages} packages and collected {files} files in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
