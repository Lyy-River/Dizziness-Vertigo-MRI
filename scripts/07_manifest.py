import argparse
import json
from pathlib import Path

from common import cli, inventory, separate, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.bids_root
    output = separate(args.output_dir, root)
    _, files = inventory(root)
    lines = []
    total = 0
    for rel in files:
        path = root / rel
        total += path.stat().st_size
        lines.append(f"{sha256(path)}  {rel.as_posix()}\n")
    output.mkdir(parents=True)
    manifest = output / "SHA256SUMS.txt"
    manifest.write_text("".join(lines), encoding="utf-8", newline="\n")
    summary = {"file_count": len(files), "total_bytes": total,
               "manifest_sha256": sha256(manifest)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Files:", len(files), "Manifest SHA-256:", summary["manifest_sha256"])


if __name__ == "__main__":
    cli(main)
