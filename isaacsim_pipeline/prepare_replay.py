"""Export a scene's reference nodes or one task path for capture_photos.py."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("scene", help="ULVN scene name or experiment scene label")
    parser.add_argument("output", type=Path, help="Output coordinate .npy file")
    parser.add_argument("--path", help="Task path name, such as path_images_1_1")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    scene = next((entry for entry in manifest["scenes"]
                  if args.scene in (entry["ulvn_scene"], entry["experiment_scene"])), None)
    if scene is None:
        parser.error(f"unknown scene: {args.scene}")
    records = scene["nodes"]
    if args.path:
        path = next((entry for entry in scene["paths"] if entry["path"] == args.path), None)
        if path is None:
            parser.error(f"unknown task path for {args.scene}: {args.path}")
        records = path["steps"]

    poses = np.asarray([record["pose"] for record in records], dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 4 or not np.isfinite(poses).all():
        parser.error("expected nonempty, finite [x, y, z, yaw] poses")
    if not np.allclose(poses[:, 2], poses[0, 2], rtol=0, atol=1e-9):
        parser.error("capture_photos.py requires one common height per batch")
    if args.output.suffix != ".npy":
        parser.error("output must have a .npy extension")
    np.save(args.output, poses[:, [0, 1, 3]])
    print(f"USD: {scene['usd_path']}")
    print(f"Scene scale: {scene['runtime_scene_scale']}")
    print(f"Saved {len(poses)} poses to {args.output}. Capture with --height {poses[0, 2]:g}.")


if __name__ == "__main__":
    main()
