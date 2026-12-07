"""Check GRScenes navigation USD paths and stage coordinate conventions."""

import argparse
import csv
import math
from pathlib import Path


SCENE_LIST = Path(__file__).resolve().parents[1] / "config" / "grscenes_scenes.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grscenes_root", type=Path, help="Extracted GRScenes-100 directory")
    args = parser.parse_args()

    try:
        from pxr import Usd, UsdGeom, UsdUtils
    except ImportError:
        parser.error("OpenUSD Python bindings are required. Use Isaac Sim's Python.")

    failures = 0
    with SCENE_LIST.open(encoding="utf-8", newline="") as scene_file:
        for scene in csv.DictReader(scene_file):
            usd_path = args.grscenes_root / scene["usd_path"]
            label = f"{scene['ulvn_scene']} ({scene['experiment_scene']})"
            if not usd_path.is_file():
                print(f"{label}: MISSING {usd_path}")
                failures += 1
                continue

            try:
                stage = Usd.Stage.Open(str(usd_path))
                if stage is None:
                    raise RuntimeError("could not open stage")
                meters = UsdGeom.GetStageMetersPerUnit(stage)
                unit_source = ("authored" if stage.HasAuthoredMetadata("metersPerUnit")
                               else "OpenUSD fallback")
                axis = UsdGeom.GetStageUpAxis(stage)
                _, _, missing = UsdUtils.ComputeAllDependencies(str(usd_path))
            except Exception as exc:
                print(f"{label}: ERROR {usd_path}: {exc}")
                failures += 1
                continue

            compatible = math.isclose(meters, 1.0) and axis == UsdGeom.Tokens.z
            status = "OK" if compatible and not missing else "CHECK"
            failures += status != "OK"
            print(f"{label}: {status} metersPerUnit={meters:g} ({unit_source}) "
                  f"upAxis={axis} "
                  f"unresolved_dependencies={len(missing)} {usd_path}")
            for dependency in missing:
                print(f"  unresolved: {dependency}")

    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
