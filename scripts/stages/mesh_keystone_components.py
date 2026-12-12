"""Mesh independent retained-track groups separately and expose honest viewer coverage."""
import argparse
import json
from pathlib import Path
import subprocess

from house2mesh.inputs import write_json

ROOT = Path(__file__).resolve().parents[2]


def run_components(run):
    plan = json.loads((run / "component_plan.json").read_text())
    parent = json.loads((run / "run.json").read_text())
    items = []
    all_registered = {name for item in plan for name in item["names"]}
    all_contributing = []
    for item in plan:
        child = run / item["run"]
        report = json.loads((child / "run.json").read_text())
        if item.get("dense_status", "").startswith("sparse_only"):
            items.append({**item, "status": item["dense_status"]})
            continue
        if item["id"] != 0 and report["status"] != "completed":
            commands = [("depth", ["sh", "scripts/stages/depth_vidmap.sh", "--run", str(child), "--device", parent["device"],
                                   "--window", str(parent["config"]["depth_window"]), "--unit-invariant-cameras"]),
                        ("fusion", ["sh", "scripts/stages/fuse_vidmap.sh", "--run", str(child), "--voxel", str(parent["config"]["voxel"])]),
                        ("checks", ["sh", "scripts/checks/check_keystone_mesh.sh", "--run", str(child)])]
            for stage, command in commands:
                if stage in report.get("completed_stages", []):
                    continue
                print(f"Independent component {item['id']}: {stage}", flush=True)
                report.update(status="running", stage=stage)
                write_json(child / "run.json", report)
                lines = []
                with (child / f"{stage}.log").open("a") as log:
                    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                        for line in process.stdout:
                            log.write(line); log.flush()
                            print(line, end="", flush=True)
                            lines.append(line)
                        code = process.wait()
                report = json.loads((child / "run.json").read_text())
                if code:
                    report.update(status="failed", error=f"{stage} exited with status {code}")
                    if stage == "fusion" and "Consistency-filtered TSDF yielded no surface" in "".join(lines):
                        report["status"] = "sparse_only_no_consistent_surface"
                        write_json(child / "run.json", report)
                        break
                    write_json(child / "run.json", report)
                    raise RuntimeError(f"Independent component {item['id']}: {report['error']}")
                report.setdefault("completed_stages", []).append(stage)
                write_json(child / "run.json", report)
            else:
                report.update(status="completed", stage="completed")
                write_json(child / "run.json", report)
        if "mesh" not in report:
            items.append({**item, "status": report["status"]})
            continue
        check = json.loads((child / "completion_check.json").read_text())
        if not check["passed"]:
            raise RuntimeError("Component mesh checks did not pass")
        for row in json.loads((child / "consistency.json").read_text()):
            if row["after"] > 0:
                all_contributing.append(row["name"])
        prefix = "" if item["id"] == 0 else item["run"] + "/"
        items.append({**item, "status": "completed", "asset": prefix + "primary.glb", "cameras": prefix + "cameras.json",
                      "colour_asset": prefix + "primary.glb",
                      "triangles": report["fusion"]["triangles"], "sha256": report["fusion"]["mesh_sha256"],
                      "upright": report["upright"], "contributing_views": report["fusion"]["frames_with_depth"]})
        # Show finished components even if a later component has an implementation failure.
        parent["components"] = items
        write_json(run / "run.json", parent)
    parent.update(components=items, registered_inputs=len(all_registered))
    parent["component_coverage"] = {"supported_cameras": len(all_registered),
                                   "contributing_views": len(set(all_contributing)),
                                   "mesh_components": sum("asset" in c for c in items),
                                   "independent_track_components": len(plan),
                                   "primary_cameras": plan[0]["camera_count"]}
    write_json(run / "run.json", parent)
    print(json.dumps(parent["component_coverage"], indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    run_components(cli.parse_args().run.resolve())
