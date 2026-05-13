#!/usr/bin/env python3
"""
Standalone panorama rendering worker.
Called by app_habitat.py via subprocess.run:
  python pano_worker.py <scan_id> <scene_root> <x> <y> <z> <heading_rad> <out_npy>
<out_npy>: path to write the result as a .npy file (numpy save).
Exit 0 on success, 1 on error (error message to stderr).
"""
import os, sys

os.environ["MAGNUM_HEADLESS"]      = "1"
os.environ["EGL_PLATFORM"]        = "surfaceless"
os.environ["HABITAT_SIM_HEADLESS"]= "1"
os.environ["HABITAT_SIM_USE_EGL"] = "1"
os.environ.pop("DISPLAY", None)

# habitat-sim 로그가 stdout 으로 나오므로 미리 /dev/null 로 닫아버림
# (stderr 는 그대로 둬서 에러 메시지는 볼 수 있게)
_real_stdout_fd = os.dup(1)
os.dup2(os.open(os.devnull, os.O_WRONLY), 1)

HABITAT_SIM_PATH = "/data/kyungjun/VLN/habitat-sim-py37"
if HABITAT_SIM_PATH not in sys.path:
    sys.path.insert(0, HABITAT_SIM_PATH)

import numpy as np
import habitat_sim
from habitat_sim.utils.common import quat_from_coeffs

def main():
    if len(sys.argv) != 8:
        sys.stderr.write("Usage: pano_worker.py scan_id scene_root x y z heading_rad out_npy\n")
        sys.exit(1)

    scan_id     = sys.argv[1]
    scene_root  = sys.argv[2]
    px, py, pz  = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    heading_rad = float(sys.argv[6])
    out_npy     = sys.argv[7]

    glb_path     = os.path.join(scene_root, "mp3d", scan_id, f"{scan_id}.glb")
    navmesh_path = os.path.join(scene_root, "mp3d", scan_id, f"{scan_id}.navmesh")

    if not os.path.exists(glb_path):
        sys.stderr.write(f"GLB not found: {glb_path}\n")
        sys.exit(1)

    bcfg = habitat_sim.SimulatorConfiguration()
    bcfg.scene_id       = glb_path
    bcfg.gpu_device_id  = 0
    bcfg.enable_physics = False

    IMG_W, IMG_H, EYE_H = 512, 512, 1.25
    directions = [
        ("front", [0.0,  0.0,         0.0]),
        ("right", [0.0, -np.pi / 2,   0.0]),
        ("back",  [0.0,  np.pi,        0.0]),
        ("left",  [0.0,  np.pi / 2,   0.0]),
    ]
    sensor_specs = []
    for uuid, orient in directions:
        spec               = habitat_sim.SensorSpec()
        spec.uuid          = uuid
        spec.sensor_type   = habitat_sim.SensorType.COLOR
        spec.resolution    = [IMG_H, IMG_W]
        spec.position      = np.array([0.0, EYE_H, 0.0])
        spec.orientation   = np.array(orient)
        spec.parameters["hfov"] = "90"
        sensor_specs.append(spec)

    acfg = habitat_sim.agent.AgentConfiguration()
    acfg.sensor_specifications = sensor_specs
    acfg.action_space = {
        0: habitat_sim.agent.ActionSpec("stop", habitat_sim.agent.ActuationSpec(amount=0.0)),
    }

    sim = habitat_sim.Simulator(habitat_sim.Configuration(bcfg, [acfg]))
    if os.path.exists(navmesh_path):
        sim.pathfinder.load_nav_mesh(navmesh_path)

    state          = habitat_sim.AgentState()
    state.position = np.array([px, py, pz], dtype=np.float32)
    state.rotation = quat_from_coeffs(
        [0.0, np.sin(heading_rad / 2), 0.0, np.cos(heading_rad / 2)]
    )
    sim.agents[0].set_state(state)
    obs = sim.get_sensor_observations()

    strips = [obs[u][:, :, :3].astype(np.uint8) for u in ("front", "right", "back", "left")]
    pano = np.concatenate(strips, axis=1)  # (512, 2048, 3)
    sim.close()

    np.save(out_npy, pano)

if __name__ == "__main__":
    main()
