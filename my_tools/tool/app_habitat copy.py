import os, sys
os.environ["MAGNUM_HEADLESS"] = "1"
os.environ["EGL_PLATFORM"] = "surfaceless"
os.environ["HABITAT_SIM_HEADLESS"] = "1"
os.environ["HABITAT_SIM_USE_EGL"] = "1"
os.environ.pop("DISPLAY", None)   # unset DISPLAY

HABITAT_SIM_PATH = "/data/kyungjun/VLN/habitat-sim-py37"
HABITAT_LAB_PATH = "/data/kyungjun/VLN/habitat-lab"

for p in [HABITAT_SIM_PATH, HABITAT_LAB_PATH]:
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st
import habitat_sim
from habitat_sim.utils.common import quat_from_coeffs
import numpy as np
import json
import gzip
import cv2
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates
import subprocess
from transformers import XLMRobertaTokenizer

# ==========================================
# 토크나이저 (캐시)
# ==========================================

@st.cache_resource
def load_tokenizer():
    return XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")


def build_goal_episode(item, save_episode_id, gt_data, custom_instruction, sim, waypoints=None, trajectory_id=None):
    """gt_data와 sim을 이용해 올바르게 채워진 episode dict 를 반환."""
    locations = gt_data['locations']  # 마지막 위치 포함 전체
    start_pos  = locations[0]         # 실제 시작 위치
    goal_pos   = locations[-1]        # 실제 목표 위치

    # reference_path: 사용자가 놓은 waypoints (start 포함), 없으면 locations 사용
    if waypoints and len(waypoints) > 0:
        ref_path = [list(wp) for wp in waypoints]
    else:
        ref_path = [list(p) for p in locations[:-1]]

    # geodesic_distance: pathfinder 직접 호용
    try:
        geo_dist = float(sim.pathfinder.geodesic_distance(
            np.array(start_pos, dtype=np.float32),
            np.array(goal_pos,  dtype=np.float32)
        ))
    except Exception:
        geo_dist = float(np.linalg.norm(np.array(goal_pos) - np.array(start_pos)))

    # instruction_tokens: XLM-RoBERTa 토크나이즈 (create.py 방식)
    instr_text = custom_instruction
    if not instr_text:
        raw = item.get('instruction', '')
        instr_text = raw.get('instruction_text', '') if isinstance(raw, dict) else (raw or '')
    try:
        _tok = load_tokenizer()
        tokens = _tok.encode(instr_text, add_special_tokens=True)
    except Exception as _te:
        import sys as _sys
        print(f"[tokenizer error] {_te}", file=_sys.stderr)
        tokens = []

    episode = dict(item)
    # episode_id: int 변환 (원본 데이터셋과 타입 일치)
    try:
        episode['episode_id'] = int(save_episode_id)
    except (ValueError, TypeError):
        episode['episode_id'] = save_episode_id
    episode['start_position'] = list(start_pos)
    episode['reference_path'] = ref_path
    episode['goals']          = [{'position': list(goal_pos), 'radius': 3.0}]
    episode['instruction']    = {
        'instruction_text':   instr_text,
        'instruction_tokens': tokens,
    }
    # geodesic_distance는 info 안에만
    info = dict(episode.get('info') or {})
    info['geodesic_distance'] = geo_dist
    episode['info'] = info
    episode.pop('geodesic_distance', None)
    if trajectory_id is not None:
        episode['trajectory_id'] = int(trajectory_id)
    return episode


# ==========================================
# GT Path Builder 클래스
# ==========================================

class ShortestPathFollowerCompat:
    """
    VLN-CE 공식과 동일한 v0.1.4 호환 ShortestPathFollower.
    habitat_sim.GreedyGeodesicFollower를 직접 사용.
    (Habitat-Lab v0.1.5+의 ShortestPathFollower는 내부 동작이 달라
     GT 재현이 안 되므로 이 클래스를 사용함)
    """

    def __init__(self, sim, goal_radius):
        self.sim = sim
        self.goal_radius = goal_radius
        self._follower = self._build_follower()

    def _build_follower(self):
        agent = self.sim.get_agent(0)
        # habitat_sim.GreedyGeodesicFollower를 직접 사용 (v0.1.4 방식)
        return habitat_sim.nav.GreedyGeodesicFollower(
            pathfinder=self.sim.pathfinder,
            agent=agent,
            goal_radius=self.goal_radius,
            stop_key=None,       # None → stop 시 None 반환
            forward_key=1,
            left_key=2,
            right_key=3,
        )

    def get_next_action(self, goal_position):
        """다음 action 반환. goal 도달 시 None."""
        return self._follower.next_action_along(goal_position)


class GTPathBuilder:
    """
    VLN-CE 공식 GT Path 생성기.
    - Habitat-Lab v0.1.4 호환 ShortestPathFollowerCompat 사용
    - 시뮬레이터에 agent를 직접 돌리며 위치/action 기록
    """

    def __init__(self, sim, goal_radius=0.5):
        self.sim = sim
        self.goal_radius = goal_radius
        self.follower = ShortestPathFollowerCompat(sim, goal_radius)

    def build_from_waypoints(self, start_position, start_rotation, goal_positions):
        """
        Args:
            start_position : [x, y, z]
            start_rotation : [x, y, z, w]  quaternion
            goal_positions : [[x,y,z], ...]  waypoints (start 제외)
        Returns:
            dict with locations, actions, forward_steps, waypoint_matches
        """
        if len(goal_positions) == 0:
            raise ValueError("최소 1개 이상의 goal position이 필요합니다")

        all_locations = [list(start_position)]
        all_actions = []
        forward_steps = 0

        # agent 초기 상태 설정
        agent_state = habitat_sim.AgentState()
        agent_state.position = np.array(start_position, dtype=np.float32)
        x, y, z, w = start_rotation
        agent_state.rotation = quat_from_coeffs([x, y, z, w])
        self.sim.agents[0].set_state(agent_state)

        # waypoint 순차 이동
        for goal_idx, goal_pos in enumerate(goal_positions):
            goal_raw = np.array(goal_pos, dtype=np.float32)
            goal_snapped = self.sim.pathfinder.snap_point(goal_raw)

            snap_dist = float(np.linalg.norm(goal_raw - goal_snapped))
            if snap_dist > 0.5:
                raise ValueError(
                    f"Goal {goal_idx} unmappable: snap {snap_dist:.2f}m > 0.5m"
                )

            step_count = 0
            max_steps = 1000
            reached = False

            while step_count < max_steps:
                current_pos = self.sim.agents[0].get_state().position
                dist = float(np.linalg.norm(current_pos - goal_snapped))

                if dist <= self.goal_radius:
                    reached = True
                    break

                action = self.follower.get_next_action(goal_snapped)

                if action is None:
                    reached = True
                    break

                all_actions.append(action)

                if action == 1:  # FORWARD
                    forward_steps += 1

                self.sim.step(action)

                # FORWARD일 때만 location 저장 (VLN-CE 공식 방식)
                if action == 1:
                    new_pos = self.sim.agents[0].get_state().position
                    all_locations.append(new_pos.tolist())

                step_count += 1

            if not reached:
                st.warning(f"⚠️ Goal {goal_idx}: max_steps 초과, 현재 위치에서 계속")

        # STOP action 추가
        if not all_actions or all_actions[-1] != 0:
            all_actions.append(0)

        # waypoint 도달 검증
        waypoint_matches = []
        for i, goal_pos in enumerate([start_position] + list(goal_positions)):
            goal_arr = np.array(goal_pos)
            dists = [np.linalg.norm(goal_arr - np.array(loc)) for loc in all_locations]
            closest_idx = int(np.argmin(dists))
            waypoint_matches.append({
                'waypoint_idx': i,
                'closest_location_idx': closest_idx,
                'distance': float(dists[closest_idx]),
                'waypoint': list(goal_pos),
                'closest_location': all_locations[closest_idx],
            })

        return {
            'locations': all_locations,
            'actions': all_actions,
            'forward_steps': forward_steps,
            'waypoint_matches': waypoint_matches
        }

# ==========================================
# 1. 설정
# ==========================================

SCENE_ROOT = "/data/kyungjun/VLN/ETP-R1/data/scene_datasets"
DATA_FILE = "/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen_raw.json.gz"
GT_FILE   = "/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen_gt.json.gz"

st.set_page_config(layout="wide", page_title="VLN-CE GT Path Builder")

# ==========================================
# 2. 시뮬레이터 초기화
# ==========================================

@st.cache_resource
def init_sim(scan_id):
    """내비게이션 전용 simulator (navmesh / pathfinding 용).
    파노라마 렌더링은 별도 subprocess에서 수행하므로 여기선 RGB 센서 불필요.
    """
    glb_path = os.path.join(SCENE_ROOT, "mp3d", scan_id, f"{scan_id}.glb")
    navmesh_path = os.path.join(SCENE_ROOT, "mp3d", scan_id, f"{scan_id}.navmesh")

    if not os.path.exists(glb_path):
        return None, f"Scene 파일 없음: {glb_path}"

    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = glb_path
    backend_cfg.gpu_device_id = 0
    backend_cfg.enable_physics = False

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = []  # 센서 없음 — nav 전용
    agent_cfg.action_space = {
        0: habitat_sim.agent.ActionSpec("stop",         habitat_sim.agent.ActuationSpec(amount=0.0)),
        1: habitat_sim.agent.ActionSpec("move_forward", habitat_sim.agent.ActuationSpec(amount=0.25)),
        2: habitat_sim.agent.ActionSpec("turn_left",    habitat_sim.agent.ActuationSpec(amount=15.0)),
        3: habitat_sim.agent.ActionSpec("turn_right",   habitat_sim.agent.ActuationSpec(amount=15.0)),
    }

    cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
    sim = habitat_sim.Simulator(cfg)

    if os.path.exists(navmesh_path):
        sim.pathfinder.load_nav_mesh(navmesh_path)

    return sim, None


# ──────────────────────────────────────────────────────────────
# 파노라마 렌더링 — subprocess 격리
# pano_worker.py 를 별도 Python 프로세스로 실행해 EGL 컨텍스트
# crash 가 메인 Streamlit 프로세스에 영향 주지 않도록 격리.
# ──────────────────────────────────────────────────────────────

_PANO_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pano_worker.py")
_PYTHON_BIN  = sys.executable  # 현재 conda 환경의 python


def render_panorama_subprocess(scan_id, scene_root, position, heading_rad=0.0, timeout=120):
    """pano_worker.py 를 별도 프로세스로 실행해 파노라마 렌더링.
    결과: (512, 2048, 3) uint8 numpy array.
    habitat-sim 로그가 stdout 을 오염시키므로 임시 .npy 파일로 결과를 교환.
    """
    import tempfile
    px, py, pz = float(position[0]), float(position[1]), float(position[2])

    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        cmd = [
            _PYTHON_BIN, _PANO_WORKER,
            scan_id, scene_root,
            str(px), str(py), str(pz),
            str(heading_rad),
            tmp_path,
        ]
        result = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,   # 로그 버림
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        if result.returncode != 0:
            err = result.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"pano_worker exit {result.returncode}:\n{err}")
        pano = np.load(tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    return pano


# ==========================================
# 3. 데이터 로드
# ==========================================

@st.cache_data
def load_all_data():
    """전체 데이터 로드"""
    with gzip.open(DATA_FILE, 'rt', encoding='utf-8') as f:
        data = json.load(f)
    
    if isinstance(data, dict) and 'episodes' in data:
        data_list = data['episodes']
    elif isinstance(data, list):
        data_list = data
    else:
        data_list = list(data.values())
    
    # 정규화
    normalized = []
    for item in data_list:
        normalized.append(item[0] if isinstance(item, list) else item)
    
    return normalized

@st.cache_data
def get_all_scan_ids():
    """데이터에서 scan_id 목록 추출 (실제 .glb 파일 존재하는 것만)"""
    all_items = load_all_data()
    scans = set()
    for item in all_items:
        scan = item.get('scan') or item.get('scene_id', '')
        # scene_id는 "mp3d/SCANID/SCANID.glb" 형태일 수 있음
        if '/' in scan:
            scan = scan.split('/')[-1].replace('.glb', '')
        if scan:
            scans.add(scan)
    
    # 실제 .glb 파일이 있는 scan만 필터
    available = []
    for scan in sorted(scans):
        glb = os.path.join(SCENE_ROOT, "mp3d", scan, f"{scan}.glb")
        if os.path.exists(glb):
            available.append(scan)
    return available

@st.cache_data
def filter_data_by_scan(scan_id):
    """특정 scan_id에 해당하는 에피소드 필터링"""
    all_items = load_all_data()
    filtered = []
    for item in all_items:
        scan = item.get('scan') or item.get('scene_id', '')
        if scan_id in scan:
            filtered.append(item)
    return filtered


@st.cache_data
def load_gt_data():
    """val_unseen_gt.json.gz 로드 - episode_id -> locations 매핑"""
    if not os.path.exists(GT_FILE):
        return {}
    
    with gzip.open(GT_FILE, 'rt', encoding='utf-8') as f:
        raw = json.load(f)
    
    if isinstance(raw, dict):
        return raw
    elif isinstance(raw, list):
        result = {}
        for item in raw:
            ep_id = item.get('episode_id') or item.get('id')
            if ep_id is not None:
                result[str(ep_id)] = item
        return result
    else:
        return {}

# ==========================================
# 4. 유틸리티 함수
# ==========================================

def get_navigable_points_from_gt(sim, gt_paths, all_items):
    nav_points_set = set()
    
    for item in all_items:
        gt_path = item.get('gt_path') or item.get('reference_path')
        if gt_path:
            for point in gt_path:
                nav_points_set.add((round(point[0], 3), round(point[1], 3), round(point[2], 3)))
    
    nav_points = [np.array([p[0], p[1], p[2]]) for p in nav_points_set]
    return nav_points

def get_topdown_map(sim, height_y=0.25, meters_per_pixel=0.05):
    return sim.pathfinder.get_topdown_view(
        meters_per_pixel=meters_per_pixel,
        height=height_y
    )

def point_to_grid(sim, point, meters_per_pixel=0.05):
    bounds = sim.pathfinder.get_bounds()
    
    if isinstance(bounds[0], np.ndarray):
        min_x, min_z = bounds[0][0], bounds[0][2]
    else:
        min_x, min_z = bounds[0].x, bounds[0].z
    
    grid_x = int(round((point[0] - min_x) / meters_per_pixel))
    grid_y = int(round((point[2] - min_z) / meters_per_pixel))
    
    return grid_x, grid_y

def grid_to_point(sim, grid_x, grid_y, height_y, meters_per_pixel=0.05):
    bounds = sim.pathfinder.get_bounds()
    
    if isinstance(bounds[0], np.ndarray):
        min_x, min_z = bounds[0][0], bounds[0][2]
    else:
        min_x, min_z = bounds[0].x, bounds[0].z
    
    world_x = min_x + grid_x * meters_per_pixel
    world_z = min_z + grid_y * meters_per_pixel
    
    return np.array([world_x, height_y, world_z])

def find_nearest_navigable_point(sim, clicked_point, nav_points, max_distance=1.0):
    if len(nav_points) == 0:
        return sim.pathfinder.snap_point(clicked_point)
    
    distances = []
    for nav_pt in nav_points:
        dist = np.sqrt((clicked_point[0] - nav_pt[0])**2 + (clicked_point[2] - nav_pt[2])**2)
        distances.append(dist)
    
    min_idx = np.argmin(distances)
    
    if distances[min_idx] > max_distance:
        return sim.pathfinder.snap_point(clicked_point)
    
    return nav_points[min_idx]

# ==========================================
# 5. 세션 스테이트 초기화
# ==========================================

def _init_session_state():
    """세션 스테이트 키가 없을 때마다 안전하게 초기화."""
    _ss = st.session_state
    if 'waypoints'              not in _ss: _ss.waypoints              = []
    if 'last_click'             not in _ss: _ss.last_click             = None
    if 'selected_waypoint_idx'  not in _ss: _ss.selected_waypoint_idx  = 0
    if 'show_nav_points'        not in _ss: _ss.show_nav_points        = True
    if 'nav_points'             not in _ss: _ss.nav_points             = None
    if 'gt_path_data'           not in _ss: _ss.gt_path_data           = None
    if 'first_waypoint_set'     not in _ss: _ss.first_waypoint_set     = False
    if 'current_episode_id'     not in _ss: _ss.current_episode_id     = None
    if 'current_scan_id'        not in _ss: _ss.current_scan_id        = None
    if 'panorama_waypoint_idx'  not in _ss: _ss.panorama_waypoint_idx  = None
    if 'map_height'             not in _ss: _ss.map_height             = 0.25
    if 'lock_start_pos'         not in _ss: _ss.lock_start_pos         = True
    if 'custom_instruction'     not in _ss: _ss.custom_instruction     = ""
    if 'pano_auto_render'       not in _ss: _ss.pano_auto_render       = False
    if 'pano_click_position'    not in _ss: _ss.pano_click_position    = None
    if 'pending_instructions'   not in _ss: _ss.pending_instructions   = []  # list of {episode_id, instruction, trajectory_id}

# 스크립트 진입 시 항상 호출
_init_session_state()

# ==========================================
# 6. 메인 UI
# ==========================================

st.title("🏡 VLN-CE GT Path Builder")

# ── Scan ID 선택 ──────────────────────────────────────────────
st.sidebar.subheader("🌍 Scene 선택")

with st.sidebar:
    with st.spinner("사용 가능한 Scene 목록 로딩 중..."):
        available_scans = get_all_scan_ids()

if not available_scans:
    st.error("❌ 사용 가능한 scene이 없습니다. SCENE_ROOT 경로를 확인하세요.")
    st.stop()

# scan 변경 감지를 위한 이전 값
prev_scan = st.session_state.current_scan_id

SCAN_ID = st.sidebar.selectbox(
    f"Scene ID 선택 (총 {len(available_scans)}개):",
    available_scans,
    index=available_scans.index(st.session_state.current_scan_id)
          if st.session_state.current_scan_id in available_scans else 0,
    key="scan_id_select"
)

# scan 변경 시 관련 상태 초기화
if prev_scan != SCAN_ID:
    st.session_state.current_scan_id = SCAN_ID
    st.session_state.current_episode_id = None
    st.session_state.waypoints = []
    st.session_state.gt_path_data = None
    st.session_state.first_waypoint_set = False
    st.session_state.nav_points = None
    st.session_state.last_click = None
    st.session_state.pano_click_position = None
    st.session_state.pending_instructions = []

# GT 데이터 로드
gt_data_all = load_gt_data()

if len(gt_data_all) == 0:
    st.sidebar.warning("⚠️ GT 파일을 찾을 수 없거나 비어 있습니다:\n{}".format(GT_FILE))
else:
    st.sidebar.success("✅ GT 데이터 {}개 에피소드 로드됨".format(len(gt_data_all)))

# 해당 scan의 에피소드 필터링
filtered_data = filter_data_by_scan(SCAN_ID)

if len(filtered_data) == 0:
    st.error("⚠️ '{}' scan에 해당하는 데이터가 없습니다!".format(SCAN_ID))
    st.stop()

# 시뮬레이터 로드
sim, error = init_sim(SCAN_ID)
if sim is None:
    st.error(error)
    st.stop()

st.sidebar.write("총 {}개 경로".format(len(filtered_data)))

# Episode 선택
st.sidebar.markdown("---")
st.sidebar.subheader("📍 Episode 선택")

all_episode_ids = []
episode_id_to_data = {}
for d in filtered_data:
    ep_id = d.get('episode_id', d.get('id'))
    if ep_id is not None:
        all_episode_ids.append(ep_id)
        episode_id_to_data[ep_id] = d

sorted_ids = sorted(all_episode_ids)

selection_method = st.sidebar.radio(
    "선택 방법:",
    ["Episode ID 선택", "인덱스로 선택"],
    key="selection_method"
)

if selection_method == "Episode ID 선택":
    default_idx = 0
    if st.session_state.current_episode_id is not None and st.session_state.current_episode_id in sorted_ids:
        default_idx = sorted_ids.index(st.session_state.current_episode_id)
    
    selected_id = st.sidebar.selectbox(
        f"Episode ID 선택 (총 {len(sorted_ids)}개):",
        sorted_ids,
        index=default_idx,
        key="episode_id_select"
    )
    
    item = episode_id_to_data[selected_id]
    current_episode_id = selected_id

else:
    episode_options = []
    for i, d in enumerate(filtered_data):
        ep_id = d.get('episode_id', d.get('id', 'Unknown'))
        episode_options.append(f"{i} | ID: {ep_id}")
    
    if len(filtered_data) > 1:
        selected_option = st.sidebar.selectbox("인덱스로 선택:", episode_options, key="episode_index_select")
        idx = int(selected_option.split(' |')[0])
    else:
        idx = 0
        st.sidebar.write(f"Episode: {episode_options[0]}")
    
    item = filtered_data[idx]
    current_episode_id = item.get('episode_id', item.get('id'))

# Episode 변경 시 상태 리셋
if st.session_state.current_episode_id is None or st.session_state.current_episode_id != current_episode_id:
    st.session_state.current_episode_id = current_episode_id
    st.session_state.waypoints = []
    st.session_state.gt_path_data = None
    st.session_state.first_waypoint_set = False
    st.session_state.selected_waypoint_idx = 0
    st.session_state.pano_click_position = None
    st.session_state.pending_instructions = []
    # 에피소드 전환 시 현재 에피소드의 instruction으로 초기화
    _ep_instr = item.get('instruction', '')
    if isinstance(_ep_instr, dict):
        _ep_instr = _ep_instr.get('instruction_text', '')
    st.session_state.custom_instruction = _ep_instr or ""

# ★ 현재 에피소드의 GT locations 가져오기
current_gt_locations = None
ep_id_str = str(current_episode_id)
if ep_id_str in gt_data_all:
    gt_entry = gt_data_all[ep_id_str]
    if isinstance(gt_entry, dict):
        current_gt_locations = gt_entry.get('locations')
    # locations가 없으면 gt_entry 자체가 리스트인 경우도 처리
    if current_gt_locations is None and isinstance(gt_entry, list):
        current_gt_locations = gt_entry

# GT Path Builder 설정
st.sidebar.markdown("---")
st.sidebar.subheader("🛠️ VLN-CE 표준 설정")

goal_radius = 0.2
st.sidebar.info("⚙️ VLN-CE 표준:\n- Habitat v0.1.4 GreedyGeodesicFollower\n- Goal Radius: 0.5m\n- Step Size: 0.25m\n- Turn Angle: 15° ✅")

# ★ GT 로드 상태 표시
if current_gt_locations is not None:
    st.sidebar.success(f"🗺️ GT locations 로드: {len(current_gt_locations)}개 포인트")
else:
    st.sidebar.warning(f"⚠️ Episode {current_episode_id}의 GT 없음")

# start_rotation 파싱
start_rotation = item.get('start_rotation')
if start_rotation:
    x, y, z, w = start_rotation
    initial_heading = np.arctan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (y * y + z * z))
else:
    initial_heading = 0.0
    start_rotation = [0, 0, 0, 1]

# Navigable points 옵션
st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ 설정")
show_nav_points = st.sidebar.checkbox("Navigable Points 표시", value=st.session_state.show_nav_points)
st.session_state.show_nav_points = show_nav_points

show_generated_path = st.sidebar.checkbox("생성된 GT Path 표시", value=True)
show_gt_path = st.sidebar.checkbox("GT Path (gt.json) 표시", value=True)
lock_start_pos = st.sidebar.checkbox("🔒 시작 위치 고정", value=st.session_state.lock_start_pos,
                                     help="체크 시 Waypoint 1번이 에피소드 시작 위치로 고정됩니다.")
st.session_state.lock_start_pos = lock_start_pos

if show_nav_points and st.session_state.nav_points is None:
    with st.spinner("Navigable points 로딩 중..."):
        st.session_state.nav_points = get_navigable_points_from_gt(sim, None, filtered_data)
        st.sidebar.success("{}개 points 로드됨".format(len(st.session_state.nav_points)))

# ==========================================
# 레이아웃 - 사이드바에 컨트롤, 메인에 맵 전체
# ==========================================

# ── 사이드바: 시작 위치 / GT 정보 ────────────────────────────
start_pos = item.get('start_position')
if start_pos:
    if not st.session_state.first_waypoint_set:
        st.session_state.waypoints = [np.array(start_pos)]
        st.session_state.first_waypoint_set = True
    elif lock_start_pos:
        # 고정 ON: 항상 시작점을 첫 번째 waypoint로 유지
        if len(st.session_state.waypoints) == 0:
            st.session_state.waypoints = [np.array(start_pos)]
        else:
            st.session_state.waypoints[0] = np.array(start_pos)
else:
    st.sidebar.warning("start_position 없음")
    start_pos = [0, 0.25, 0]

st.sidebar.markdown("---")
st.sidebar.subheader("📍 시작 위치")
if start_pos:
    st.sidebar.caption(f"X: {start_pos[0]:.2f}  Y: {start_pos[1]:.2f}  Z: {start_pos[2]:.2f}")
if start_rotation:
    x, y, z, w = start_rotation
    heading_deg = np.rad2deg(np.arctan2(2.0*(w*y+x*z), 1.0-2.0*(y*y+z*z)))
    st.sidebar.caption(f"Heading: {heading_deg:.1f}°  Q:[{x:.2f},{y:.2f},{z:.2f},{w:.2f}]")

if current_gt_locations is not None:
    st.sidebar.markdown("---")
    st.sidebar.subheader("📂 GT Path (gt.json)")
    st.sidebar.caption(f"포인트 수: **{len(current_gt_locations)}**")

# ── 사이드바: 사용법 ──────────────────────────────────────────
st.sidebar.markdown("---")
_lock_hint = "🔒 Waypoint 1 = 시작점(고정)" if lock_start_pos else "🔓 Waypoint 1 자유 편집 가능"
st.sidebar.info(f"👆 맵 클릭 → Waypoint 추가 → GT Path 생성\n\n{_lock_hint}\n✅ Habitat v0.1.4 GreedyGeodesicFollower\n📐 Turn 15°, Forward 0.25m")

# ── 사이드바: Goal Points ─────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Goal Points ({})".format(len(st.session_state.waypoints)))
for i, wp in enumerate(st.session_state.waypoints):
    s_col1, s_col2 = st.sidebar.columns([3, 1])
    with s_col1:
        prefix = "🔒 " if (i == 0 and lock_start_pos) else ""
        if st.sidebar.button(
            "{}{}.  [{:.2f},{:.2f},{:.2f}]".format(prefix, i+1, wp[0], wp[1], wp[2]),
            key="select_{}".format(i)
        ):
            st.session_state.selected_waypoint_idx = i
            st.experimental_rerun()
    with s_col2:
        if i == 0 and lock_start_pos:
            st.sidebar.caption("시작")
        else:
            if st.sidebar.button("🗑️", key="del_{}".format(i)):
                st.session_state.waypoints.pop(i)
                st.session_state.selected_waypoint_idx = max(0, len(st.session_state.waypoints)-1)
                st.experimental_rerun()

st.sidebar.markdown("---")
sb_col1, sb_col2 = st.sidebar.columns(2)
with sb_col1:
    if st.sidebar.button("🔄 Reset"):
        st.session_state.waypoints = [np.array(start_pos)]
        st.session_state.selected_waypoint_idx = 0
        st.session_state.gt_path_data = None
        st.experimental_rerun()
with sb_col2:
    if st.sidebar.button("📥 Load Ref Path"):
        ref_path = item.get('reference_path')
        if ref_path and len(ref_path) > 0:
            st.session_state.waypoints = [np.array(wp) for wp in ref_path]
            st.session_state.selected_waypoint_idx = 0
            st.sidebar.success(f"✅ {len(ref_path)}개 로드됨!")
            st.experimental_rerun()
        else:
            st.sidebar.warning("Reference path 없음")

if st.sidebar.button("✨ Generate GT Path", type="primary"):
    if len(st.session_state.waypoints) >= 2:
        try:
            with st.spinner("GT Path 생성 중... (v0.1.4 GreedyGeodesicFollower)"):
                builder = GTPathBuilder(sim, goal_radius=0.5)
                # 잠금 OFF면 waypoints[0]을 시작 위치로 사용
                effective_start = list(st.session_state.waypoints[0]) if not lock_start_pos else start_pos
                effective_rotation = start_rotation  # rotation은 에피소드 기준 유지
                actual_goals = st.session_state.waypoints[1:]
                gt_path_result = builder.build_from_waypoints(
                    start_position=effective_start,
                    start_rotation=effective_rotation,
                    goal_positions=actual_goals
                )
                st.session_state.gt_path_data = gt_path_result
                st.sidebar.success("✅ GT Path 생성 완료!")
                st.experimental_rerun()
        except ValueError as e:
            st.sidebar.error("생성 실패: {}".format(str(e)))
        except Exception as e:
            st.sidebar.error("생성 실패: {}".format(str(e)))
            import traceback
            st.sidebar.code(traceback.format_exc())
    else:
        st.sidebar.warning("최소 2개 goal point 필요")

# ── 사이드바: 생성된 Path 정보 ───────────────────────────────
if st.session_state.gt_path_data is not None:
    gt_data = st.session_state.gt_path_data
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 생성된 Path 정보")
    m1, m2 = st.sidebar.columns(2)
    m1.metric("Locations", len(gt_data['locations']))
    m1.metric("Actions", len(gt_data['actions']))
    m2.metric("Forward", gt_data['forward_steps'])
    m2.metric("Turns", "L:{} R:{}".format(gt_data['actions'].count(2), gt_data['actions'].count(3)))

    if 'waypoint_matches' in gt_data:
        st.sidebar.markdown("---")
        st.sidebar.subheader("🎯 Waypoint 도달 검증")
        for match in gt_data['waypoint_matches']:
            dist = match['distance']
            icon = "🟢" if dist < 0.2 else ("🟡" if dist < 0.5 else "🔴")
            st.sidebar.write(f"{icon} WP {match['waypoint_idx']}: {dist:.3f}m")

    st.sidebar.markdown("---")
    st.sidebar.subheader("💾 저장")
    st.sidebar.info(f"Episode ID: **{current_episode_id}**")
    save_option = st.sidebar.radio("저장 방식:", ["단일 저장", "기존 파일에 추가"], key="save_option")

    if save_option == "단일 저장":
        save_episode_id = st.sidebar.text_input("Episode ID:", value=str(current_episode_id), key="save_single_id")
        # trajectory_id 선택
        _orig_traj = item.get('trajectory_id', '')
        _traj_mode = st.sidebar.radio("trajectory_id:", ["기존 사용", "새로 지정"], key="save_single_traj_mode", horizontal=True)
        if _traj_mode == "기존 사용":
            save_single_traj_id = st.sidebar.number_input("(기존)", value=int(_orig_traj) if _orig_traj != '' else 0, step=1, key="save_single_traj_orig", disabled=True)
            save_single_traj_id = int(_orig_traj) if _orig_traj != '' else None
        else:
            save_single_traj_id = st.sidebar.number_input("새 trajectory_id (146414~):", value=146414, min_value=146414, step=1, key="save_single_traj_new")
        if st.sidebar.button("💾 저장", key="save_single"):
            # ── (1) gt_path JSON ─────────────────────────────────────
            output = {save_episode_id: {
                'locations': gt_data['locations'][:-1],
                'actions': gt_data['actions'],
                'forward_steps': gt_data['forward_steps']
            }}
            save_path = "/data/kyungjun/VLN/ETP-R1/my_tools/data/gt_path_{}.json.gz".format(save_episode_id)
            with gzip.open(save_path, 'wt', encoding='utf-8') as f:
                json.dump(output, f, indent=2)

            # ── (2) goal position json.gz ─────────────────────────────
            goal_episode = build_goal_episode(
                item, save_episode_id, gt_data,
                st.session_state.custom_instruction, sim,
                waypoints=st.session_state.waypoints,
                trajectory_id=save_single_traj_id
            )
            goal_path = "/data/kyungjun/VLN/ETP-R1/my_tools/data/{}.json.gz".format(save_episode_id)
            with gzip.open(goal_path, 'wt', encoding='utf-8') as f:
                json.dump({'episodes': [goal_episode]}, f)

            st.sidebar.success("저장 완료:\n① {}\n② {}".format(save_path, goal_path))
    else:
        base_filename = st.sidebar.text_input("파일명:", value="all_episodes", key="save_multi_filename")
        save_path = "/data/kyungjun/VLN/ETP-R1/my_tools/data/gt_path_{}.json.gz".format(base_filename)
        goal_path = "/data/kyungjun/VLN/ETP-R1/my_tools/data/{}.json.gz".format(base_filename)

        st.sidebar.caption(f"대기 중: {len(st.session_state.pending_instructions)}개 (Instruction 편집 섹션에서 추가)")

        # trajectory_id는 같은 GT path를 공유하는 모든 에피소드에 공통 적용
        _orig_traj_all = item.get('trajectory_id', '')
        _traj_mode_all = st.sidebar.radio("trajectory_id:", ["기존 사용", "새로 지정"], key="save_all_traj_mode", horizontal=True)
        if _traj_mode_all == "기존 사용":
            _save_all_traj_id = int(_orig_traj_all) if _orig_traj_all != '' else None
            st.sidebar.caption(f"trajectory_id: {_save_all_traj_id}")
        else:
            _save_all_traj_id = st.sidebar.number_input("새 trajectory_id (146414~):", value=146414, min_value=146414, step=1, key="save_all_traj_new")

        if st.session_state.pending_instructions:
            if st.sidebar.button("💾 전체 저장", key="save_append_all", type="primary"):
                # ── (1) gt_path JSON 누적 ──────────────────────────
                existing_data = {}
                if os.path.exists(save_path):
                    with gzip.open(save_path, 'rt', encoding='utf-8') as f:
                        existing_data = json.load(f)

                for _pitem in st.session_state.pending_instructions:
                    existing_data[_pitem['episode_id']] = {
                        'locations': gt_data['locations'][:-1],
                        'actions': gt_data['actions'],
                        'forward_steps': gt_data['forward_steps']
                    }
                with gzip.open(save_path, 'wt', encoding='utf-8') as f:
                    json.dump(existing_data, f, indent=2)

                # ── (2) goal position json.gz 누적 ─────────────────
                existing_goal_episodes = []
                if os.path.exists(goal_path):
                    with gzip.open(goal_path, 'rt', encoding='utf-8') as f:
                        prev = json.load(f)
                    existing_goal_episodes = prev.get('episodes', [])
                    # 같은 episode_id는 덮어쓰기
                    pending_ep_ids = {str(p['episode_id']) for p in st.session_state.pending_instructions}
                    existing_goal_episodes = [
                        e for e in existing_goal_episodes
                        if str(e.get('episode_id', e.get('id'))) not in pending_ep_ids
                    ]

                for _pitem in st.session_state.pending_instructions:
                    goal_episode = build_goal_episode(
                        item, _pitem['episode_id'], gt_data,
                        _pitem['instruction'], sim,
                        waypoints=st.session_state.waypoints,
                        trajectory_id=_save_all_traj_id
                    )
                    existing_goal_episodes.append(goal_episode)

                with gzip.open(goal_path, 'wt', encoding='utf-8') as f:
                    json.dump({'episodes': existing_goal_episodes}, f)

                st.sidebar.success("저장 완료 (총 {}개 에피소드):\n① {}\n② {}".format(
                    len(existing_data), save_path, goal_path))
                st.session_state.pending_instructions = []
                st.experimental_rerun()
        else:
            st.sidebar.info("Instruction 편집 섹션(메인 화면)에서 항목을 추가하세요.")

# ==========================================
# 메인: 맵 전체 너비
# ==========================================
st.subheader("🗺️ Top-down Map")

# ── Instruction 편집 (Top-down Map 위에) ───────────────────────────
_all_instrs = []
for _ep in filtered_data:
    _instr_obj = _ep.get('instruction')
    if isinstance(_instr_obj, dict):
        _txt = _instr_obj.get('instruction_text', '').strip()
    elif isinstance(_instr_obj, str):
        _txt = _instr_obj.strip()
    else:
        _txt = ''
    _eid = str(_ep.get('episode_id', _ep.get('id', '')))
    if _txt:
        _all_instrs.append((_eid, _txt))

with st.expander("💬 Instruction 편집", expanded=bool(st.session_state.custom_instruction)):
    _instr_col1, _instr_col2 = st.columns([1, 3])
    with _instr_col1:
        instr_mode = st.radio(
            "입력 방식",
            ["기존 선택", "직접 입력"],
            key="instr_mode_radio",
            label_visibility="collapsed",
        )
    with _instr_col2:
        if instr_mode == "기존 선택":
            if _all_instrs:
                _instr_options = [f"Ep {eid}: {txt[:80]}…" if len(txt) > 80 else f"Ep {eid}: {txt}"
                                  for eid, txt in _all_instrs]
                # 현재 에피소드가 있으면 해당 인덱스로 기본 선택
                _default_sel = 0
                for _i, (_eid, _) in enumerate(_all_instrs):
                    if _eid == ep_id_str:
                        _default_sel = _i
                        break
                _sel_idx = st.selectbox(
                    "씬의 Instruction 선택",
                    range(len(_instr_options)),
                    index=_default_sel,
                    format_func=lambda i: _instr_options[i],
                    key="instr_select_box",
                    label_visibility="collapsed",
                )
                _selected_txt = _all_instrs[_sel_idx][1]
                st.caption(f"📝 {_selected_txt}")
                if st.button("✅ 이 Instruction 사용", key="apply_instr_btn"):
                    st.session_state.custom_instruction = _selected_txt
                    st.experimental_rerun()
            else:
                st.warning("씬에 Instruction이 없습니다.")
        else:
            _new_instr = st.text_area(
                "Instruction 입력",
                value=st.session_state.custom_instruction,
                height=80,
                key="instr_text_area",
                placeholder="나는 거실을 지나 왼쪽으로 돌았다...",
                label_visibility="collapsed",
            )
            if _new_instr != st.session_state.custom_instruction:
                st.session_state.custom_instruction = _new_instr

    if st.session_state.custom_instruction:
        _preview = st.session_state.custom_instruction
        st.success(f"✅ {_preview[:120]}…" if len(_preview) > 120 else f"✅ {_preview}")
    else:
        st.info("⚠️ 설정되지 않으면 저장 시 원본 에피소드 instruction이 유지됩니다.")

    st.markdown("---")
    st.markdown("**📋 Instruction 목록에 추가** (나머지 필드는 현재 GT path 공유)")
    _pend_ep_id = st.text_input(
        "Episode ID",
        value=str(current_episode_id),
        key="pend_ep_id_input",
    )
    if st.button("📋 목록에 추가", key="add_to_pending"):
        _instr_to_add = st.session_state.custom_instruction
        if _instr_to_add.strip():
            st.session_state.pending_instructions.append({
                'episode_id': _pend_ep_id,
                'instruction': _instr_to_add.strip(),
            })
            st.experimental_rerun()
        else:
            st.warning("Instruction을 먼저 설정하세요.")

    if st.session_state.pending_instructions:
        st.markdown(f"**대기 중: {len(st.session_state.pending_instructions)}개**")
        for _pi, _pitem in enumerate(st.session_state.pending_instructions):
            _pcols = st.columns([5, 1])
            _short = _pitem['instruction'][:60] + ('…' if len(_pitem['instruction']) > 60 else '')
            _pcols[0].caption(f"Ep {_pitem['episode_id']}: {_short}")
            if _pcols[1].button("🗑️", key=f"del_pending_{_pi}"):
                st.session_state.pending_instructions.pop(_pi)
                st.experimental_rerun()
        if st.button("🗑️ 전체 초기화", key="clear_pending"):
            st.session_state.pending_instructions = []
            st.experimental_rerun()
    else:
        st.caption("목록이 비어있습니다.")

# ── 높이 범위 계산 ────────────────────────────────────────────
bounds = sim.pathfinder.get_bounds()
if isinstance(bounds[0], np.ndarray):
    y_min, y_max = float(bounds[0][1]), float(bounds[1][1])
else:
    y_min, y_max = float(bounds[0].y), float(bounds[1].y)

if current_gt_locations and len(current_gt_locations) > 0:
    episode_height = float(np.mean([p[1] for p in current_gt_locations]))
else:
    ref_path = item.get('gt_path') or item.get('reference_path')
    if ref_path and len(ref_path) > 0:
        episode_height = float(np.mean([p[1] for p in ref_path]))
    else:
        episode_height = float(start_pos[1]) if start_pos else 0.25

if 'map_height' not in st.session_state:
    st.session_state.map_height = episode_height
if st.session_state.get('_last_ep_for_height') != current_episode_id:
    st.session_state.map_height = episode_height
    st.session_state['_last_ep_for_height'] = current_episode_id

h_col1, h_col2 = st.columns([6, 1])
with h_col1:
    map_height = st.slider(
        "🏢 맵 높이 (Y축)",
        min_value=round(y_min, 2),
        max_value=round(y_max, 2),
        value=round(float(st.session_state.map_height), 2),
        step=0.05,
        key="map_height_slider",
        help=f"씬 전체 Y 범위: {y_min:.2f} ~ {y_max:.2f}m"
    )
    st.session_state.map_height = map_height
with h_col2:
    st.write("")
    st.write("")
    if st.button("📍 에피소드 높이로", key="reset_height"):
        st.session_state.map_height = episode_height
        st.experimental_rerun()

st.caption(
    f"현재 높이: **{map_height:.2f}m** | 에피소드 기준: **{episode_height:.2f}m** | 씬 범위: {y_min:.2f} ~ {y_max:.2f}m"
)

td_map = get_topdown_map(sim, map_height)
color_map = np.where(td_map > 0, 0, 255).astype(np.uint8)
color_map = cv2.cvtColor(color_map, cv2.COLOR_GRAY2RGB)

# 렌더링 직전 세션 스테이트 재보장
_init_session_state()

# Navigable points
if show_nav_points and st.session_state.nav_points is not None:
    for nav_pt in st.session_state.nav_points:
        gx, gy = point_to_grid(sim, nav_pt)
        cv2.circle(color_map, (gx, gy), 2, (200, 200, 255), -1)

# GT Path (gt.json)
if show_gt_path and current_gt_locations is not None and len(current_gt_locations) > 0:
    gt_loc_pts = [point_to_grid(sim, p) for p in current_gt_locations]
    for i in range(len(gt_loc_pts) - 1):
        cv2.line(color_map, gt_loc_pts[i], gt_loc_pts[i+1], (100, 180, 255), 2)
    if gt_loc_pts:
        cv2.circle(color_map, gt_loc_pts[0], 6, (0, 220, 255), -1)
    if len(gt_loc_pts) > 1:
        cv2.circle(color_map, gt_loc_pts[-1], 6, (0, 80, 255), -1)

# 생성된 GT Path (주황색)
if show_generated_path and st.session_state.gt_path_data is not None:
    gen_pts = [point_to_grid(sim, np.array(loc)) for loc in st.session_state.gt_path_data['locations']]
    for i in range(len(gen_pts) - 1):
        cv2.line(color_map, gen_pts[i], gen_pts[i+1], (255, 165, 0), 2)
    if gen_pts:
        cv2.circle(color_map, gen_pts[0], 6, (255, 0, 255), -1)
        cv2.circle(color_map, gen_pts[-1], 6, (0, 255, 255), -1)

# Waypoints (초록)
if len(st.session_state.waypoints) > 0:
    goal_pts = [point_to_grid(sim, p) for p in st.session_state.waypoints]
    for i in range(len(goal_pts) - 1):
        cv2.line(color_map, goal_pts[i], goal_pts[i+1], (0, 255, 0), 1, cv2.LINE_AA)
    for i, pt in enumerate(goal_pts):
        if i == 0:
            cv2.circle(color_map, pt, 8, (255, 0, 0), -1)
        elif i == len(goal_pts) - 1:
            cv2.circle(color_map, pt, 6, (0, 0, 255), -1)
        elif i == st.session_state.selected_waypoint_idx:
            cv2.circle(color_map, pt, 6, (255, 255, 0), -1)
        else:
            cv2.circle(color_map, pt, 4, (0, 255, 0), -1)

value = streamlit_image_coordinates(
    Image.fromarray(color_map),
    key="map_{}".format(current_episode_id)
)

if value is not None:
    current_click = (value["x"], value["y"])
    if st.session_state.last_click != current_click:
        st.session_state.last_click = current_click

    if st.session_state.last_click is not None:
        clicked_x, clicked_y = st.session_state.last_click
        clicked_3d = grid_to_point(sim, clicked_x, clicked_y, map_height)

        # ── Waypoint 근접 감지 (15px 이내면 파노라마 선택) ──────────
        CLICK_RADIUS_PX = 15
        nearest_wp_idx = None
        nearest_wp_dist = float('inf')
        if len(st.session_state.waypoints) > 0:
            goal_pts_check = [point_to_grid(sim, p) for p in st.session_state.waypoints]
            for idx, (gx, gy) in enumerate(goal_pts_check):
                d = ((clicked_x - gx) ** 2 + (clicked_y - gy) ** 2) ** 0.5
                if d < nearest_wp_dist:
                    nearest_wp_dist = d
                    nearest_wp_idx = idx

        # 클릭 위치를 파노라마 위치로 저장 + 자동 렌더링
        if st.session_state.pano_click_position != list(clicked_3d):
            st.session_state.pano_click_position = list(clicked_3d)
            st.session_state.pano_auto_render = True
            st.experimental_rerun()

        if nearest_wp_dist <= CLICK_RADIUS_PX:
            # 기존 waypoint 클릭
            st.info(
                f"🔍 Waypoint {nearest_wp_idx + 1} 위치 "
                f"[{st.session_state.waypoints[nearest_wp_idx][0]:.2f}, "
                f"{st.session_state.waypoints[nearest_wp_idx][1]:.2f}, "
                f"{st.session_state.waypoints[nearest_wp_idx][2]:.2f}]"
            )
        else:
            # 빈 공간 클릭 → waypoint 추가 또는 시작점 변경
            st.info(f"📍 클릭 위치: [{clicked_3d[0]:.2f}, {clicked_3d[1]:.2f}, {clicked_3d[2]:.2f}]")
            if st.button("➕ Waypoint 추가", key="add_waypoint_btn"):
                st.session_state.waypoints.append(clicked_3d)
                st.session_state.selected_waypoint_idx = len(st.session_state.waypoints) - 1
                st.experimental_rerun()
            if not lock_start_pos:
                if st.button("🚩 시작점으로 설정", key="set_start_btn"):
                    if len(st.session_state.waypoints) == 0:
                        st.session_state.waypoints = [clicked_3d]
                    else:
                        st.session_state.waypoints[0] = clicked_3d
                    st.session_state.selected_waypoint_idx = 0
                    st.experimental_rerun()

st.caption(
    "**빨강(큰)**: 시작점 | **하늘색선**: GT Path (gt.json) | "
    "**초록**: Waypoints | **주황**: 생성된 Path"
)

if st.session_state.gt_path_data is not None:
    with st.expander("📄 생성된 Path JSON 미리보기"):
        preview = {
            "locations": st.session_state.gt_path_data['locations'][:5] + ["..."],
            "actions": st.session_state.gt_path_data['actions'][:15] + ["..."],
            "forward_steps": st.session_state.gt_path_data['forward_steps']
        }
        st.json(preview)

if current_gt_locations is not None:
    with st.expander("📄 GT Path (gt.json) 미리보기"):
        preview_locs = current_gt_locations[:5] + (["..."] if len(current_gt_locations) > 5 else [])
        st.json({"episode_id": str(current_episode_id), "locations_preview": preview_locs, "total": len(current_gt_locations)})

# ==========================================
# 360° 파노라마 뷰
# ==========================================
st.markdown("---")
st.subheader("🌐 360° 파노라마 뷰")

# 파노라마 렌더링 위치: 맵 클릭 위치 우선, 없으면 시작점
if st.session_state.pano_click_position is not None:
    pano_position = st.session_state.pano_click_position
else:
    pano_position = list(start_pos)

pano_col1, pano_col2 = st.columns([4, 1])
with pano_col1:
    st.caption(
        f"📍 현재 위치: [{pano_position[0]:.2f}, {pano_position[1]:.2f}, {pano_position[2]:.2f}]  "
        "— 맵을 클릭하면 해당 위치 파노라마가 바로 렌더링됩니다"
    )
with pano_col2:
    render_btn = st.button("🖼️ 파노라마 렌더링", key="render_pano_btn", type="primary")

# 헤딩 슬라이더
pano_heading_deg = st.slider(
    "📐 카메라 헤딩 (°)",
    min_value=-180,
    max_value=180,
    value=int(np.rad2deg(initial_heading)),
    step=5,
    key="pano_heading_slider",
    help="agent의 정면 방향(yaw)을 조정합니다. 4방향 카메라 전체가 같이 회전합니다."
)
pano_heading_rad = np.deg2rad(pano_heading_deg)

# 맵 클릭으로 설정된 자동 렌더링 플래그
map_click_render = st.session_state.pano_auto_render
if map_click_render:
    st.session_state.pano_auto_render = False

if render_btn or map_click_render:
    with st.spinner(f"파노라마 렌더링 중... [{pano_position[0]:.2f}, {pano_position[1]:.2f}, {pano_position[2]:.2f}]"):
        try:
            pano_img = render_panorama_subprocess(
                SCAN_ID, SCENE_ROOT, pano_position, heading_rad=pano_heading_rad
            )
            st.image(
                pano_img,
                caption=(
                    f"[{pano_position[0]:.2f}, {pano_position[1]:.2f}, {pano_position[2]:.2f}]  "
                    f"| Heading: {pano_heading_deg}°"
                ),
                use_column_width=True,
            )
            st.caption("🔄 좌→우: 정면(Front) | 우측(Right) | 후면(Back) | 좌측(Left)  — 각 90° FOV 스티칭")
        except Exception as e:
            st.error(f"파노라마 렌더링 실패: {e}")
            import traceback
            st.code(traceback.format_exc())
else:
    st.info("👆 맵을 클릭하면 해당 위치의 파노라마가 바로 렌더링됩니다.")

# ==========================================
# 씬 전체 GT Paths 지도
# ==========================================
st.markdown("---")
st.subheader(f"🗺️ Scene '{SCAN_ID}' 전체 GT Paths (중복 제외)")

def collect_scene_gt_paths(filtered_data, gt_data_all, episode_id_to_data):
    """
    현재 씬 에피소드들의 GT path를 수집.
    동일 경로(좌표 중복)는 하나로 합치되, 해당 경로에 속한
    모든 episode_id + instruction 목록을 함께 보존.
    """
    path_key_to_info = {}   # path_key → info dict (순서 유지용 list로 관리)
    ordered_keys = []

    for ep in filtered_data:
        ep_id = str(ep.get('episode_id', ep.get('id', '')))
        if ep_id not in gt_data_all:
            continue
        gt_entry = gt_data_all[ep_id]
        if isinstance(gt_entry, dict):
            locs = gt_entry.get('locations')
        elif isinstance(gt_entry, list):
            locs = gt_entry
        else:
            locs = None

        if not locs or len(locs) == 0:
            continue

        path_key = tuple(
            (round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2))
            for p in locs
        )

        # instruction 추출
        raw_ep = episode_id_to_data.get(int(ep_id) if ep_id.isdigit() else ep_id) \
                 or episode_id_to_data.get(ep_id)
        instruction_text = ""
        if raw_ep:
            instr = raw_ep.get('instruction')
            if isinstance(instr, dict):
                instruction_text = instr.get('instruction_text', '')
            elif isinstance(instr, str):
                instruction_text = instr

        if path_key not in path_key_to_info:
            ordered_keys.append(path_key)
            path_key_to_info[path_key] = {
                'locations': locs,
                'episode_ids': [],       # 이 경로 공유하는 모든 episode id
                'instructions': [],      # [(ep_id, instruction_text), ...]
            }
        path_key_to_info[path_key]['episode_ids'].append(ep_id)
        if instruction_text:
            path_key_to_info[path_key]['instructions'].append((ep_id, instruction_text))

    return [path_key_to_info[k] for k in ordered_keys]

with st.spinner("씬 전체 GT Paths 로딩 중..."):
    scene_gt_paths = collect_scene_gt_paths(filtered_data, gt_data_all, episode_id_to_data)

n_with_gt = len([e for e in filtered_data if str(e.get('episode_id', e.get('id', ''))) in gt_data_all])
st.caption(
    f"총 에피소드 수: **{len(filtered_data)}** | GT 있는 에피소드: **{n_with_gt}** | "
    f"중복 제외 고유 경로: **{len(scene_gt_paths)}**"
)

if scene_gt_paths:
    base_td_map = get_topdown_map(sim, map_height)
    base_gray   = np.where(base_td_map > 0, 0, 255).astype(np.uint8)

    COLS_PER_ROW = 3

    def render_full_path_map(base_gray, pts, is_current=False):
        """전체 지도에 단일 경로만 그린 이미지 반환."""
        cmap = cv2.cvtColor(base_gray.copy(), cv2.COLOR_GRAY2RGB)
        line_color  = (0, 200, 255) if is_current else (255, 165, 50)
        thickness   = 3 if is_current else 2
        for i in range(len(pts) - 1):
            cv2.line(cmap, pts[i], pts[i+1], line_color, thickness)
        if pts:
            cv2.circle(cmap, pts[0],  6, (0, 220, 80),  -1)   # 시작: 초록
        if len(pts) > 1:
            cv2.circle(cmap, pts[-1], 6, (220, 60,  0),  -1)   # 끝: 주황
        return cmap

    rows = [scene_gt_paths[i:i+COLS_PER_ROW] for i in range(0, len(scene_gt_paths), COLS_PER_ROW)]
    for row_paths in rows:
        cols = st.columns(COLS_PER_ROW)
        for col, path_info in zip(cols, row_paths):
            locs        = path_info['locations']
            ep_ids      = path_info['episode_ids']      # 이 경로에 속한 모든 ep id
            instrs      = path_info['instructions']     # [(ep_id, text), ...]
            pts         = [point_to_grid(sim, p) for p in locs]
            is_cur      = ep_id_str in ep_ids

            with col:
                prefix = "⭐ " if is_cur else ""
                ep_label = ", ".join(ep_ids) if len(ep_ids) <= 4 else f"{ep_ids[0]}… ({len(ep_ids)}개)"
                st.markdown(f"**{prefix}Ep {ep_label}** · {len(locs)} pts")

                # ── Instructions (같은 경로 공유하는 모든 것 표시) ──
                if instrs:
                    with st.expander(f"📝 Instructions ({len(instrs)}개)", expanded=is_cur):
                        for i_ep_id, i_text in instrs:
                            cur_marker = " ⭐" if i_ep_id == ep_id_str else ""
                            st.markdown(f"**Ep {i_ep_id}{cur_marker}:** {i_text}")
                else:
                    st.caption("_instruction 없음_")

                # ── 지도 렌더링 ──────────────────────────────
                full_map = render_full_path_map(base_gray, pts, is_current=is_cur)
                st.image(Image.fromarray(full_map), use_column_width=True)
else:
    st.info(f"'{SCAN_ID}' 씬에 GT path 데이터가 없습니다.")