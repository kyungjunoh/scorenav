import textwrap
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Union

import habitat_sim
import numpy as np
import quaternion
import torch
from habitat.core.simulator import Simulator
from habitat.core.utils import try_cv2_import
from habitat.tasks.utils import cartesian_to_polar
from habitat.utils.geometry_utils import (
    quaternion_rotate_vector,
    quaternion_to_list,
)
from habitat.utils.visualizations import maps as habitat_maps
from habitat.utils.visualizations.utils import images_to_video
from habitat_baselines.common.tensorboard_utils import TensorboardWriter
from numpy import ndarray
from torch import Tensor

from habitat_extensions import maps
from habitat_baselines.common.baseline_registry import baseline_registry

cv2 = try_cv2_import()
obs_trans_to_eq = baseline_registry.get_obs_transformer("CubeMap2Equirect")
UUIDS_EQ = ['rgbback', 'rgbdown', 'rgbfront', 'rgbright', 'rgbleft', 'rgbup']
CUBE2EQ = obs_trans_to_eq(UUIDS_EQ, (224,448))


def observations_to_image(
    observation: Dict[str, Any], info: Dict[str, Any]
) -> ndarray:
    """Generate image of single frame from observation and info
    returned from a single environment step().

    Args:
        observation: observation returned from an environment step().
        info: info returned from an environment step().

    Returns:
        generated image of a single frame.
    """
    if "rgb" in observation and len(observation["rgb"].shape) == 4:
        return pano_observations_to_image(observation, info)
    elif "depth" in observation and len(observation["depth"].shape) == 4:
        return pano_observations_to_image(observation, info)

    egocentric_view = []
    observation_size = -1
    if "rgb" in observation:
        observation_size = observation["rgb"].shape[0]
        rgb = observation["rgb"][:, :, :3]
        egocentric_view.append(rgb)

    # draw depth map if observation has depth info. resize to rgb size.
    if "depth" in observation:
        if observation_size == -1:
            observation_size = observation["depth"].shape[0]
        depth_map = (observation["depth"].squeeze() * 255).astype(np.uint8)
        depth_map = np.stack([depth_map for _ in range(3)], axis=2)
        depth_map = cv2.resize(
            depth_map,
            dsize=(observation_size, observation_size),
            interpolation=cv2.INTER_CUBIC,
        )
        egocentric_view.append(depth_map)

    assert (
        len(egocentric_view) > 0
    ), "Expected at least one visual sensor enabled."
    egocentric_view = np.concatenate(egocentric_view, axis=1)

    frame = egocentric_view

    map_k = None
    if "top_down_map_vlnce" in info:
        map_k = "top_down_map_vlnce"
    elif "top_down_map" in info:
        map_k = "top_down_map"

    if map_k is not None:
        td_map = info[map_k]["map"]

        td_map = maps.colorize_topdown_map(
            td_map,
            info[map_k]["fog_of_war_mask"],
            fog_of_war_desat_amount=0.75,
        )
        td_map = habitat_maps.draw_agent(
            image=td_map,
            agent_center_coord=info[map_k]["agent_map_coord"],
            agent_rotation=info[map_k]["agent_angle"],
            agent_radius_px=min(td_map.shape[0:2]) // 24,
        )
        if td_map.shape[1] < td_map.shape[0]:
            td_map = np.rot90(td_map, 1)

        if td_map.shape[0] > td_map.shape[1]:
            td_map = np.rot90(td_map, 1)

        # scale top down map to align with rgb view
        old_h, old_w, _ = td_map.shape
        top_down_height = observation_size
        top_down_width = int(float(top_down_height) / old_h * old_w)
        # cv2 resize (dsize is width first)
        td_map = cv2.resize(
            td_map,
            (top_down_width, top_down_height),
            interpolation=cv2.INTER_CUBIC,
        )
        frame = np.concatenate((egocentric_view, td_map), axis=1)
    return frame


def pano_observations_to_image(
    observation: Dict[str, Any], info: Dict[str, Any]
) -> ndarray:
    """Creates a rudimentary frame for a panoramic observation. Includes RGB,
    depth, and a top-down map.
    TODO: create a visually-pleasing stitched panorama frame
    """
    pano_frame = []
    channels = None
    rgb = None
    if "rgb" in observation:
        cnt = observation["rgb"].shape[0]
        rgb = observation["rgb"][
            [*range(cnt // 2, cnt), *range(cnt // 2)], :, :, :
        ]
        channels = rgb.shape[3]
        vert_bar = np.ones((rgb.shape[1], 20, channels)) * 255
        rgb_frame = [rgb[0]]
        for i in range(1, rgb.shape[0]):
            rgb_frame.append(vert_bar)
            rgb_frame.append(rgb[i])
        pano_frame.append(np.concatenate(rgb_frame, axis=1))

    if "depth" in observation:
        cnt = observation["depth"].shape[0]
        observation["depth"] = observation["depth"][
            [*range(cnt // 2, cnt), *range(cnt // 2)], :, :, :
        ]
        if len(pano_frame) > 0:
            assert observation["depth"].shape[0] == rgb.shape[0]
            pano_frame.append(
                np.ones((20, pano_frame[0].shape[1], channels)) * 255
            )
            observation_size = rgb.shape[1:3]
        else:
            observation_size = observation["depth"].shape[1:3]

        vert_bar = np.ones((observation_size[0], 20, 3)) * 255

        depth = (observation["depth"].squeeze() * 255).astype(np.uint8)
        depth = np.stack([depth for _ in range(3)], axis=3)

        depth_frame = [
            cv2.resize(
                depth[0], dsize=observation_size, interpolation=cv2.INTER_CUBIC
            )
        ]
        for i in range(1, depth.shape[0]):
            depth_frame.append(vert_bar)
            depth_frame.append(
                cv2.resize(
                    depth[i],
                    dsize=observation_size,
                    interpolation=cv2.INTER_CUBIC,
                )
            )
        pano_frame.append(np.concatenate(depth_frame, axis=1))

    pano_frame = np.concatenate(pano_frame, axis=0)

    if "top_down_map_vlnce" in info:
        k = "top_down_map_vlnce"
    elif "top_down_map" in info:
        k = "top_down_map"
    else:
        k = None

    if k is not None:
        top_down_map = info[k]["map"]
        top_down_map = maps.colorize_topdown_map(
            top_down_map, info[k]["fog_of_war_mask"]
        )
        map_agent_pos = info[k]["agent_map_coord"]
        top_down_map = habitat_maps.draw_agent(
            image=top_down_map,
            agent_center_coord=map_agent_pos,
            agent_rotation=info[k]["agent_angle"],
            agent_radius_px=min(top_down_map.shape[0:2]) // 24,
        )
        if top_down_map.shape[1] < top_down_map.shape[0]:
            top_down_map = np.rot90(top_down_map, 1)

        if top_down_map.shape[0] > top_down_map.shape[1]:
            top_down_map = np.rot90(top_down_map, 1)

        # scale top down map to align with rgb view
        old_h, old_w, _ = top_down_map.shape
        top_down_width = pano_frame.shape[1] // 3
        top_down_height = int(top_down_width / old_w * old_h)

        top_down_map = cv2.resize(
            top_down_map,
            (top_down_width, top_down_height),
            interpolation=cv2.INTER_CUBIC,
        )
        white = (
            np.ones((top_down_height, pano_frame.shape[1] - top_down_width, 3))
            * 255
        )
        top_down_map = np.concatenate((white, top_down_map), axis=1)
        pano_frame = np.concatenate((pano_frame, top_down_map), axis=0)

    return pano_frame.astype(np.uint8)


def add_id_on_img(img: ndarray, txt_id: str) -> ndarray:
    img_height = img.shape[0]
    img_width = img.shape[1]
    white = np.ones((10, img.shape[1], 3)) * 255
    img = np.concatenate((img, white), axis=0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_size = 0.5
    thickness = 2
    text_width = cv2.getTextSize(txt_id, font, font_size, thickness)[0][0]
    start_width = int(img_width / 2 - text_width / 2)
    cv2.putText(
        img,
        txt_id,
        (start_width, img_height),
        font,
        font_size,
        (0, 0, 0),
        thickness,
        lineType=cv2.LINE_AA,
    )
    return img


def add_instruction_on_img(img: ndarray, text: str) -> None:
    font_size = 1.1
    thickness = 2
    font = cv2.FONT_HERSHEY_SIMPLEX

    char_size = cv2.getTextSize(" ", font, font_size, thickness)[0]
    wrapped_text = textwrap.wrap(
        text, width=int((img.shape[1] - 15) / char_size[0])
    )
    if len(wrapped_text) < 8:
        wrapped_text.insert(0, "")

    y = 0
    start_x = 15
    for line in wrapped_text:
        textsize = cv2.getTextSize(line, font, font_size, thickness)[0]
        y += textsize[1] + 25
        cv2.putText(
            img,
            line,
            (start_x, y),
            font,
            font_size,
            (0, 0, 0),
            thickness,
            lineType=cv2.LINE_AA,
        )


def add_step_stats_on_img(
    img: ndarray,
    offset: Optional[float] = None,
    offset_mode: Optional[float] = None,
    distance: Optional[float] = None,
    distance_mode: Optional[float] = None,
    append_above: bool = True,
) -> ndarray:
    h, w, c = img.shape
    font_size = 0.9
    thickness = 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    blank_image = (np.zeros(img.shape, dtype=np.uint8) + 1) * 255

    text = ""
    if offset is not None:
        if offset_mode is not None:
            text += f"  ofst/mode: {offset}/{offset_mode}"
        else:
            text += f"  ofst: {offset}"
    if distance is not None:
        if distance_mode is not None:
            text += f"  dist/mode: {distance}/{distance_mode}"
        else:
            text += f"  dist: {distance}"
    text = text.lstrip()
    if len(text) == 0:
        return img

    char_size = cv2.getTextSize(" ", font, font_size, thickness)[0]
    wrapped_text = textwrap.wrap(text, width=int(w / char_size[0]))

    y = 0
    max_width_to_center = max(
        [
            int(cv2.getTextSize(wt, font, font_size, thickness)[0][0] / 2)
            for wt in wrapped_text
        ]
    )
    start_x = int(img.shape[1] / 2) - max_width_to_center
    for line in wrapped_text:
        textsize = cv2.getTextSize(line, font, font_size, thickness)[0]
        y += textsize[1] + 40
        cv2.putText(
            blank_image,
            line,
            (start_x, y),
            font,
            font_size,
            (0, 0, 0),
            thickness,
            lineType=cv2.LINE_AA,
        )

    text_image = blank_image[0 : y + 20, 0:w]
    top = np.ones([30, img.shape[1], img.shape[2]], dtype=np.uint8) * 255
    text_image = np.concatenate((top, text_image), axis=0)

    img = (text_image, img) if append_above else (img, text_image)
    return np.concatenate(img, axis=0)


def add_prob_on_img(
    img: ndarray, probability: float, pano_selected: bool
) -> ndarray:
    img_height = img.shape[0]
    img_width = img.shape[1]
    white = np.ones((20, img.shape[1], 3)) * 255
    img = np.concatenate((img, white), axis=0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_size = 0.7
    thickness = 2 if pano_selected else 1
    text_width = cv2.getTextSize(probability, font, font_size, thickness)[0][0]
    start_width = int(img_width / 2 - text_width / 2)
    cv2.putText(
        img,
        probability,
        (start_width, img_height + 10),
        font,
        font_size,
        (0, 0, 0),
        thickness,
        lineType=cv2.LINE_AA,
    )
    return img


def add_stop_prob_on_img(img: ndarray, stop: float, selected: bool) -> ndarray:
    img_width = img.shape[1]
    txt = "stop: " + str(round(stop, 2))

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_size = 0.5
    thickness = 2 if selected else 1
    text_width = cv2.getTextSize(txt, font, font_size, thickness)[0][0]
    start_width = int(img_width / 2 - text_width / 2)
    cv2.putText(
        img,
        txt,
        (start_width, 20),
        font,
        font_size,
        (0, 0, 0),
        thickness,
        lineType=cv2.LINE_AA,
    )
    return img


def waypoint_observations_to_image(
    observation: Dict[str, Any],
    info: Dict[str, Any],
    pano_distribution: ndarray = None,
    agent_action_elements: Optional[Dict[str, float]] = None,
    agent_stop: bool = False,
    distribution_modes: Optional[Dict[str, float]] = None,
    predict_offset: bool = False,
    predict_distance: bool = False,
    agent_position: Optional[Tensor] = None,
    agent_heading: Optional[float] = None,
    oracle_action_elements: Optional[Dict[str, float]] = None,
    oracle_stop: bool = False,
    num_panos: int = 12,
):
    """Generates an image frame that combines an instruction, RGB observation,
    top down map, and waypoint variables.
    """
    preds_to_coords = lambda p, o, d: predictions_to_global_coordinates(
        p, o, d, agent_position, agent_heading, num_panos
    )

    offset = None
    offset_mode = None
    distance = None
    distance_mode = None
    oracle_waypoint = None
    waypoint = None

    if agent_action_elements is not None:
        p = agent_action_elements["pano"]
        o = agent_action_elements["offset"]
        d = agent_action_elements["distance"]
        if not agent_stop:
            waypoint = preds_to_coords(p, o, d).squeeze(0)
        if predict_offset:
            offset = round(o, 2)
            if distribution_modes is not None:
                offset_mode = round(distribution_modes["offset"], 2)
        if predict_distance:
            distance = round(d, 2)
            if distribution_modes is not None:
                distance_mode = round(distribution_modes["distance"], 2)

    if not oracle_stop and oracle_action_elements is not None:
        oracle_waypoint = preds_to_coords(
            oracle_action_elements["pano"],
            oracle_action_elements["offset"],
            oracle_action_elements["distance"],
        ).squeeze(0)

    frame = None
    frame_width = 2048
    if "rgb" in observation:
        rgb = [
            add_id_on_img(
                observation["rgb"][i][
                    :, 80 : (observation["rgb"][i].shape[1] - 80), :
                ],
                str(i),
            )
            for i in range(observation["rgb"].shape[0])
        ]
        rgb = [
            add_prob_on_img(
                f, str(round(p, 2)), i == agent_action_elements["pano"]
            )
            for i, (f, p) in enumerate(
                zip(rgb, pano_distribution[:-1].tolist())
            )
        ][::-1]
        rgb = rgb[6:] + rgb[:6]
        vertical_bar = np.ones((rgb[0].shape[0], 1, 3)) * 255
        for i in list(reversed(range(len(rgb) + 1))):
            rgb.insert(i, vertical_bar)

        rgb = np.concatenate(rgb, axis=1).astype(np.uint8)
        horizontal_bar = np.ones((10, rgb.shape[1], 3)) * 255

        stop_prob = add_stop_prob_on_img(
            np.ones((40, rgb.shape[1], rgb.shape[2])) * 255,
            pano_distribution[-1],
            pano_distribution.shape[0] == agent_action_elements["pano"] + 1,
        )
        rgb = np.concatenate(
            [horizontal_bar, rgb, stop_prob, horizontal_bar], axis=0
        ).astype(np.uint8)
        new_height = int((frame_width / rgb.shape[1]) * rgb.shape[0])
        frame = cv2.resize(
            rgb,
            (frame_width, new_height),
            interpolation=cv2.INTER_CUBIC,
        )
        frame = add_step_stats_on_img(
            frame,
            offset,
            offset_mode,
            distance,
            distance_mode,
        )

    map_info = info.get("top_down_map_vlnce")
    if map_info is not None:
        top_down_map = map_info["map"]
        meters_per_px = map_info["meters_per_px"]
        bounds = map_info["bounds"]
        map_agent_pos = map_info["agent_map_coord"]
        mask = map_info["fog_of_war_mask"]
        rotation = map_info["agent_angle"]

        if not agent_stop and agent_action_elements is not None:
            maps.draw_waypoint_prediction(
                top_down_map, waypoint, meters_per_px, bounds
            )
        if oracle_waypoint is not None:
            maps.draw_oracle_waypoint(
                top_down_map, oracle_waypoint, meters_per_px, bounds
            )

        top_down_map = maps.colorize_topdown_map(
            top_down_map, mask, fog_of_war_desat_amount=0.75
        )

        top_down_map = habitat_maps.draw_agent(
            image=top_down_map,
            agent_center_coord=map_agent_pos,
            agent_rotation=rotation,
            agent_radius_px=int(0.45 / meters_per_px),
        )

        if top_down_map.shape[1] < top_down_map.shape[0]:
            top_down_map = np.rot90(top_down_map, 1)

        if top_down_map.shape[0] > top_down_map.shape[1]:
            top_down_map = np.rot90(top_down_map, 1)

        # scale top down map
        old_h, old_w, _ = top_down_map.shape
        top_down_width = 512 if frame is None else frame_width / 2
        top_down_height = int(top_down_width / old_w * old_h)
        top_down_map = cv2.resize(
            top_down_map,
            (int(top_down_width), top_down_height),
            interpolation=cv2.INTER_CUBIC,
        )

        if frame is None:
            frame = top_down_map
        else:
            white = (
                np.ones(
                    (
                        top_down_map.shape[0],
                        frame.shape[1] - top_down_map.shape[1],
                        3,
                    )
                )
                * 255
            )
            add_instruction_on_img(white, observation["instruction_text"])
            map_and_inst = np.concatenate((white, top_down_map), axis=1)
            frame = np.concatenate((frame, map_and_inst), axis=0)

    return frame.astype(np.uint8)

def colorize_draw_agent_and_fit_to_height(
    info: Dict[str, Any], 
    output_height: int,
    vis_info: Dict,
    hide_goal: bool = False,
):
    r"""Given the output of the TopDownMap measure, colorizes the map, draws the agent,
    and fits to a desired output height

    :param info: The output of the TopDownMap measure
    :param output_height: The desired output height
    """
    # def _ang_dis_to_coord(
    #     ang, dis, current_position, current_heading
    # ):
    #     phi = (heading_from_quaternion(current_heading) + ang) % (2 * np.pi)
    #     x = current_position[0] - dis * np.sin(phi)
    #     z = current_position[-1] - dis * np.cos(phi)
    #     return [x, z]

    top_down_map = deepcopy(info["map"])

    # Optionally hide goal/target markers (e.g., for no-GT videos)
    # The underlying top-down map uses integer indicators before colorization.
    if hide_goal and isinstance(top_down_map, np.ndarray) and top_down_map.ndim == 2:
        try:
            top_down_map[top_down_map == maps.MAP_TARGET_POINT_INDICATOR] = maps.MAP_VALID_POINT
            top_down_map[top_down_map == maps.MAP_TARGET_BOUNDING_BOX] = maps.MAP_VALID_POINT
        except Exception:
            pass
    if vis_info and 'gt_path' in vis_info and vis_info['gt_path'] is not None:
        try:
            gt_path = vis_info['gt_path']
            meters_per_px = info["meters_per_px"]
            bounds = info["bounds"]

            # [수정] bounds가 딕셔너리인지 리스트인지 확인하여 min_x, min_z 추출
            min_x, min_z = 0.0, 0.0
            
            if isinstance(bounds, dict):
                # 딕셔너리인 경우: 'lower' 또는 'min' 키 확인
                if 'lower' in bounds:
                    min_x = bounds['lower'][0]
                    min_z = bounds['lower'][2]
                elif 'min' in bounds:
                    min_x = bounds['min'][0]
                    min_z = bounds['min'][2]
                else:
                    # 키를 모를 경우 디버깅용 출력
                    print(f"[DEBUG] Unknown bounds keys: {bounds.keys()}")
                    # 임시로 첫 번째 값을 사용 (에러 방지)
                    first_val = list(bounds.values())[0]
                    min_x = first_val[0]
                    min_z = first_val[2]
            else:
                # 리스트나 튜플인 경우 (기존 방식)
                min_x = bounds[0]
                min_z = bounds[2]

            path_pixels = []
            for loc in gt_path:
                # 좌표 변환: (x, z) 사용
                px = (loc[0] - min_x) / meters_per_px
                py = (loc[2] - min_z) / meters_per_px
                path_pixels.append([int(px), int(py)])

            # cv2.polylines를 위해 int32 numpy 배열로 변환
            # shape: (N, 1, 2) 혹은 (N, 2) -> polylines는 [pts] 리스트로 받음
            pts = np.array(path_pixels, dtype=np.int32)
            
            # 점이 2개 이상이어야 선을 그릴 수 있음
            if len(pts) > 1:
                # pts.reshape((-1, 1, 2)) # 필요시 reshape (보통 (N, 2)도 작동함)
                cv2.polylines(top_down_map, [pts], isClosed=False, color=(255, 0, 0), thickness=2)

        except Exception as e:
            # 에러 발생 시 원인과 bounds의 실제 값을 출력해서 디버깅
            print(f"Error drawing GT path: {e}")
            if 'bounds' in locals():
                print(f"DEBUG: bounds content: {bounds}")
            import traceback
            traceback.print_exc()

    if vis_info is not None:
        if 'nodes' in vis_info:
            for p in vis_info['nodes']:
                maps.draw_waypoint(top_down_map, p[[0,2]], info["meters_per_px"], info["bounds"], maps.NODE)
        if 'ghosts' in vis_info:
            for p in vis_info['ghosts']:
                maps.draw_waypoint(top_down_map, p[[0,2]], info["meters_per_px"], info["bounds"], maps.GHOST)
        # if 'teacher_ghost' in vis_info and vis_info['teacher_ghost'] is not None:
        #     maps.draw_waypoint(top_down_map, vis_info['teacher_ghost'][[0,2]], info["meters_per_px"], info["bounds"], maps.TEACHER_GHOST)
        if 'predict_ghost' in vis_info:
            maps.draw_waypoint(top_down_map, vis_info['predict_ghost'][[0,2]], info["meters_per_px"], info["bounds"], maps.PREDICT_GHOST)
        
    top_down_map = maps.colorize_topdown_map(
        top_down_map, info["fog_of_war_mask"]
    )
    if vis_info is not None and 'collisions' in vis_info:
        for item in vis_info['collisions']:
            try:
                # [수정] 데이터가 (좌표, 타입) 형태인지 확인하고 분리
                if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], str):
                    p, col_type = item
                else:
                    # 예전 방식 데이터(좌표만 있는 경우) 호환성 유지
                    p, col_type = item, "collision"

                # 좌표 변환
                point_2d = np.array([p[0], p[2]])
                
                # [수정] 타입에 따른 색상 설정
                if col_type == "sliding":
                    color = [148, 0, 211] # 보라색 (DarkViolet)
                else:
                    color = [0, 0, 0]     # 검은색 (기존 Collision)

                # 점 찍기
                maps.draw_waypoint(
                    top_down_map, 
                    point_2d, 
                    info["meters_per_px"], 
                    info["bounds"], 
                    color 
                )
            except Exception:
                pass
    
    map_agent_pos = info["agent_map_coord"]
    top_down_map = habitat_maps.draw_agent(
        image=top_down_map,
        agent_center_coord=map_agent_pos,
        agent_rotation=info["agent_angle"],
        agent_radius_px=min(top_down_map.shape[0:2]) // 64,
    )

    if top_down_map.shape[0] > top_down_map.shape[1]:
        top_down_map = np.rot90(top_down_map, 1)

    # scale top down map to align with rgb view
    old_h, old_w, _ = top_down_map.shape
    top_down_height = output_height
    top_down_width = int(float(top_down_height) / old_h * old_w)
    # cv2 resize (dsize is width first)
    top_down_map = cv2.resize(
        top_down_map,
        (top_down_width, top_down_height),
        interpolation=cv2.INTER_CUBIC,
    )

    return top_down_map

def append_text_to_image(image: np.ndarray, text: str):
    r"""Appends text underneath an image of size (height, width, channels).
    The returned image has white text on a black background. Uses textwrap to
    split long text into multiple lines.
    Args:
        image: the image to put text underneath
        text: a string to display
    Returns:
        A new image with text inserted underneath the input image
    """
    h, w, c = image.shape
    font_size = 0.5
    font_thickness = 1
    font = cv2.FONT_HERSHEY_SIMPLEX
    blank_image = np.zeros(image.shape, dtype=np.uint8)

    char_size = cv2.getTextSize(" ", font, font_size, font_thickness)[0]
    wrapped_text = textwrap.wrap(text, width=int(w / char_size[0]))

    y = 0
    for line in wrapped_text:
        textsize = cv2.getTextSize(line, font, font_size, font_thickness)[0]
        y += textsize[1] + 10
        x = 10
        cv2.putText(
            blank_image,
            line,
            (x, y),
            font,
            font_size,
            (255, 255, 255),
            font_thickness,
            lineType=cv2.LINE_AA,
        )
    text_image = blank_image[0 : y + 10, 0:w]
    final = np.concatenate((image, text_image), axis=0)
    return final

def planner_video_frame(
    observations,
    info,
    vis_info=None,
    map_k="top_down_map_vlnce",
):
    cube = {uuid: observations.pop(uuid) for uuid in UUIDS_EQ}
    cube = {k: torch.from_numpy(v).unsqueeze(0) for k,v in cube.items()}
    eq = CUBE2EQ(cube)
    rgb = eq['rgbback'][0].numpy().copy()

    top_down_map = colorize_draw_agent_and_fit_to_height(
        info[map_k], 
        rgb.shape[0], 
        vis_info,
    )
    frame = np.concatenate([rgb, top_down_map], axis=1)
    frame = cv2.copyMakeBorder(frame, 2,2,2,2, cv2.BORDER_CONSTANT, value=(0,0,0))
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    # frame = append_text_to_image(frame, observations["instruction"]["text"])
    topdown_only = cv2.cvtColor(top_down_map.copy(), cv2.COLOR_RGB2BGR)

    return frame, topdown_only

# utils.py

def navigator_video_frame(
    observations,
    info,
    vis_info=None,
    map_k="top_down_map_vlnce",
):
    # 큐브맵에서 파노라마(Equirectangular) 변환
    cube = {uuid: observations.pop(uuid) for uuid in UUIDS_EQ}
    cube = {k: torch.from_numpy(v).unsqueeze(0) for k,v in cube.items()}
    eq = CUBE2EQ(cube)
    
    # [중요] 여기서 파노라마 이미지를 복사해둡니다.
    rgb_pano = eq['rgbback'][0].numpy().copy()

    # Top-down map 생성 (GT path 포함)
    top_down_map = colorize_draw_agent_and_fit_to_height(
        info[map_k], 
        rgb_pano.shape[0], 
        vis_info,
    )

    # Top-down map 생성 (GT path 제외)
    vis_info_no_gt = {k: v for k, v in vis_info.items() if k != 'gt_path'} if vis_info else vis_info
    top_down_map_no_gt = colorize_draw_agent_and_fit_to_height(
        info[map_k],
        rgb_pano.shape[0],
        vis_info_no_gt,
        hide_goal=True,
    )

    # Top-down map 생성 (GT path + stop 위치 제외)
    # stop 위치는 보통 vis_info['predict_ghost']로 그려짐
    if vis_info:
        vis_info_no_gt_nostop = {
            k: v
            for k, v in vis_info.items()
            if k not in ("gt_path", "predict_ghost")
        }
    else:
        vis_info_no_gt_nostop = vis_info
    top_down_map_no_gt_nostop = colorize_draw_agent_and_fit_to_height(
        info[map_k],
        rgb_pano.shape[0],
        vis_info_no_gt_nostop,
        hide_goal=True,
    )
    
    # 기존: 프레임 합치기 및 텍스트 추가
    text = observations["instruction"]["text"]
    frame = np.concatenate([rgb_pano, top_down_map], axis=1)
    frame = append_text_to_image(frame, text)

    # GT path 없는 프레임 (top-down map 부분만 다름)
    frame_no_gt = np.concatenate([rgb_pano.copy(), top_down_map_no_gt], axis=1)
    frame_no_gt = append_text_to_image(frame_no_gt, text)

    # GT path + stop 위치 없는 프레임
    frame_no_gt_nostop = np.concatenate([rgb_pano.copy(), top_down_map_no_gt_nostop], axis=1)
    frame_no_gt_nostop = append_text_to_image(frame_no_gt_nostop, text)

    # 방향 화살표 + 텍스트: vis_info에 target_ang 또는 is_stop이 있으면 오버레이
    # if vis_info is not None and ('target_ang' in vis_info or vis_info.get('is_stop', False)):
    #     is_stop = vis_info.get('is_stop', False)
    #     target_ang = vis_info.get('target_ang', None)
    #     if target_ang is not None and target_ang > np.pi:
    #         target_ang -= 2 * np.pi

    #     # 텍스트 레이블 결정
    #     if is_stop:
    #         label, text_color = 'STOP', (0, 0, 255)
    #     elif target_ang is not None:
    #         ang_deg = abs(np.degrees(target_ang))
    #         if ang_deg < 5:
    #             label, text_color = 'FORWARD', (0, 255, 80)
    #         elif target_ang > 0:
    #             label, text_color = f'TURN LEFT {int(round(ang_deg))}deg', (0, 200, 255)
    #         else:
    #             label, text_color = f'TURN RIGHT {int(round(ang_deg))}deg', (0, 200, 255)
    #     else:
    #         label, text_color = None, None

    #     def _draw_overlay(img):
    #         h_img, w_img = img.shape[:2]
    #         font = cv2.FONT_HERSHEY_SIMPLEX
    #         font_scale = max(0.5, w_img / 640.0)
    #         thick = max(1, int(font_scale * 2))

    #         # 화살표 (STOP이 아닐 때만)
    #         if not is_stop and target_ang is not None:
    #             cx = w_img // 2
    #             cy = int(h_img * 0.82)
    #             arrow_len = min(w_img, h_img) // 10
    #             dx = int(-arrow_len * np.sin(target_ang))
    #             dy = int(-arrow_len * np.cos(target_ang))
    #             cv2.arrowedLine(img, (cx, cy), (cx + dx, cy + dy),
    #                             color=(0, 0, 0), thickness=7, tipLength=0.35, line_type=cv2.LINE_AA)
    #             cv2.arrowedLine(img, (cx, cy), (cx + dx, cy + dy),
    #                             color=(0, 255, 80), thickness=4, tipLength=0.35, line_type=cv2.LINE_AA)

    #         # 텍스트
    #         if label is not None:
    #             (tw, th), _ = cv2.getTextSize(label, font, font_scale, thick)
    #             tx, ty = (w_img - tw) // 2, int(h_img * 0.10) + th
    #             cv2.putText(img, label, (tx + 2, ty + 2), font, font_scale,
    #                         (0, 0, 0), thick + 2, cv2.LINE_AA)
    #             cv2.putText(img, label, (tx, ty), font, font_scale,
    #                         text_color, thick, cv2.LINE_AA)

        # # frame (video_frames용): 파노라마 영역에만 오버레이
        # _draw_overlay(frame[:, :rgb_pano.shape[1]])
        # # rgb_pano (pano_frames용)에도 동일하게 오버레이
        # _draw_overlay(rgb_pano)
        # # frame_no_gt (no_gt_video_frames용): 파노라마 영역에 동일한 오버레이
        # _draw_overlay(frame_no_gt[:, :rgb_pano.shape[1]])
        # # frame_no_gt_nostop: 파노라마 영역에 동일한 오버레이
        # _draw_overlay(frame_no_gt_nostop[:, :rgb_pano.shape[1]])

    # 수정: frame(기존 영상용), rgb_pano(파노라마 영상용), frame_no_gt(GT path 없는 영상용) 세 개를 반환
    # 만약 저장된 영상의 색상이 이상하다면(파란색 계열), 아래 주석을 해제하여 BGR로 변환하세요.
    # rgb_pano = cv2.cvtColor(rgb_pano, cv2.COLOR_RGB2BGR)
    
    return frame, rgb_pano, frame_no_gt, frame_no_gt_nostop


def generate_video(
    video_option: List[str],
    video_dir: Optional[str],
    images: List[ndarray],
    episode_id: Union[str, int],
    scene_id: str,
    checkpoint_idx: int,
    metrics: Dict[str, float],
    tb_writer: TensorboardWriter,
    fps: int = 10,
):
    """Generate video according to specified information. Using a custom
    verion instead of Habitat's that passes FPS to video maker.

    Args:
        video_option: string list of "tensorboard" or "disk" or both.
        video_dir: path to target video directory.
        images: list of images to be converted to video.
        episode_id: episode id for video naming.
        checkpoint_idx: checkpoint index for video naming.
        metric_name: name of the performance metric, e.g. "spl".
        metric_value: value of metric.
        tb_writer: tensorboard writer object for uploading video.
        fps: fps for generated video.
    """
    if len(images) < 1:
        return

    metric_strs = []
    for k, v in metrics.items():
        metric_strs.append(f"{k}{v:.2f}")

    video_name = f"{scene_id}-{episode_id}-" + "-".join(metric_strs)
    if "disk" in video_option:
        assert video_dir is not None
        images_to_video(images, video_dir, video_name, fps=fps)
    if "tensorboard" in video_option:
        tb_writer.add_video_from_np_images(
            f"episode{episode_id}", checkpoint_idx, images, fps=fps
        )


def compute_heading_to(
    pos_from: Union[List[float], ndarray], pos_to: Union[List[float], ndarray]
) -> Tuple[List[float], float]:
    """Compute the heading that points from position `pos_from` to position `pos_to`
    in the global XZ coordinate frame.

    Args:
        pos_from: [x,y,z] or [x,z]
        pos_to: [x,y,z] or [x,z]

    Returns:
        heading quaternion as [x, y, z, w]
        heading scalar angle
    """
    delta_x = pos_to[0] - pos_from[0]
    delta_z = pos_to[-1] - pos_from[-1]
    xz_angle = np.arctan2(delta_x, delta_z)
    xz_angle = (xz_angle + np.pi) % (2 * np.pi)
    quat = quaternion_to_list(
        quaternion.from_euler_angles([0.0, xz_angle, 0.0])
    )
    return quat, xz_angle


def heading_from_quaternion(quat: quaternion.quaternion) -> float:
    # https://github.com/facebookresearch/habitat-lab/blob/v0.1.7/habitat/tasks/nav/nav.py#L356
    heading_vector = quaternion_rotate_vector(
        quat.inverse(), np.array([0, 0, -1])
    )
    phi = cartesian_to_polar(-heading_vector[2], heading_vector[0])[1]
    return phi % (2 * np.pi)


def predictions_to_global_coordinates(
    pano: Tensor,
    offset: Tensor,
    distance: Tensor,
    current_position: Tensor,
    current_heading: Tensor,
    num_panos: int = 12,
) -> Tensor:
    """Takes a batch of waypoint predictions and converts them to global 2D
    Cartesian coordinates. `current_position` and `current_heading` are in the
    global XZ plane.
    Args:
        pano: Size([B])
        offset: Size([B])
        distance: Size([B])
        current_position: Size([B, 2]) or Size([B, 3])
        current_heading: Size([B])
    Returns:
        tensor of (x, z) coordinates of shape [Batch, 2]
    """
    radians_per_pano = (2 * np.pi) / num_panos
    relative_pano_center = pano * radians_per_pano
    phi = (current_heading + relative_pano_center + offset) % (2 * np.pi)

    x = current_position[:, 0] - distance * torch.sin(phi)
    z = current_position[
        :, current_position.shape[1] - 1
    ] - distance * torch.cos(phi)
    return torch.stack([x, z], dim=1)


def rtheta_to_global_coordinates(
    sim: Simulator,
    r: float,
    theta: float,
    y_delta: float = 0.0,
    dimensionality: int = 2,
) -> List[float]:
    """Maps relative polar coordinates from an agent position to an updated
    agent position. The returned position is not validated for navigability.
    """
    assert dimensionality in [2, 3]
    scene_node = sim.get_agent(0).scene_node
    forward_ax = (
        np.array(scene_node.absolute_transformation().rotation_scaling())
        @ habitat_sim.geo.FRONT
    )
    agent_state = sim.get_agent_state()
    rotation = habitat_sim.utils.quat_from_angle_axis(
        theta, habitat_sim.geo.UP
    )
    move_ax = habitat_sim.utils.quat_rotate_vector(rotation, forward_ax)
    position = agent_state.position + (move_ax * r)
    position[1] += y_delta

    if dimensionality == 2:
        return [position[0], position[2]]
    return position
