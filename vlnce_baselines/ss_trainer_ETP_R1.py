import gc
import os
import sys
import random
import warnings
from collections import defaultdict
from typing import Dict, List
import jsonlines

import lmdb
import msgpack_numpy
import numpy as np
import math
import time
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.parallel import DistributedDataParallel as DDP

import tqdm
from gym import Space
from habitat import Config, logger
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.common.environments import get_env_class
from habitat_baselines.common.obs_transformers import (
    apply_obs_transforms_batch,
    apply_obs_transforms_obs_space,
    get_active_obs_transforms,
)
from habitat_baselines.common.tensorboard_utils import TensorboardWriter
from habitat_baselines.utils.common import batch_obs

from vlnce_baselines.common.aux_losses import AuxLosses
from vlnce_baselines.common.base_il_trainer import BaseVLNCETrainer
from vlnce_baselines.common.env_utils import construct_envs, construct_envs_for_rl, is_slurm_batch_job
from vlnce_baselines.common.utils import extract_instruction_tokens
from vlnce_baselines.models.graph_utils import GraphMap, MAX_DIST
from vlnce_baselines.utils import reduce_loss

from .utils import get_camera_orientations12
from .utils import (
    length2mask, dir_angle_feature_with_ele,
)
from vlnce_baselines.common.utils import dis_to_con, gather_list_and_concat
from habitat_extensions.measures import NDTW, StepsTaken
from fastdtw import fastdtw

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning)
    import tensorflow as tf  # noqa: F401

import torch.distributed as distr
import gzip
import json
from copy import deepcopy
from contextlib import contextmanager
from torch.cuda.amp import autocast, GradScaler
from vlnce_baselines.common.ops import pad_tensors_wgrad, gen_seq_masks
from torch.nn.utils.rnn import pad_sequence
import cv2
from collections import OrderedDict
try:
    from vlnce_baselines.models.etp.scoring_reranker import ScoringReranker, ScoringRerankerConfig
    from vlnce_baselines.models.etp.scoring_head import ScoringHead
except Exception as _sh_import_err:
    print(f"[SH] import error: {_sh_import_err}", flush=True)
    import traceback; traceback.print_exc()
    ScoringReranker = None
    ScoringRerankerConfig = None
    ScoringHead = None

@baseline_registry.register_trainer(name="SS-ETP-R1")
class RLTrainer(BaseVLNCETrainer):
    def __init__(self, config=None):
        super().__init__(config)
        self.max_len = int(config.IL.max_traj_len) #  * 0.97 transfered gt path got 0.96 spl
        self.illegal_episodes_count = 0
        self.scoring_reranker = None
        self.scoring_head = None
        self.sh_optimizer = None
        # ── Joint Score FT (J1 experiment) ──────────────────────────────────
        self.teacher_vln_bert = None
        self.joint_optimizer = None    # per-module-LR optimizer
        self._joint_ft_mode = False    # True when JOINT_SCORE_FT=True
        self._sh_only_mode  = False    # True when TRAIN_SCORE_HEAD=True, JOINT_SCORE_FT=False
        self._joint_train_iter = 0     # tracks steps for beta/alpha scheduling
        self._init_scoring_reranker()

    @staticmethod
    def _cfg_get(cfg, name, default=None):
        try:
            return getattr(cfg, name)
        except Exception:
            return default

    @staticmethod
    def _unwrap_net(policy):
        net = getattr(policy, "net", policy)
        return net.module if hasattr(net, "module") else net

    @staticmethod
    @contextmanager
    def _maybe_train_mode(net, enable):
        if not enable:
            with torch.no_grad():
                yield
            return
        was_training = net.training
        net.train()
        try:
            yield
        finally:
            if not was_training:
                net.eval()

    def _get_cfg(self, node, name, default):
        try:
            return getattr(node, name)
        except Exception:
            return default

    def _init_scoring_reranker(self):
        """Initialize ScoringHead reranker from config.MODEL.WM if present."""
        self.scoring_reranker = None
        if ScoringReranker is None or ScoringRerankerConfig is None:
            print("[SH] import failed — ScoringReranker is None", flush=True)
            return
        wm_cfg = self._cfg_get(self.config.MODEL, "WM", None)
        if wm_cfg is None:
            print("[SH] config.MODEL.WM not found — skipping reranker", flush=True)
            return
        enabled = bool(self._cfg_get(wm_cfg, "ENABLE", self._cfg_get(wm_cfg, "ENABLED", False)))
        print(f"[SH] WM config found, ENABLE={enabled}", flush=True)
        if not enabled:
            return

        cfg = ScoringRerankerConfig(
            root_topk=int(self._cfg_get(wm_cfg, "ROOT_TOPK", 8)),
            rerank_topk=int(self._cfg_get(wm_cfg, "RERANK_TOPK", 4)),
            horizon=int(self._cfg_get(wm_cfg, "HORIZON", 2)),
            lambda_fusion=float(self._cfg_get(wm_cfg, "LAMBDA_FUSION", 0.25)),
            score_mode=str(self._cfg_get(wm_cfg, "SCORE_MODE", "sh_score")),
            lambda_ndtw=float(self._cfg_get(wm_cfg, "LAMBDA_NDTW", 3.0)),
        )
        self.scoring_reranker = ScoringReranker(cfg)

    def _init_scoring_head(self):
        """Initialize Phase 1 ScoringHead: [instruction + ghost_etp + visited_seq] → nDTW (simulator-free)."""
        self.scoring_head = None
        self.sh_optimizer = None
        if ScoringHead is None:
            return
        wm_cfg = self._cfg_get(self.config.MODEL, "WM", None)
        if wm_cfg is None:
            return
        train_sh = bool(self._cfg_get(wm_cfg, "TRAIN_SCORE_HEAD", False))
        eval_sh  = (self._cfg_get(wm_cfg, "SCORE_MODE", "spearman") in ["sh_score", "sh_a1_i2"])
        if not (train_sh or eval_sh):
            return
        hidden_dim     = int(self._cfg_get(wm_cfg, "SH_HIDDEN_DIM", 256))
        dropout        = float(self._cfg_get(wm_cfg, "SH_DROPOUT", 0.1))
        sh_lr          = float(self._cfg_get(wm_cfg, "SH_LR", 1e-4))
        etp_dim        = int(self._cfg_get(wm_cfg, "SH_ETP_DIM", 768))
        extra_feat_dim = int(self._cfg_get(wm_cfg, "SH_EXTRA_FEAT_DIM", 8))
        device = next(self.policy.parameters()).device
        self.scoring_head = ScoringHead(
            txt_dim=768, etp_dim=etp_dim, hidden_dim=hidden_dim,
            dropout=dropout,
            extra_feat_dim=extra_feat_dim,
        ).to(device)
        joint_mode = bool(self._cfg_get(wm_cfg, "JOINT_SCORE_FT", False))
        if train_sh and not joint_mode:
            self.sh_optimizer = torch.optim.Adam(self.scoring_head.parameters(), lr=sh_lr)
            # Phase 1 (sh_score): ETPNav fixed, only ScoringHead learns
            for param in self.policy.parameters():
                param.requires_grad_(False)
            self._sh_only_mode = True
            print("[SH] Base policy FROZEN — sh_score mode, only ScoringHead trains", flush=True)
        elif train_sh and joint_mode:
            # Joint mode: optimizer and freeze handled by _init_joint_score_ft()
            print("[SH] JOINT_SCORE_FT=True — sh_optimizer skipped (will use joint_optimizer)", flush=True)
        print(
            f"[SH] ScoringHead initialized: hidden={hidden_dim}, lr={sh_lr}, "
            f"train={train_sh}, eval_rerank={eval_sh}, joint_mode={joint_mode}",
            flush=True,
        )

    def _init_joint_score_ft(self):
        """J1 experiment: joint fine-tune SH + vln_bert together.

        Freeze: entire policy (image encoder, waypoint predictor stay frozen).
        Unfreeze: all of vln_bert, then score_head on top.
        Per-module LRs applied via optimizer param groups.
        Creates frozen teacher copy for KL loss.
        """
        wm_cfg = self._cfg_get(self.config.MODEL, "WM", None)
        if wm_cfg is None:
            return
        if not bool(self._cfg_get(wm_cfg, "JOINT_SCORE_FT", False)):
            return

        self._joint_ft_mode = True

        net = self._unwrap_net(self.policy)   # ETP instance
        vln_bert = net.vln_bert               # GlocalTextPathNavCMT

        # ── 1. Freeze entire policy; unfreeze only vln_bert ──────────────────
        for p in self.policy.parameters():
            p.requires_grad_(False)
        for p in vln_bert.parameters():
            p.requires_grad_(True)
        print("[Joint] policy frozen → vln_bert unfrozen.", flush=True)

        joint_lr = float(self._cfg_get(wm_cfg, "JOINT_LR", 1e-5))

        all_params = []
        if self.scoring_head is not None:
            for p in self.scoring_head.parameters():
                p.requires_grad_(True)
            all_params += list(self.scoring_head.parameters())
        all_params += [p for p in vln_bert.parameters() if p.requires_grad]
        param_groups = [{'params': [p for p in all_params if p.requires_grad], 'lr': joint_lr}]
        print(f"[Joint] unified lr={joint_lr}", flush=True)

        # ── 8. Build joint optimizer ──────────────────────────────────────────
        if param_groups:
            self.joint_optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
            print(f"[Joint] joint_optimizer created, lr={joint_lr}", flush=True)


        total_trainable = sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
        if self.scoring_head is not None:
            total_trainable += sum(p.numel() for p in self.scoring_head.parameters() if p.requires_grad)
        print(f"[Joint] Setup complete. Total trainable: {total_trainable/1e6:.2f}M params", flush=True)

    def _scoring_topk(self):
        wm_cfg = self._cfg_get(self.config.MODEL, "WM", None)
        return int(self._cfg_get(wm_cfg, "TRAIN_SCORE_TOPK", 4)) if wm_cfg is not None else 4

    def _load_gt_data(self):
        self.gt_data = {}
        gt_path_cfg = self.config.TASK_CONFIG.TASK.NDTW.GT_PATH
        roles = list(getattr(self.config.TASK_CONFIG.DATASET, "ROLES", []))
        loaded = False
        if roles:
            for role in roles:
                try:
                    with gzip.open(gt_path_cfg.format(split=self.split, role=role), "rt") as f:
                        self.gt_data.update(json.load(f))
                        loaded = True
                except Exception:
                    continue
        if not loaded:
            try:
                gt_path = gt_path_cfg.format(split=self.split)
            except Exception:
                gt_path = gt_path_cfg
            with gzip.open(gt_path, "rt") as f:
                self.gt_data.update(json.load(f))

    def _scoring_enabled_for_rollout(self, mode):
        wm_cfg = self._cfg_get(self.config.MODEL, "WM", None)
        if self.scoring_reranker is None or wm_cfg is None:
            return False
        if mode not in ["eval", "infer"]:
            return False
        return bool(self._cfg_get(wm_cfg, "EVAL_ENABLE_RERANK", False))

    def _log_scoring_debug(self, stepk, nav_outs, scoring_out):
        wm_cfg = self._cfg_get(self.config.MODEL, "WM", None)
        if wm_cfg is None or not bool(self._cfg_get(wm_cfg, "DEBUG", False)):
            return
        try:
            base_top = nav_outs["global_logits"].argmax(dim=-1).detach().cpu().tolist()
            fused_top = scoring_out["reranked_logits"].argmax(dim=-1).detach().cpu().tolist()
            bonus_nonzero = (scoring_out["scoring_bonus"].abs() > 1e-6).sum(dim=-1).detach().cpu().tolist()
            logger.info(
                "[scoring] step=%s base_top=%s fused_top=%s bonus_nonzero=%s",
                stepk, base_top, fused_top, bonus_nonzero,
            )
        except Exception as e:
            logger.info("[scoring] debug logging failed: %s", str(e))

    def _make_dirs(self):
        if self.config.local_rank == 0:
            self._make_ckpt_dir()
            # os.makedirs(self.lmdb_features_dir, exist_ok=True)
            if self.config.EVAL.SAVE_RESULTS:
                self._make_results_dir()

    def save_checkpoint(self, iteration: int):
        sh_state = self.scoring_head.state_dict() if self.scoring_head is not None else None
        sh_optim_state = self.sh_optimizer.state_dict() if self.sh_optimizer is not None else None
        joint_optim_state = self.joint_optimizer.state_dict() if self.joint_optimizer is not None else None
        torch.save(
            obj={
                "state_dict": self.policy.state_dict(),
                "config": self.config,
                "iteration": iteration,
                "sh_state_dict": sh_state,
                "joint_train_iter": self._joint_train_iter,
            },
            f=os.path.join(self.config.CHECKPOINT_FOLDER, f"ckpt.iter{iteration}.pth"),
        )

    def _set_config(self):
        self.split = self.config.TASK_CONFIG.DATASET.SPLIT
        self.config.defrost()
        self.config.TASK_CONFIG.TASK.NDTW.SPLIT = self.split
        self.config.TASK_CONFIG.TASK.SDTW.SPLIT = self.split
        self.config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
        self.config.SIMULATOR_GPU_IDS = self.config.SIMULATOR_GPU_IDS[self.config.local_rank]
        self.config.use_pbar = not is_slurm_batch_job()
        ''' if choosing image '''
        resize_config = self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES
        crop_config = self.config.RL.POLICY.OBS_TRANSFORMS.CENTER_CROPPER_PER_SENSOR.SENSOR_CROPS
        task_config = self.config.TASK_CONFIG
        camera_orientations = get_camera_orientations12()
        print(f"init camera information: resize_config:{resize_config}, crop_config:{crop_config}, new_camera_heading:{camera_orientations}")
        for sensor_type in ["RGB", "DEPTH"]:
            resizer_size = dict(resize_config)[sensor_type.lower()]
            cropper_size = dict(crop_config)[sensor_type.lower()]
            sensor = getattr(task_config.SIMULATOR, f"{sensor_type}_SENSOR")
            for action, orient in camera_orientations.items():
                camera_template = f"{sensor_type}_{action}"
                camera_config = deepcopy(sensor)
                camera_config.ORIENTATION = camera_orientations[action]
                camera_config.UUID = camera_template.lower()
                setattr(task_config.SIMULATOR, camera_template, camera_config)
                task_config.SIMULATOR.AGENT_0.SENSORS.append(camera_template)
                resize_config.append((camera_template.lower(), resizer_size))
                crop_config.append((camera_template.lower(), cropper_size))
        self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES = resize_config
        self.config.RL.POLICY.OBS_TRANSFORMS.CENTER_CROPPER_PER_SENSOR.SENSOR_CROPS = crop_config
        self.config.TASK_CONFIG = task_config
        self.config.SENSORS = task_config.SIMULATOR.AGENT_0.SENSORS
        if self.config.VIDEO_OPTION:
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("TOP_DOWN_MAP_VLNCE")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("DISTANCE_TO_GOAL")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("SUCCESS")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("SPL")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("COLLISIONS")
            os.makedirs(self.config.VIDEO_DIR, exist_ok=True)
            shift = 0.
            orient_dict = {
                'Back': [0, math.pi + shift, 0],            # Back
                'Down': [-math.pi / 2, 0 + shift, 0],       # Down
                'Front':[0, 0 + shift, 0],                  # Front
                'Right':[0, math.pi / 2 + shift, 0],        # Right
                'Left': [0, 3 / 2 * math.pi + shift, 0],    # Left
                'Up':   [math.pi / 2, 0 + shift, 0],        # Up
            }
            sensor_uuids = []
            H = 224
            for sensor_type in ["RGB"]:
                sensor = getattr(self.config.TASK_CONFIG.SIMULATOR, f"{sensor_type}_SENSOR")
                for camera_id, orient in orient_dict.items():
                    camera_template = f"{sensor_type}{camera_id}"
                    camera_config = deepcopy(sensor)
                    camera_config.WIDTH = H
                    camera_config.HEIGHT = H
                    camera_config.ORIENTATION = orient
                    camera_config.UUID = camera_template.lower()
                    camera_config.HFOV = 90
                    sensor_uuids.append(camera_config.UUID)
                    setattr(self.config.TASK_CONFIG.SIMULATOR, camera_template, camera_config)
                    self.config.TASK_CONFIG.SIMULATOR.AGENT_0.SENSORS.append(camera_template)
        self.config.freeze()

        self.world_size = self.config.GPU_NUMBERS
        self.local_rank = self.config.local_rank
        self.batch_size = self.config.IL.batch_size
        torch.cuda.set_device(self.device)
        if self.world_size > 1:
            distr.init_process_group(backend='nccl', init_method='env://')
            self.device = self.config.TORCH_GPU_IDS[self.local_rank]
            self.config.defrost()
            self.config.TORCH_GPU_ID = self.config.TORCH_GPU_IDS[self.local_rank]
            self.config.freeze()
            torch.cuda.set_device(self.device)

    def _init_envs(self):
        # for DDP to load different data
        self.config.defrost()
        self.config.TASK_CONFIG.SEED = self.config.TASK_CONFIG.SEED + self.local_rank
        self.config.freeze()

        self.envs = construct_envs(
            self.config, 
            get_env_class(self.config.ENV_NAME),
            auto_reset_done=False
        )
        env_num = self.envs.num_envs
        dataset_len = sum(self.envs.number_of_episodes)
        logger.info(f'LOCAL RANK: {self.local_rank}, ENV NUM: {env_num}, DATASET LEN: {dataset_len}')
        observation_space = self.envs.observation_spaces[0]
        action_space = self.envs.action_spaces[0]
        self.obs_transforms = get_active_obs_transforms(self.config)
        observation_space = apply_obs_transforms_obs_space(
            observation_space, self.obs_transforms
        )

        return observation_space, action_space

    def _initialize_policy(
        self,
        config: Config,
        load_from_ckpt: bool,
        observation_space: Space,
        action_space: Space,
    ):
        start_iter = 0
        policy = baseline_registry.get_policy(self.config.MODEL.policy_name)
        self.policy = policy.from_config(
            config=config,
            observation_space=observation_space,
            action_space=action_space,
        )
        logger.info(f"-------------------Load pretrain weight: {config.MODEL.pretrained_path}-------------------")
        ''' initialize the waypoint predictor here '''
        from vlnce_baselines.waypoint_pred.TRM_net import BinaryDistPredictor_TRM
        self.waypoint_predictor = BinaryDistPredictor_TRM(device=self.device)
        cwp_fn = 'data/wp_pred/check_cwp_bestdist_hfov63' if self.config.MODEL.task_type == 'rxr' else 'data/wp_pred/check_cwp_bestdist_hfov90'
        self.waypoint_predictor.load_state_dict(torch.load(cwp_fn, map_location = torch.device('cpu'))['predictor']['state_dict']) 
        for param in self.waypoint_predictor.parameters():
            param.requires_grad_(False)

        self.policy.to(self.device)
        self.waypoint_predictor.to(self.device)
        self.num_recurrent_layers = self.policy.net.num_recurrent_layers

        if self.config.GPU_NUMBERS > 1:
            print('Using', self.config.GPU_NUMBERS,'GPU!')
            # find_unused_parameters=False fix ddp bug
            self.policy.net = DDP(self.policy.net.to(self.device), device_ids=[self.device],
                output_device=self.device, find_unused_parameters=False, broadcast_buffers=False)
        
        param_optimizer = list(self.policy.named_parameters())
        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {'params': [p for n, p in param_optimizer
                        if not any(nd in n for nd in no_decay)],
            'weight_decay': 0.01},
            {'params': [p for n, p in param_optimizer
                        if any(nd in n for nd in no_decay)],
            'weight_decay': 0.0}
        ]

        self.optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=self.config.IL.lr)
        num_warmup_steps = self.config.IL.warmup_iters
        num_training_steps = self.config.IL.iters
        min_lr_ratio = self.config.IL.min_lr_ratio

        def lr_lambda(current_step: int):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
            progress = min(1.0, progress)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            decayed_lr_multiplier = min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
            return decayed_lr_multiplier
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        # self.scheduler.step()

        if load_from_ckpt:
            if config.IL.is_requeue:
                import glob
                search_pattern = os.path.join(config.CHECKPOINT_FOLDER, "*.pth")
                ckpt_list = sorted(glob.glob(search_pattern), key=os.path.getmtime)
                ckpt_path = ckpt_list[-1] if ckpt_list else config.IL.ckpt_to_load
            else:
                ckpt_path = config.IL.ckpt_to_load
            ckpt_dict = self.load_checkpoint(ckpt_path, map_location="cpu")
            if config.IL.is_requeue:
                start_iter = ckpt_dict["iteration"]
            else:
                start_iter = 0

            if 'module' in list(ckpt_dict['state_dict'].keys())[0] and self.config.GPU_NUMBERS == 1:
                self.policy.net = torch.nn.DataParallel(self.policy.net.to(self.device),
                    device_ids=[self.device], output_device=self.device)
                incompatible_keys = self.policy.load_state_dict(ckpt_dict["state_dict"], strict=False)
                self.policy.net = self.policy.net.module
                self.waypoint_predictor = torch.nn.DataParallel(self.waypoint_predictor.to(self.device),
                    device_ids=[self.device], output_device=self.device)
            elif 'module' not in list(ckpt_dict['state_dict'].keys())[0] and self.config.GPU_NUMBERS > 1:
                new_state_dict = OrderedDict()
                for k, v in ckpt_dict['state_dict'].items():
                    if k.startswith("net."):
                        name = k.replace("net.", "net.module.", 1)
                        new_state_dict[name] = v
                    else:
                        new_state_dict[k] = v
                incompatible_keys = self.policy.load_state_dict(new_state_dict, strict=False)
            else:
                incompatible_keys = self.policy.load_state_dict(ckpt_dict["state_dict"], strict=False)
            
            if self.local_rank < 1:
                print("\n" + "="*25 + " Weight loading mismatch report " + "="*25)
                if incompatible_keys.missing_keys:
                    print("The following network layers exist in the model but are missing in the weight file (initial values will be used):")
                    for key in sorted(incompatible_keys.missing_keys):
                        print(f"  - {key}")
                else:
                    print("All network layers present in the model were found in the weight file.")
                if incompatible_keys.unexpected_keys:
                    print("\nThe following network layers exist in the weight file but are missing in the model (will be ignored):")
                    for key in sorted(incompatible_keys.unexpected_keys):
                        print(f"  - {key}")
                else:
                    print("\nThere are no extra network layers in the weight file.")
                print("="*75 + "\n")

            if config.IL.is_requeue:
                self.optimizer.load_state_dict(ckpt_dict["optim_state"])
                if "scheduler_state" in ckpt_dict:
                    self.scheduler.load_state_dict(ckpt_dict["scheduler_state"])

            if self.scoring_head is not None and "sh_state_dict" in ckpt_dict:
                self.scoring_head.load_state_dict(ckpt_dict["sh_state_dict"], strict=False)
            if self.sh_optimizer is not None and "sh_optim_state" in ckpt_dict:
                self.sh_optimizer.load_state_dict(ckpt_dict["sh_optim_state"])
            logger.info(f"Loaded weights from checkpoint: {ckpt_path}, iteration: {start_iter}")
			
        params = sum(param.numel() for param in self.policy.parameters())
        params_t = sum(
            p.numel() for p in self.policy.parameters() if p.requires_grad
        )
        logger.info(f"Agent parameters: {params/1e6:.2f} MB. Trainable: {params_t/1e6:.2f} MB.")
        logger.info("Finished setting up policy.")

        self._init_scoring_reranker()
        self._init_scoring_head()
        self._init_joint_score_ft()   # J1: must come after scoring_head init

        if load_from_ckpt:
            if self.scoring_head is not None and "sh_state_dict" in ckpt_dict and ckpt_dict["sh_state_dict"] is not None:
                self.scoring_head.load_state_dict(ckpt_dict["sh_state_dict"], strict=False)
                print("[SH] loaded sh_state_dict", flush=True)
            if self.joint_optimizer is not None and ckpt_dict.get("joint_optim_state") is not None:
                self.joint_optimizer.load_state_dict(ckpt_dict["joint_optim_state"])
                print("[Joint] loaded joint_optim_state", flush=True)
            if self._joint_ft_mode and ckpt_dict.get("joint_train_iter") is not None:
                self._joint_train_iter = int(ckpt_dict["joint_train_iter"])

        return start_iter

    def _teacher_action(self, batch_angles, batch_distances, candidate_lengths):
        if self.config.MODEL.task_type == 'r2r':
            cand_dists_to_goal = [[] for _ in range(len(batch_angles))]
            oracle_cand_idx = []
            for j in range(len(batch_angles)):
                for k in range(len(batch_angles[j])):
                    angle_k = batch_angles[j][k]
                    forward_k = batch_distances[j][k]
                    dist_k = self.envs.call_at(j, "cand_dist_to_goal", {"angle": angle_k, "forward": forward_k})
                    cand_dists_to_goal[j].append(dist_k)
                curr_dist_to_goal = self.envs.call_at(j, "current_dist_to_goal")
                # if within target range (which def as 3.0)
                if curr_dist_to_goal < 1.5:
                    oracle_cand_idx.append(candidate_lengths[j] - 1)
                else:
                    oracle_cand_idx.append(np.argmin(cand_dists_to_goal[j]))
            return oracle_cand_idx
        elif self.config.MODEL.task_type == 'rxr':
            kargs = []
            current_episodes = self.envs.current_episodes()
            for i in range(self.envs.num_envs):
                kargs.append({
                    'ref_path':self.gt_data[str(current_episodes[i].episode_id)]['locations'],
                    'angles':batch_angles[i],
                    'distances':batch_distances[i],
                    'candidate_length':candidate_lengths[i]
                })
            oracle_cand_idx = self.envs.call(["get_cand_idx"]*self.envs.num_envs, kargs)
            return oracle_cand_idx

    def _teacher_action_new(self, batch_gmap_vp_ids, batch_no_vp_left, is_train):
        teacher_actions = []
        cur_episodes = self.envs.current_episodes()
        for i, (gmap_vp_ids, gmap, no_vp_left) in enumerate(zip(batch_gmap_vp_ids, self.gmaps, batch_no_vp_left)):
            curr_dis_to_goal = self.envs.call_at(i, "current_dist_to_goal", {"is_train": is_train})
            if curr_dis_to_goal < 1.5:
                teacher_actions.append(0)
            else:
                if no_vp_left:
                    teacher_actions.append(-100)
                elif self.config.IL.expert_policy == 'spl':
                    ghost_vp_pos = [(vp, random.choice(pos)) for vp, pos in gmap.ghost_real_pos.items()]
                    ghost_dis_to_goal = [
                        self.envs.call_at(i, "point_dist_to_goal", {"pos": p[1], "is_train": is_train})
                        for p in ghost_vp_pos
                    ]
                    target_ghost_vp = ghost_vp_pos[np.argmin(ghost_dis_to_goal)][0]
                    teacher_actions.append(gmap_vp_ids.index(target_ghost_vp))
                elif self.config.IL.expert_policy == 'ndtw':
                    ghost_vp_pos = [(vp, random.choice(pos)) for vp, pos in gmap.ghost_real_pos.items()]
                    target_ghost_vp = self.envs.call_at(i, "ghost_dist_to_ref", {
                        "ghost_vp_pos": ghost_vp_pos,
                        "ref_path": self.gt_data[str(cur_episodes[i].episode_id)]['locations'],
                    })
                    teacher_actions.append(gmap_vp_ids.index(target_ghost_vp))
                else:
                    raise NotImplementedError
        return torch.tensor(teacher_actions).cuda()

    def _vp_feature_variable(self, obs):
        batch_rgb_fts, batch_dep_fts, batch_loc_fts = [], [], []
        batch_nav_types, batch_view_lens = [], []
        batch_size = len(obs['cand_angles'])
        
        for i in range(batch_size):
            rgb_fts, dep_fts, loc_fts , nav_types = [], [], [], []
            cand_idxes = np.zeros(12, dtype=np.bool)
            cand_idxes[obs['cand_img_idxes'][i]] = True

            rgb_fts.append(obs['cand_rgb'][i])
            dep_fts.append(obs['cand_depth'][i])
            loc_fts.append(obs['cand_angle_fts'][i])
            nav_types += [1] * len(obs['cand_angles'][i])

            rgb_fts.append(obs['pano_rgb'][i][~cand_idxes])
            dep_fts.append(obs['pano_depth'][i][~cand_idxes])
            loc_fts.append(obs['pano_angle_fts'][~cand_idxes])
            nav_types += [0] * (12-np.sum(cand_idxes))
            
            batch_rgb_fts.append(torch.cat(rgb_fts, dim=0))
            batch_dep_fts.append(torch.cat(dep_fts, dim=0))
            batch_loc_fts.append(torch.cat(loc_fts, dim=0))
            batch_nav_types.append(torch.LongTensor(nav_types))
            batch_view_lens.append(len(nav_types))

        batch_rgb_fts = pad_tensors_wgrad(batch_rgb_fts)
        batch_dep_fts = pad_tensors_wgrad(batch_dep_fts)
        batch_loc_fts = pad_tensors_wgrad(batch_loc_fts).cuda()
        batch_nav_types = pad_sequence(batch_nav_types, batch_first=True).cuda()
        batch_view_lens = torch.LongTensor(batch_view_lens).cuda()

        return {
            'rgb_fts': batch_rgb_fts, 'dep_fts': batch_dep_fts, 'loc_fts': batch_loc_fts,
            'nav_types': batch_nav_types, 'view_lens': batch_view_lens,
        }

    def _nav_gmap_variable_from_maps(self, gmaps, cur_vp, cur_pos, cur_ori, task_type):
        batch_gmap_vp_ids, batch_gmap_step_ids, batch_gmap_lens = [], [], []
        batch_gmap_img_fts, batch_gmap_pos_fts = [], []
        batch_gmap_pair_dists, batch_gmap_visited_masks = [], []
        batch_no_vp_left = []
        batch_gmap_task_embeddings = []

        for i, gmap in enumerate(gmaps):
            node_vp_ids = list(gmap.node_pos.keys())
            ghost_vp_ids = list(gmap.ghost_pos.keys())
            if len(ghost_vp_ids) == 0:
                batch_no_vp_left.append(True)
            else:
                batch_no_vp_left.append(False)

            gmap_vp_ids = [None] + node_vp_ids + ghost_vp_ids
            gmap_step_ids = [0] + [gmap.node_stepId[vp] for vp in node_vp_ids] + [0]*len(ghost_vp_ids)
            gmap_visited_masks = [0] + [1] * len(node_vp_ids) + [0] * len(ghost_vp_ids)

            gmap_img_fts = [gmap.get_node_embeds(vp) for vp in node_vp_ids] + \
                           [gmap.get_node_embeds(vp) for vp in ghost_vp_ids]
            gmap_img_fts = torch.stack(
                [torch.zeros_like(gmap_img_fts[0])] + gmap_img_fts, dim=0
            )

            gmap_pos_fts = gmap.get_pos_fts(
                cur_vp[i], cur_pos[i], cur_ori[i], gmap_vp_ids
            )
            gmap_pair_dists = np.zeros((len(gmap_vp_ids), len(gmap_vp_ids)), dtype=np.float32)
            for j in range(1, len(gmap_vp_ids)):
                for k in range(j+1, len(gmap_vp_ids)):
                    vp1 = gmap_vp_ids[j]
                    vp2 = gmap_vp_ids[k]
                    if not vp1.startswith('g') and not vp2.startswith('g'):
                        dist = gmap.shortest_dist[vp1][vp2]
                    elif not vp1.startswith('g') and vp2.startswith('g'):
                        front_dis2, front_vp2 = gmap.front_to_ghost_dist(vp2)
                        dist = gmap.shortest_dist[vp1][front_vp2] + front_dis2
                    elif vp1.startswith('g') and vp2.startswith('g'):
                        front_dis1, front_vp1 = gmap.front_to_ghost_dist(vp1)
                        front_dis2, front_vp2 = gmap.front_to_ghost_dist(vp2)
                        dist = front_dis1 + gmap.shortest_dist[front_vp1][front_vp2] + front_dis2
                    else:
                        raise NotImplementedError
                    gmap_pair_dists[j, k] = gmap_pair_dists[k, j] = dist / MAX_DIST
            
            batch_gmap_vp_ids.append(gmap_vp_ids)
            gmap_step_ids_tensor = torch.LongTensor(gmap_step_ids)
            batch_gmap_step_ids.append(gmap_step_ids_tensor)
            batch_gmap_task_embeddings.append(torch.full_like(gmap_step_ids_tensor, task_type))
            batch_gmap_lens.append(len(gmap_vp_ids))
            batch_gmap_img_fts.append(gmap_img_fts)
            batch_gmap_pos_fts.append(torch.from_numpy(gmap_pos_fts))
            batch_gmap_pair_dists.append(torch.from_numpy(gmap_pair_dists))
            batch_gmap_visited_masks.append(torch.BoolTensor(gmap_visited_masks))
        
        batch_gmap_step_ids = pad_sequence(batch_gmap_step_ids, batch_first=True).cuda()
        batch_gmap_task_embeddings = pad_sequence(batch_gmap_task_embeddings, batch_first=True).cuda()
        batch_gmap_img_fts = pad_tensors_wgrad(batch_gmap_img_fts)
        batch_gmap_pos_fts = pad_tensors_wgrad(batch_gmap_pos_fts).cuda()
        batch_gmap_lens = torch.LongTensor(batch_gmap_lens)
        batch_gmap_masks = gen_seq_masks(batch_gmap_lens).cuda()
        batch_gmap_visited_masks = pad_sequence(batch_gmap_visited_masks, batch_first=True).cuda()

        bs = len(gmaps)
        max_gmap_len = max(batch_gmap_lens)
        gmap_pair_dists = torch.zeros(bs, max_gmap_len, max_gmap_len).float()
        for i in range(bs):
            gmap_pair_dists[i, :batch_gmap_lens[i], :batch_gmap_lens[i]] = batch_gmap_pair_dists[i]
        gmap_pair_dists = gmap_pair_dists.cuda()

        return {
            'gmap_vp_ids': batch_gmap_vp_ids, 'gmap_step_ids': batch_gmap_step_ids,
            'gmap_img_fts': batch_gmap_img_fts, 'gmap_pos_fts': batch_gmap_pos_fts, 
            'gmap_masks': batch_gmap_masks, 'gmap_visited_masks': batch_gmap_visited_masks, 'gmap_pair_dists': gmap_pair_dists,
            'no_vp_left': batch_no_vp_left, 'gmap_task_embeddings': batch_gmap_task_embeddings
        }

    def _nav_gmap_variable(self, cur_vp, cur_pos, cur_ori, task_type):
        return self._nav_gmap_variable_from_maps(
            self.gmaps, cur_vp, cur_pos, cur_ori, task_type
        )

    def _slice_nav_inputs_single(self, nav_inputs, b_idx):
        sliced = {}
        for key, value in nav_inputs.items():
            if isinstance(value, torch.Tensor):
                sliced[key] = value[b_idx:b_idx+1]
            elif isinstance(value, list):
                sliced[key] = [value[b_idx]]
            else:
                sliced[key] = value
        return sliced

    def _preview_single_batch(self, observation, task_type):
        obs_list = extract_instruction_tokens(
            [observation],
            self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
            max_length=self.config.IL.max_text_len,
            pad_id=1,
            task_type=task_type,
        )
        batch = batch_obs(obs_list, self.device)
        return apply_obs_transforms_batch(batch, self.obs_transforms)

    def _scoring_build_actual_preview_state(self, b_idx, nav_inputs, gmap, cur_vp, cur_pos, cur_ori, task_type, stepk):
        gt_path = None
        gt_index = 0
        cur_episodes = self.envs.current_episodes()
        ep_id = str(cur_episodes[b_idx].episode_id)
        if hasattr(self, 'gt_data') and ep_id in self.gt_data:
            gt_path = self.gt_data[ep_id]['locations']
            if len(gt_path) > 0:
                gt_arr = np.asarray(gt_path)
                gt_index = int(np.argmin(np.linalg.norm(gt_arr - np.asarray(cur_pos), axis=1)))
        return {
            'gmap': self._clone_graph_map(gmap),
            'nav_inputs': self._slice_nav_inputs_single(nav_inputs, b_idx),
            'cur_vp': cur_vp,
            'cur_pos': np.array(cur_pos),
            'cur_ori': np.array(cur_ori),
            'task_type': task_type,
            'stepk': int(stepk),
            'gt_path': gt_path,
            'gt_index': gt_index,
            'pred_path_positions': [np.asarray(cur_pos).tolist()],
            'local_ndtw': 0.0,
        }

    def _clone_graph_map(self, gmap):
        cloned = GraphMap(
            False,
            gmap.loc_noise,
            gmap.merge_ghost,
            gmap.ghost_aug,
        )
        cloned.graph_nx = gmap.graph_nx.copy()
        cloned.node_pos = {k: np.array(v).copy() for k, v in gmap.node_pos.items()}
        cloned.node_embeds = {
            k: (v.detach().clone() if torch.is_tensor(v) else deepcopy(v))
            for k, v in gmap.node_embeds.items()
        }
        cloned.node_stepId = dict(gmap.node_stepId)

        cloned.ghost_cnt = gmap.ghost_cnt
        cloned.ghost_pos = {k: [np.array(p).copy() for p in v] for k, v in gmap.ghost_pos.items()}
        cloned.ghost_mean_pos = {k: np.array(v).copy() for k, v in gmap.ghost_mean_pos.items()}
        cloned.ghost_embeds = {}
        for k, v in gmap.ghost_embeds.items():
            emb = v[0].detach().clone() if torch.is_tensor(v[0]) else deepcopy(v[0])
            cloned.ghost_embeds[k] = [emb, int(v[1])]
        cloned.ghost_fronts = {k: list(v) for k, v in gmap.ghost_fronts.items()}
        cloned.ghost_real_pos = {}

        cloned.shortest_path = deepcopy(gmap.shortest_path)
        cloned.shortest_dist = deepcopy(gmap.shortest_dist)
        cloned.node_stop_scores = dict(gmap.node_stop_scores)
        cloned.collisions = deepcopy(getattr(gmap, "collisions", []))
        cloned.ghost_aug_pos = {k: np.array(v).copy() for k, v in gmap.ghost_aug_pos.items()}
        return cloned

    def _scoring_compute_local_ndtw(self, gt_path, gt_index, pred_path_positions):
        if gt_path is None or len(pred_path_positions) < 2:
            return 0.0
        gt_end = min(len(gt_path), gt_index + len(pred_path_positions))
        gt_segment = np.asarray(gt_path[gt_index:gt_end], dtype=np.float32)
        pred_segment = np.asarray(pred_path_positions[:len(gt_segment)], dtype=np.float32)
        if len(gt_segment) < 2 or len(pred_segment) < 2:
            return 0.0
        dtw_distance = fastdtw(pred_segment, gt_segment, dist=NDTW.euclidean_distance)[0]
        return float(np.exp(-dtw_distance / (len(gt_segment) * 3.0)))

    def _scoring_current_local_ndtw(self, gt_path, gt_index, cur_pos):
        cur = np.asarray(cur_pos).tolist()
        return self._scoring_compute_local_ndtw(gt_path, gt_index, [cur, cur])

    @staticmethod
    def _score_head_extra_feat(pos_fts_row, ghost_logit=None, ghost_logits=None):
        return pos_fts_row.detach().float()

    def _scoring_candidate_score_targets(
        self, nav_logits, nav_outs, nav_inputs, cur_vp, cur_pos, cur_ori, task_type, stepk, teacher_actions=None
    ):
        """Collect top-k ghost oracle deltas per batch element for KL ranking loss."""
        if self.scoring_head is None or self.scoring_reranker is None:
            return None
        if not hasattr(self, "gt_data"):
            return None

        B = nav_logits.size(0)
        topk_cap = max(self._scoring_topk(), 2)
        groups = []

        for b in range(B):
            vp_ids = nav_inputs['gmap_vp_ids'][b]
            gmap_b = self.gmaps[b]
            ghost_idxs = [
                i for i, vp in enumerate(vp_ids)
                if vp is not None and vp.startswith('g') and vp in gmap_b.ghost_aug_pos
            ]
            if len(ghost_idxs) < 2:
                continue

            # top-k ghosts by base logit
            g_logits = nav_logits[b, ghost_idxs]
            k = min(topk_cap, len(ghost_idxs))
            topk_loc  = torch.topk(g_logits, k).indices.cpu().tolist()
            topk_gidx = [ghost_idxs[i] for i in topk_loc]

            ep_id = str(self.envs.current_episodes()[b].episode_id)
            gt_path = self.gt_data.get(ep_id, {}).get('locations', None)
            if gt_path is None:
                continue
            gt_arr = np.asarray(gt_path)
            cur_p = list(cur_pos[b]) if hasattr(cur_pos[b], '__iter__') else cur_pos[b]
            gt_index = int(np.argmin(np.linalg.norm(gt_arr - np.asarray(cur_p), axis=1)))
            baseline = self._scoring_compute_local_ndtw(gt_path, gt_index, [cur_p, cur_p])

            oracle_deltas = [
                self._scoring_compute_local_ndtw(
                    gt_path, gt_index,
                    [cur_p, gmap_b.ghost_aug_pos[vp_ids[g_idx]].tolist()]
                ) - baseline
                for g_idx in topk_gidx
            ]

            if self._joint_ft_mode:
                ghost_etps  = nav_outs['gmap_embeds'][b][topk_gidx]
                txt_embeds  = nav_inputs['txt_embeds'][b:b+1]
            else:
                ghost_etps  = nav_outs['gmap_embeds'][b][topk_gidx].detach()
                txt_embeds  = nav_inputs['txt_embeds'][b:b+1].detach()

            extra_feats = torch.stack([
                self._score_head_extra_feat(nav_inputs['gmap_pos_fts'][b, g_idx])
                for g_idx in topk_gidx
            ])

            groups.append({
                'txt_embeds':    txt_embeds,
                'txt_masks':     nav_inputs['txt_masks'][b:b+1],
                'ghost_etps':    ghost_etps,
                'extra_feats':   extra_feats,
                'oracle_deltas': torch.tensor(oracle_deltas, dtype=torch.float32),
            })

        return groups if groups else None

    def _scoring_aux_loss(self, nav_logits, nav_outs, nav_inputs, cur_vp, cur_pos, cur_ori, task_type, stepk, teacher_actions=None):
        groups = self._scoring_candidate_score_targets(
            nav_logits, nav_outs, nav_inputs, cur_vp, cur_pos, cur_ori, task_type, stepk, teacher_actions=teacher_actions
        )
        if not groups:
            return {}

        wm_cfg    = self._cfg_get(self.config.MODEL, "WM", None)
        t_target  = float(self._cfg_get(wm_cfg, "SH_T_TARGET", 1.0)) if wm_cfg else 1.0
        t_pred    = float(self._cfg_get(wm_cfg, "SH_T_PRED",   1.0)) if wm_cfg else 1.0

        def _run_groups(groups):
            loss_list = []
            for grp in groups:
                K = grp['ghost_etps'].shape[0]
                txt_rep = grp['txt_embeds'].expand(K, -1, -1)
                tmask   = grp['txt_masks'].expand(K, -1)
                pred    = self.scoring_head(
                    txt_rep, tmask,
                    ghost_etp=grp['ghost_etps'], extra_feats=grp['extra_feats'],
                )
                delta = grp['oracle_deltas'].to(pred.device)
                loss_list.append(ScoringHead.kl_ranking_loss(pred, delta, t_target, t_pred))
            return torch.stack(loss_list).mean()

        sh_loss_tensor = None
        last_sh_loss_val = None
        if self._joint_ft_mode:
            sh_loss_tensor = _run_groups(groups)
        else:
            sh_n_update = int(self._cfg_get(wm_cfg, "SH_UPDATE_STEPS", 1)) if wm_cfg else 1
            for _ in range(sh_n_update):
                self.sh_optimizer.zero_grad()
                sh_loss = _run_groups(groups)
                last_sh_loss_val = float(sh_loss.detach())
                sh_loss.backward()
                if torch.distributed.is_initialized():
                    world_size = torch.distributed.get_world_size()
                    for param in self.scoring_head.parameters():
                        if param.grad is not None:
                            torch.distributed.all_reduce(param.grad, op=torch.distributed.ReduceOp.SUM)
                            param.grad /= world_size
                self.sh_optimizer.step()

        # ── Training diagnostics ─────────────────────────────────────────────
        spearmans, pred_top1_deltas, base_top1_deltas = [], [], []
        pred_stds, oracle_stds, top1_accs = [], [], []
        with torch.no_grad():
            for grp in groups:
                K = grp['ghost_etps'].shape[0]
                txt_rep = grp['txt_embeds'].expand(K, -1, -1)
                tmask   = grp['txt_masks'].expand(K, -1)
                pred    = self.scoring_head(
                    txt_rep, tmask,
                    ghost_etp=grp['ghost_etps'], extra_feats=grp['extra_feats'],
                ).float().cpu().numpy()
                delta = grp['oracle_deltas'].numpy()
                if len(pred) >= 2:
                    from scipy.stats import spearmanr
                    r = float(spearmanr(pred, delta).correlation)
                    if np.isfinite(r):
                        spearmans.append(r)
                    pred_stds.append(float(pred.std()))
                    oracle_stds.append(float(delta.std()))
                    top1_accs.append(float(int(np.argmax(pred)) == int(np.argmax(delta))))
                pred_top1_deltas.append(float(delta[int(np.argmax(pred))]))
                base_top1_deltas.append(float(delta[0]))  # topk_gidx[0] = base logit top-1

        out = {}
        if sh_loss_tensor is not None:
            out["sh_loss_tensor"] = sh_loss_tensor
            out["sh_kl_loss"] = float(sh_loss_tensor.detach())
        elif last_sh_loss_val is not None:
            out["sh_kl_loss"] = last_sh_loss_val
        out["num_scoring_groups"]        = len(groups)
        out["sh_spearman_train"]         = float(np.mean(spearmans))         if spearmans         else 0.0
        out["sh_pred_top1_oracle_delta"] = float(np.mean(pred_top1_deltas))  if pred_top1_deltas  else 0.0
        out["sh_base_top1_oracle_delta"] = float(np.mean(base_top1_deltas))  if base_top1_deltas  else 0.0
        out["sh_pred_std"]               = float(np.mean(pred_stds))         if pred_stds         else 0.0
        out["sh_oracle_delta_std"]       = float(np.mean(oracle_stds))       if oracle_stds       else 0.0
        out["sh_top1_acc"]               = float(np.mean(top1_accs))         if top1_accs         else 0.0
        return out

    def _scoring_actual_forward_step(self, b_idx, state, action_idx, task_type):
        gmap = state['gmap']
        nav_inputs = state['nav_inputs']
        mc_dropout = False
        net = self._unwrap_net(self.policy)
        vp_ids = nav_inputs['gmap_vp_ids'][0]
        if action_idx <= 0 or action_idx >= len(vp_ids):
            return None

        ghost_vp = vp_ids[action_idx]
        if ghost_vp is None or not ghost_vp.startswith('g') or ghost_vp not in gmap.ghost_aug_pos:
            return None
        if ghost_vp not in gmap.ghost_fronts:
            return None

        ghost_pos = gmap.ghost_aug_pos[ghost_vp]
        _, front_vp = gmap.front_to_ghost_dist(ghost_vp)
        if state['cur_vp'] not in gmap.shortest_path or front_vp not in gmap.shortest_path[state['cur_vp']]:
            return None

        back_path_nodes = gmap.shortest_path[state['cur_vp']][front_vp]
        back_path = [gmap.node_pos[vp].tolist() for vp in back_path_nodes[1:]]
        use_tryout = (
            self.config.IL.tryout
            and not self.config.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING
        )
        preview = self.envs.call_at(
            b_idx,
            "preview_nav_observation",
            {
                "source_pos": state['cur_pos'].tolist(),
                "source_ori": state['cur_ori'].tolist(),
                "back_path": back_path,
                "ghost_pos": ghost_pos.tolist(),
                "tryout": use_tryout,
            },
        )
        for pos in preview.get("path_positions", []):
            if len(state['pred_path_positions']) == 0 or pos != state['pred_path_positions'][-1]:
                state['pred_path_positions'].append(pos)

        preview_batch = self._preview_single_batch(preview["observation"], task_type)
        with self._maybe_train_mode(net, mc_dropout):
            with torch.no_grad():
                wp_outputs = self.policy.net(
                    mode="waypoint",
                    waypoint_predictor=self.waypoint_predictor,
                    observations=preview_batch,
                    in_train=False,
                )
                vp_inputs = self._vp_feature_variable(wp_outputs)
                vp_inputs.update({'mode': 'panorama'})
                pano_embeds, pano_masks = self.policy.net(**vp_inputs)
                avg_pano_embeds = torch.sum(pano_embeds * pano_masks.unsqueeze(2), 1) / \
                                  torch.sum(pano_masks, 1, keepdim=True)

        next_pos = np.array(preview["position"])
        next_ori = np.array(preview["orientation"])
        cur_vp, cand_vp, cand_pos = gmap.identify_node(
            next_pos,
            next_ori,
            wp_outputs['cand_angles'][0],
            wp_outputs['cand_distances'][0],
        )
        cand_embeds = pano_embeds[0][vp_inputs['nav_types'][0] == 1]
        gmap.update_graph(
            front_vp,
            state['stepk'] + 1,
            cur_vp,
            next_pos,
            avg_pano_embeds[0],
            cand_vp,
            cand_pos,
            cand_embeds,
            None,
        )
        if self.config.MODEL.consume_ghost and ghost_vp in gmap.ghost_pos:
            gmap.delete_ghost(ghost_vp)

        next_nav_inputs = self._nav_gmap_variable_from_maps(
            [gmap],
            [cur_vp],
            [next_pos],
            [next_ori],
            task_type,
        )
        next_nav_inputs.update({
            'mode': 'navigation',
            'txt_embeds': nav_inputs['txt_embeds'],
            'txt_masks': nav_inputs['txt_masks'],
            'return_attentions': True,
        })
        next_nav_inputs.pop('no_vp_left')
        with self._maybe_train_mode(net, mc_dropout):
            with torch.no_grad():
                nav_outs = self.policy.net(**next_nav_inputs)
        local_ndtw = self._scoring_compute_local_ndtw(
            state.get('gt_path'),
            state.get('gt_index', 0),
            state.get('pred_path_positions', []),
        )
        try:
            goal_dist = float(self.envs.call_at(
                b_idx, "point_dist_to_goal",
                {"pos": next_pos.tolist(), "is_train": True},
            ))
        except Exception:
            goal_dist = 0.0

        return {
            'gmap': gmap,
            'nav_inputs': next_nav_inputs,
            'cur_vp': cur_vp,
            'cur_pos': next_pos,
            'cur_ori': next_ori,
            'task_type': task_type,
            'stepk': state['stepk'] + 1,
            'nav_outs': nav_outs,
            'gt_path': state.get('gt_path'),
            'gt_index': state.get('gt_index', 0),
            'pred_path_positions': state.get('pred_path_positions', []),
            'local_ndtw': local_ndtw,
            'goal_dist': goal_dist,
            'wp_angles': wp_outputs['cand_angles'][0],
            'wp_distances': wp_outputs['cand_distances'][0],
            'pano_rgb': wp_outputs['pano_rgb'].detach(),
        }

    def _history_variable(self, obs):
        batch_size = obs['pano_rgb'].shape[0]
        hist_rgb_fts = obs['pano_rgb'][:, 0, ...].cuda()
        hist_pano_rgb_fts = obs['pano_rgb'].cuda()
        hist_pano_ang_fts = obs['pano_angle_fts'].unsqueeze(0).expand(batch_size, -1, -1).cuda()

        return hist_rgb_fts, hist_pano_rgb_fts, hist_pano_ang_fts

    @staticmethod
    def _pause_envs(envs, batch, envs_to_pause):
        if len(envs_to_pause) > 0:
            state_index = list(range(envs.num_envs))
            for idx in reversed(envs_to_pause):
                state_index.pop(idx)
                envs.pause_at(idx)
            
            for k, v in batch.items():
                batch[k] = v[state_index]
        return envs, batch

    def train(self):
        self._set_config()
        wm_cfg = self._cfg_get(self.config.MODEL, "WM", None)
        train_sh = bool(self._cfg_get(wm_cfg, "TRAIN_SCORE_HEAD", False)) if wm_cfg is not None else False
        if train_sh or self.config.MODEL.task_type == 'rxr':
            self._load_gt_data()

        observation_space, action_space = self._init_envs()
        start_iter = self._initialize_policy(
            self.config,
            self.config.IL.load_from_ckpt,
            observation_space=observation_space,
            action_space=action_space,
        )

        total_iter = self.config.IL.iters
        log_every  = self.config.IL.log_every
        writer     = TensorboardWriter(self.config.TENSORBOARD_DIR if self.local_rank < 1 else None)

        self.scaler = GradScaler()
        logger.info('Traning Starts... GOOD LUCK!')

        if self.config.local_rank < 1:
            config_path = os.path.join(self.config.CHECKPOINT_FOLDER, "config.yaml")
            with open(config_path, "w") as f:
                f.write(self.config.dump())
            logger.info(f"Configuration saved to {config_path}")
        
        for idx in range(start_iter, total_iter, log_every):
            interval = min(log_every, max(total_iter-idx, 0))
            cur_iter = idx + interval

            sample_ratio = self.config.IL.sample_ratio ** ((idx) // self.config.IL.decay_interval + 1)

            if sample_ratio <= 0.15:
                sample_ratio = 0.0
            logger.info(f"sample ratio: {sample_ratio}")
            logs = self._train_interval(interval, self.config.IL.ml_weight, sample_ratio)

            if self.local_rank < 1:
                loss_str = f'iter {cur_iter}: '
                for k, v in logs.items():
                    logs[k] = np.mean(v)
                    loss_str += f'{k}: {logs[k]:.3f}, '
                    writer.add_scalar(f'loss/{k}', logs[k], cur_iter)
                if self._joint_ft_mode and self.joint_optimizer is not None:
                    current_lr = self.joint_optimizer.param_groups[0]['lr']
                    for pg in self.joint_optimizer.param_groups:
                        pg_name = pg.get('name', 'joint')
                        writer.add_scalar(f'train/joint_lr_{pg_name}', pg['lr'], cur_iter)
                else:
                    current_lr = self.optimizer.param_groups[0]['lr']
                writer.add_scalar('train/lr', current_lr, cur_iter)
                logger.info(loss_str)
                logger.info(f"lr: {current_lr}")
                self.save_checkpoint(cur_iter)
        
    def _train_interval(self, interval, ml_weight, sample_ratio):
        if self._sh_only_mode:
            # Phase 1: base fully frozen — eval mode for deterministic features
            self.policy.eval()
        else:
            self.policy.train()
            if self.world_size > 1:
                self.policy.net.module.rgb_encoder.eval()
                self.policy.net.module.depth_encoder.eval()
            else:
                self.policy.net.rgb_encoder.eval()
                self.policy.net.depth_encoder.eval()
        self.waypoint_predictor.eval()

        # In joint mode, also keep the teacher frozen and in eval
        if self._joint_ft_mode and self.teacher_vln_bert is not None:
            self.teacher_vln_bert.eval()

        if self.local_rank < 1:
            pbar = tqdm.trange(interval, leave=False, dynamic_ncols=True)
        else:
            pbar = range(interval)
        self.logs = defaultdict(list)

        self.sap_loss = 0.
        for idx in pbar:
            if self._joint_ft_mode:
                self.joint_optimizer.zero_grad()
            elif not self._sh_only_mode:
                self.optimizer.zero_grad()
            self.loss = 0.

            with autocast():
                self.rollout('train', ml_weight, sample_ratio)
            if self._sh_only_mode:
                # Phase 1: SH already updated inside rollout via sh_optimizer; skip base IL update
                pass
            elif isinstance(self.loss, torch.Tensor) and self.loss.requires_grad:
                self.scaler.scale(self.loss).backward()
                if self._joint_ft_mode:
                    self.scaler.step(self.joint_optimizer)
                else:
                    self.scaler.step(self.optimizer)
                    self.scheduler.step()
                self.scaler.update()

            if self.local_rank < 1:
                pbar.set_postfix({'iter': f'{idx+1}/{interval}'})
        return deepcopy(self.logs)

    @torch.no_grad()
    def _eval_checkpoint(
        self,
        checkpoint_path: str,
        writer: TensorboardWriter,
        checkpoint_index: int = 0,
    ):
        if self.local_rank < 1:
            logger.info(f"checkpoint_path: {checkpoint_path}")
        self.config.defrost()
        self.config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
        self.config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
        self.config.IL.ckpt_to_load = checkpoint_path
        # self.config.TASK_CONFIG.TASK.MEASUREMENTS.append('POSITION_INFER')
        if self.config.VIDEO_OPTION:
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("TOP_DOWN_MAP_VLNCE")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("DISTANCE_TO_GOAL")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("SUCCESS")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("SPL")
            self.config.VIDEO_DIR = self.config.VIDEO_DIR + "_" + self.config.EVAL.SPLIT
            os.makedirs(self.config.VIDEO_DIR, exist_ok=True)
            shift = 0.
            orient_dict = {
                'Back': [0, math.pi + shift, 0],            # Back
                'Down': [-math.pi / 2, 0 + shift, 0],       # Down
                'Front':[0, 0 + shift, 0],                  # Front
                'Right':[0, math.pi / 2 + shift, 0],        # Right
                'Left': [0, 3 / 2 * math.pi + shift, 0],    # Left
                'Up':   [math.pi / 2, 0 + shift, 0],        # Up
            }
            sensor_uuids = []
            H = 224
            for sensor_type in ["RGB"]:
                sensor = getattr(self.config.TASK_CONFIG.SIMULATOR, f"{sensor_type}_SENSOR")
                for camera_id, orient in orient_dict.items():
                    camera_template = f"{sensor_type}{camera_id}"
                    camera_config = deepcopy(sensor)
                    camera_config.WIDTH = H
                    camera_config.HEIGHT = H
                    camera_config.ORIENTATION = orient
                    camera_config.UUID = camera_template.lower()
                    camera_config.HFOV = 90
                    sensor_uuids.append(camera_config.UUID)
                    setattr(self.config.TASK_CONFIG.SIMULATOR, camera_template, camera_config)
                    self.config.TASK_CONFIG.SIMULATOR.AGENT_0.SENSORS.append(camera_template)
        self.config.freeze()

        if self.config.EVAL.SAVE_RESULTS:
            fname = os.path.join(
                self.config.RESULTS_DIR,
                f"stats_ckpt_{checkpoint_index}_{self.config.TASK_CONFIG.DATASET.SPLIT}.json",
            )
            if os.path.exists(fname) and not os.path.isfile(self.config.EVAL.CKPT_PATH_DIR):
                print("skipping -- evaluation exists.")
                return

        if self.config.EVAL.fast_eval:
            episodes_allowed = self.traj[::5]
        elif self.config.EVAL.EPISODE_ID:
            episodes_allowed = self.config.EVAL.EPISODE_ID
        else:
            episodes_allowed = self.traj
        self.envs = construct_envs(
            self.config, 
            get_env_class(self.config.ENV_NAME),
            episodes_allowed=episodes_allowed,
            auto_reset_done=False, # unseen: 11006 
        )
        dataset_length = sum(self.envs.number_of_episodes)
        print('local rank:', self.local_rank, '|', 'dataset length:', dataset_length)

        obs_transforms = get_active_obs_transforms(self.config)
        observation_space = apply_obs_transforms_obs_space(
            self.envs.observation_spaces[0], obs_transforms
        )
        self._initialize_policy(
            self.config,
            load_from_ckpt=True,
            observation_space=observation_space,
            action_space=self.envs.action_spaces[0],
        )
        self.policy.eval()
        self.waypoint_predictor.eval()

        # oracle_ndtw reranker requires gt_data at eval time
        wm_cfg_eval = self._cfg_get(self.config.MODEL, "WM", None)
        eval_rerank  = bool(self._cfg_get(wm_cfg_eval, "EVAL_ENABLE_RERANK", False)) if wm_cfg_eval else False
        score_mode   = str(self._cfg_get(wm_cfg_eval, "SCORE_MODE", "")) if wm_cfg_eval else ""
        if eval_rerank and score_mode == "oracle_ndtw":
            if not hasattr(self, 'split'):
                self.split = self.config.TASK_CONFIG.DATASET.SPLIT
            self._load_gt_data()
            print(f"[oracle_ndtw] gt_data loaded: {len(self.gt_data)} episodes", flush=True)

        # SH diagnostics: load gt_data whenever SH is present (regardless of rerank mode)
        self.sh_diag = defaultdict(list)
        if self.scoring_head is not None and not hasattr(self, 'gt_data'):
            if not hasattr(self, 'split'):
                self.split = self.config.TASK_CONFIG.DATASET.SPLIT
            self._load_gt_data()
            print(f"[SH diag] gt_data loaded: {len(self.gt_data)} episodes", flush=True)

        if self.config.EVAL.EPISODE_COUNT == -1:
            eps_to_eval = sum(self.envs.number_of_episodes)
        else:
            eps_to_eval = min(self.config.EVAL.EPISODE_COUNT, sum(self.envs.number_of_episodes))
        self.stat_eps = {}
        self.pbar = tqdm.tqdm(total=eps_to_eval) if self.config.use_pbar else None

        while len(self.stat_eps) < eps_to_eval:
            self.rollout('eval')

        self.envs.close()

        if self.sh_diag and self.local_rank < 1:
            print("\n[SH Diagnostics]", flush=True)
            for k, vs in self.sh_diag.items():
                if vs:
                    print(f"  {k}: {np.mean(vs):.4f} (n={len(vs)})", flush=True)

        if self.world_size > 1:
            distr.barrier()
        aggregated_states = {}
        num_episodes = len(self.stat_eps)
        first_metrics = next(iter(self.stat_eps.values()))
        
        for stat_key in first_metrics.keys():
            # 값이 문자열(str)이면 평균 계산 건너뛰기
            if isinstance(first_metrics[stat_key], str):
                continue
                
            try:
                aggregated_states[stat_key] = (
                    sum(v[stat_key] for v in self.stat_eps.values()) / num_episodes
                )
            except TypeError:
                pass # 혹시 모를 에러 방지
        total = torch.tensor(num_episodes).cuda()
        if self.world_size > 1:
            distr.reduce(total,dst=0)
        total = total.item()

        if self.world_size > 1:
            logger.info(f"rank {self.local_rank}'s {num_episodes}-episode results: {aggregated_states}")
            for k,v in aggregated_states.items():
                v = torch.tensor(v*num_episodes).cuda()
                cat_v = gather_list_and_concat(v,self.world_size)
                v = (sum(cat_v)/total).item()
                aggregated_states[k] = v
        
        split = self.config.TASK_CONFIG.DATASET.SPLIT
        fname = os.path.join(
            self.config.RESULTS_DIR,
            f"stats_ep_ckpt_{checkpoint_index}_{split}_r{self.local_rank}_w{self.world_size}.json",
        )
        with open(fname, "w") as f:
            json.dump(self.stat_eps, f, indent=2)

        if self.local_rank < 1:
            if self.config.EVAL.SAVE_RESULTS:
                fname = os.path.join(
                    self.config.RESULTS_DIR,
                    f"stats_ckpt_{checkpoint_index}_{split}.json",
                )
                with open(fname, "w") as f:
                    json.dump(aggregated_states, f, indent=2)

            logger.info(f"Episodes evaluated: {total}")
            checkpoint_num = checkpoint_index + 1
            for k, v in aggregated_states.items():
                logger.info(f"Average episode {k}: {v:.6f}")
                writer.add_scalar(f"eval_{k}/{split}", v, checkpoint_num)
            print(f"Episodes evaluated: {total}")

    @torch.no_grad()
    def inference(self):
        checkpoint_path = self.config.INFERENCE.CKPT_PATH
        logger.info(f"checkpoint_path: {checkpoint_path}")
        self.config.defrost()
        self.config.IL.ckpt_to_load = checkpoint_path
        self.config.TASK_CONFIG.DATASET.SPLIT = self.config.INFERENCE.SPLIT
        self.config.TASK_CONFIG.DATASET.ROLES = ["guide"]
        self.config.TASK_CONFIG.DATASET.LANGUAGES = self.config.INFERENCE.LANGUAGES
        self.config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
        self.config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
        self.config.TASK_CONFIG.TASK.MEASUREMENTS = ['POSITION_INFER']
        self.config.TASK_CONFIG.TASK.SENSORS = [s for s in self.config.TASK_CONFIG.TASK.SENSORS if "INSTRUCTION" in s]
        self.config.SIMULATOR_GPU_IDS = [self.config.SIMULATOR_GPU_IDS[self.config.local_rank]]

        resize_config = self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES
        crop_config = self.config.RL.POLICY.OBS_TRANSFORMS.CENTER_CROPPER_PER_SENSOR.SENSOR_CROPS
        task_config = self.config.TASK_CONFIG
        camera_orientations = get_camera_orientations12()
        for sensor_type in ["RGB", "DEPTH"]:
            resizer_size = dict(resize_config)[sensor_type.lower()]
            cropper_size = dict(crop_config)[sensor_type.lower()]
            sensor = getattr(task_config.SIMULATOR, f"{sensor_type}_SENSOR")
            for action, orient in camera_orientations.items():
                camera_template = f"{sensor_type}_{action}"
                camera_config = deepcopy(sensor)
                camera_config.ORIENTATION = camera_orientations[action]
                camera_config.UUID = camera_template.lower()
                setattr(task_config.SIMULATOR, camera_template, camera_config)
                task_config.SIMULATOR.AGENT_0.SENSORS.append(camera_template)
                resize_config.append((camera_template.lower(), resizer_size))
                crop_config.append((camera_template.lower(), cropper_size))
        self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES = resize_config
        self.config.RL.POLICY.OBS_TRANSFORMS.CENTER_CROPPER_PER_SENSOR.SENSOR_CROPS = crop_config
        self.config.TASK_CONFIG = task_config
        self.config.SENSORS = task_config.SIMULATOR.AGENT_0.SENSORS
        self.config.freeze()

        torch.cuda.set_device(self.device)
        self.world_size = self.config.GPU_NUMBERS
        self.local_rank = self.config.local_rank
        if self.world_size > 1:
            distr.init_process_group(backend='nccl', init_method='env://')
            self.device = self.config.TORCH_GPU_IDS[self.local_rank]
            torch.cuda.set_device(self.device)
            self.config.defrost()
            self.config.TORCH_GPU_ID = self.config.TORCH_GPU_IDS[self.local_rank]
            self.config.freeze()
        self.traj = self.collect_infer_traj()
        
        self.envs = construct_envs(
            self.config, 
            get_env_class(self.config.ENV_NAME),
            episodes_allowed=self.traj,
            auto_reset_done=False,
        )

        obs_transforms = get_active_obs_transforms(self.config)
        observation_space = apply_obs_transforms_obs_space(
            self.envs.observation_spaces[0], obs_transforms
        )
        self._initialize_policy(
            self.config,
            load_from_ckpt=True,
            observation_space=observation_space,
            action_space=self.envs.action_spaces[0],
        )
        self.policy.eval()
        self.waypoint_predictor.eval()

        if self.config.INFERENCE.EPISODE_COUNT == -1:
            eps_to_infer = sum(self.envs.number_of_episodes)
        else:
            eps_to_infer = min(self.config.INFERENCE.EPISODE_COUNT, sum(self.envs.number_of_episodes))
        self.path_eps = defaultdict(list)
        self.inst_ids: Dict[str, int] = {}
        self.pbar = tqdm.tqdm(total=eps_to_infer)

        while len(self.path_eps) < eps_to_infer:
            self.rollout('infer')
        self.envs.close()

        if self.world_size > 1:
            aggregated_path_eps = [None for _ in range(self.world_size)]
            distr.all_gather_object(aggregated_path_eps, self.path_eps)
            tmp_eps_dict = {}
            for x in aggregated_path_eps:
                tmp_eps_dict.update(x)
            self.path_eps = tmp_eps_dict

            aggregated_inst_ids = [None for _ in range(self.world_size)]
            distr.all_gather_object(aggregated_inst_ids, self.inst_ids)
            tmp_inst_dict = {}
            for x in aggregated_inst_ids:
                tmp_inst_dict.update(x)
            self.inst_ids = tmp_inst_dict


        if self.config.MODEL.task_type == "r2r":
            with open(self.config.INFERENCE.PREDICTIONS_FILE, "w") as f:
                json.dump(self.path_eps, f, indent=2)
            logger.info(f"Predictions saved to: {self.config.INFERENCE.PREDICTIONS_FILE}")
        else:  # use 'rxr' format for rxr-habitat leaderboard
            preds = []
            for k,v in self.path_eps.items():
                # save only positions that changed
                path = [v[0]["position"]]
                for p in v[1:]:
                    if p["position"] != path[-1]: path.append(p["position"])
                preds.append({"instruction_id": self.inst_ids[k], "path": path})
            preds.sort(key=lambda x: x["instruction_id"])
            with jsonlines.open(self.config.INFERENCE.PREDICTIONS_FILE, mode="w") as writer:
                writer.write_all(preds)
            logger.info(f"Predictions saved to: {self.config.INFERENCE.PREDICTIONS_FILE}")

    def get_pos_ori(self):
        pos_ori = self.envs.call(['get_pos_ori']*self.envs.num_envs)
        pos = [x[0] for x in pos_ori]
        ori = [x[1] for x in pos_ori]
        return pos, ori

    def _nav_gmap_imag_variable_single(self, b_idx, orig_nav_inputs,
                                        imag_cur_vp, imag_cur_pos, imag_cur_ori,
                                        visited_ghosts):
        """Single-batch nav_inputs for one imagined step (graph-only, Stage A)."""
        gmap = self.gmaps[b_idx]
        vp_ids = orig_nav_inputs['gmap_vp_ids'][b_idx]
        L = len(vp_ids)
        orig_max_L = orig_nav_inputs['gmap_img_fts'].shape[1]

        new_pos_fts = gmap.get_pos_fts(imag_cur_vp, imag_cur_pos, imag_cur_ori, vp_ids)
        new_pos_fts_t = torch.from_numpy(new_pos_fts).float().unsqueeze(0).cuda()
        if L < orig_max_L:
            new_pos_fts_t = F.pad(new_pos_fts_t, (0, 0, 0, orig_max_L - L))

        new_visited = orig_nav_inputs['gmap_visited_masks'][b_idx].clone()
        for idx, vp in enumerate(vp_ids):
            if vp in visited_ghosts and idx < new_visited.shape[0]:
                new_visited[idx] = True

        return {
            'gmap_vp_ids':          [vp_ids],
            'gmap_step_ids':        orig_nav_inputs['gmap_step_ids'][b_idx:b_idx+1],
            'gmap_img_fts':         orig_nav_inputs['gmap_img_fts'][b_idx:b_idx+1],
            'gmap_pos_fts':         new_pos_fts_t,
            'gmap_masks':           orig_nav_inputs['gmap_masks'][b_idx:b_idx+1],
            'gmap_visited_masks':   new_visited.unsqueeze(0),
            'gmap_pair_dists':      orig_nav_inputs['gmap_pair_dists'][b_idx:b_idx+1],
            'gmap_task_embeddings': orig_nav_inputs['gmap_task_embeddings'][b_idx:b_idx+1],
            'mode':                 'navigation',
            'txt_embeds':           orig_nav_inputs['txt_embeds'][b_idx:b_idx+1],
            'txt_masks':            orig_nav_inputs['txt_masks'][b_idx:b_idx+1],
            'return_attentions':    True,
        }

    def rollout(self, mode, ml_weight=None, sample_ratio=None):
        if mode == 'train':
            feedback = 'sample'
        elif mode == 'eval' or mode == 'infer':
            feedback = 'argmax'
        else:
            raise NotImplementedError

        self.envs.resume_all()
        observations = self.envs.reset()
 
        instr_max_len = self.config.IL.max_text_len
        instr_pad_id = 1
        if self.config.MODEL.task_type == 'r2r':
            task_type = 1
        elif self.config.MODEL.task_type == 'rxr':
            task_type = 2
        else:
            print("self.config.MODEL.task_type Error")
        observations = extract_instruction_tokens(observations, self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
                                                  max_length=instr_max_len, pad_id=instr_pad_id, task_type=task_type)
        batch = batch_obs(observations, self.device)
        batch = apply_obs_transforms_batch(batch, self.obs_transforms)

        if mode == 'eval':
            env_to_pause = [i for i, ep in enumerate(self.envs.current_episodes()) 
                            if ep.episode_id in self.stat_eps]    
            self.envs, batch = self._pause_envs(self.envs, batch, env_to_pause)
            if self.envs.num_envs == 0: return
        if mode == 'infer':
            env_to_pause = [i for i, ep in enumerate(self.envs.current_episodes()) 
                            if ep.episode_id in self.path_eps]
            self.envs, batch = self._pause_envs(self.envs, batch, env_to_pause) 
            if self.envs.num_envs == 0: return
            curr_eps = self.envs.current_episodes()
            for i in range(self.envs.num_envs):
                if self.config.MODEL.task_type == 'rxr':
                    ep_id = curr_eps[i].episode_id
                    k = curr_eps[i].instruction.instruction_id
                    self.inst_ids[ep_id] = int(k)

        # encode instructions
        all_txt_ids = batch['instruction']
        all_txt_task_encoding = batch['txt_task_encoding']
        all_txt_masks = (all_txt_ids != instr_pad_id)
        all_txt_embeds = self.policy.net(
            mode='language',
            txt_ids=all_txt_ids,
            txt_task_encoding=all_txt_task_encoding,
            txt_masks=all_txt_masks,
        )

        scoring_eval_on = self._scoring_enabled_for_rollout(mode)
        print(f"[SH] rollout mode={mode} scoring_eval_on={scoring_eval_on} scoring_reranker={self.scoring_reranker}", flush=True)
        dump_instr_attn = (
            bool(getattr(self.config.MODEL, "DUMP_INSTR_ATTN", False))
            and (mode in ["eval", "infer"])
            and self.local_rank < 1
        )
        attn_dir = None
        attn_states = None
        if dump_instr_attn:
            base_attn_dir = str(
                getattr(
                    self.config.MODEL,
                    "INSTR_ATTN_DIR",
                    "/data/kyungjun/VLN/ETPNav/attn_dump",
                )
            )
            task_tag = str(getattr(self.config.MODEL, "task_type", "unknown"))
            attn_dir = os.path.join(base_attn_dir, task_tag)
            os.makedirs(attn_dir, exist_ok=True)

            def _detokenize_fallback(tokens: List[str]) -> str:
                # Fallback detokenizer when tokenizer isn't available.
                if any("▁" in t for t in tokens):
                    # sentencepiece-style (XLM-R)
                    s = "".join([t.replace("▁", " ") for t in tokens])
                    return " ".join(s.split())
                # wordpiece-style (BERT)
                out = []
                for tok in tokens:
                    if len(out) == 0:
                        out.append(tok)
                        continue
                    if tok.startswith("##"):
                        out[-1] = out[-1] + tok[2:]
                    else:
                        out.append(tok)
                return " ".join(out)

            def _build_merge_groups(tokens_masked: List[str], special_tokens=None):
                # Build word-level groups over subword tokens.
                # Returns (merged_tokens, groups) where groups is a list of lists of indices into tokens_masked.
                special = set(special_tokens) if special_tokens is not None else set()
                if len(special) == 0:
                    special = {
                        "[PAD]", "[CLS]", "[SEP]",
                        "<pad>", "<s>", "</s>", "<unk>", "<mask>",
                    }

                is_wordpiece = any(t.startswith("##") for t in tokens_masked)
                is_sentencepiece = (not is_wordpiece) and any("▁" in t for t in tokens_masked)

                merged_tokens = []
                groups = []
                for j, tok in enumerate(tokens_masked):
                    if tok in special:
                        continue

                    if is_wordpiece:
                        if tok.startswith("##") and len(merged_tokens) > 0:
                            merged_tokens[-1] = merged_tokens[-1] + tok[2:]
                            groups[-1].append(j)
                        else:
                            merged_tokens.append(tok)
                            groups.append([j])
                    elif is_sentencepiece:
                        # XLM-R sentencepiece: tokens starting with '▁' typically begin a new word.
                        if tok.startswith("▁") or len(merged_tokens) == 0:
                            clean = tok[1:] if tok.startswith("▁") else tok
                            merged_tokens.append(clean)
                            groups.append([j])
                        else:
                            merged_tokens[-1] = merged_tokens[-1] + tok
                            groups[-1].append(j)
                    else:
                        merged_tokens.append(tok)
                        groups.append([j])

                # normalize empty strings (can happen with standalone '▁')
                merged_tokens = [t if t != "" else "_" for t in merged_tokens]
                return merged_tokens, groups

            def _cross_attn_token_weights(cross_attn_scores, env_idx: int, query_idx: int) -> torch.Tensor:
                # cross_attn_scores: Tensor (B, H, Q, L) or list/tuple of such.
                # Return: (L,) averaged over heads (and layers if list) with softmax over L.
                if cross_attn_scores is None:
                    return torch.empty(0)

                def _one(scores: torch.Tensor) -> torch.Tensor:
                    s = scores
                    if s.dim() == 4:
                        s = s[int(env_idx)]
                    # now (H, Q, L)
                    probs = torch.softmax(s, dim=-1)
                    if probs.dim() == 3 and 0 <= int(query_idx) < int(probs.shape[1]):
                        return probs[:, int(query_idx), :].mean(dim=0)
                    return probs.mean(dim=(0, 1))

                if isinstance(cross_attn_scores, (list, tuple)):
                    per_layer = [_one(x) for x in cross_attn_scores if x is not None]
                    if len(per_layer) == 0:
                        return torch.empty(0)
                    return torch.stack(per_layer, dim=0).mean(dim=0)

                return _one(cross_attn_scores)

            def _finalize_attn_state(state: dict):
                if state is None or len(state.get("rows", [])) == 0:
                    return
                import warnings
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                # RxR can include multilingual tokens; if the current font lacks glyphs
                # matplotlib emits very noisy RuntimeWarnings. Suppress them.
                warnings.filterwarnings(
                    "ignore",
                    message=r"Glyph .* missing from current font.*",
                    category=RuntimeWarning,
                )
                try:
                    matplotlib.rcParams["font.family"] = ["DejaVu Sans"]
                except Exception:
                    pass

                rows = np.stack(state["rows"], axis=0)  # (T, M)
                tokens = state["merged_tokens"]

                fig_w = max(10, min(30, 0.35 * max(1, len(tokens))))
                fig_h = max(6, min(20, 0.25 * max(1, rows.shape[0])))
                fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))
                im = ax.imshow(rows, aspect="auto", cmap="viridis")
                ax.set_ylabel("Step")
                ax.set_xlabel("Token")
                ax.set_title(state.get("title", "instruction attention"))
                fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)

                # ticks (cap at ~200 labels)
                x_stride = max(1, int(math.ceil(len(tokens) / 200)))
                x_pos = list(range(0, len(tokens), x_stride))
                ax.set_xticks(x_pos)
                ax.set_xticklabels(
                    [tokens[j] for j in x_pos],
                    rotation=0,
                    fontsize=7,
                    ha="center",
                )

                y_stride = max(1, int(math.ceil(rows.shape[0] / 50)))
                y_pos = list(range(0, rows.shape[0], y_stride))
                ax.set_yticks(y_pos)
                ax.set_yticklabels([str(state["steps"][j]) for j in y_pos], fontsize=8)

                fig.tight_layout()
                fig.savefig(state["heatmap_path"], dpi=200)
                plt.close(fig)

            tokenizer_path = str(
                getattr(
                    self.config.MODEL,
                    "TOKENIZER_PATH",
                    "/data/kyungjun/VLN/ETP-R1/bert_config/xlm-roberta-base",
                )
            )
            if (not hasattr(self, "_attn_tokenizer")) or getattr(self, "_attn_tokenizer_path", None) != tokenizer_path:
                self._attn_tokenizer = None
                self._attn_tokenizer_backend = None
                try:
                    from transformers import AutoTokenizer

                    self._attn_tokenizer = AutoTokenizer.from_pretrained(
                        tokenizer_path, use_fast=True, local_files_only=True
                    )
                    self._attn_tokenizer_backend = "transformers"
                except Exception:
                    try:
                        import sentencepiece as spm

                        sp = spm.SentencePieceProcessor()
                        sp.Load(os.path.join(tokenizer_path, "sentencepiece.bpe.model"))
                        self._attn_tokenizer = sp
                        self._attn_tokenizer_backend = "sentencepiece"
                    except Exception as e:
                        logger.warning(
                            f"[attn_dump] failed to load tokenizer from {tokenizer_path}: {e}"
                        )
                self._attn_tokenizer_path = tokenizer_path

            tokenizer = getattr(self, "_attn_tokenizer", None)
            tokenizer_backend = getattr(self, "_attn_tokenizer_backend", None)
            if tokenizer_backend == "transformers" and tokenizer is not None:
                try:
                    special_tokens = set(tokenizer.all_special_tokens)
                except Exception:
                    special_tokens = set()
            elif tokenizer_backend == "sentencepiece" and tokenizer is not None:
                special_tokens = {"<pad>", "<s>", "</s>", "<unk>", "<mask>"}
            else:
                special_tokens = set()

            curr_eps = self.envs.current_episodes()
            attn_states = []
            for i in range(self.envs.num_envs):
                ep = curr_eps[i]
                ep_id = getattr(ep, "episode_id", "unknown_ep")
                scene_id = getattr(ep, "scene_id", "unknown_scene")
                scene_id_safe = str(scene_id).replace("/", "_")
                inst_obj = getattr(ep, "instruction", None)
                inst_id = getattr(inst_obj, "instruction_id", None) if inst_obj is not None else None

                ids_1d = all_txt_ids[i].detach().long().cpu().tolist()
                masks_1d = all_txt_masks[i].detach().long().cpu().tolist()

                if tokenizer_backend == "transformers" and tokenizer is not None:
                    tokens_all = tokenizer.convert_ids_to_tokens(ids_1d)
                elif tokenizer_backend == "sentencepiece" and tokenizer is not None:
                    tokens_all = [tokenizer.IdToPiece(int(t)) for t in ids_1d]
                else:
                    tokens_all = [f"<id:{int(t)}>" for t in ids_1d]

                mask_idx = [j for j, m in enumerate(masks_1d) if int(m) == 1]
                tokens_masked = [tokens_all[j] for j in mask_idx]

                if tokenizer_backend == "transformers" and tokenizer is not None:
                    detok = tokenizer.convert_tokens_to_string(
                        [t for t in tokens_masked if t not in special_tokens]
                    )
                elif tokenizer_backend == "sentencepiece" and tokenizer is not None:
                    detok = tokenizer.DecodePieces(
                        [t for t in tokens_masked if t not in special_tokens]
                    )
                else:
                    detok = _detokenize_fallback([t for t in tokens_masked if t not in special_tokens])

                merged_tokens, merge_groups = _build_merge_groups(tokens_masked, special_tokens=special_tokens)

                tokens_path = os.path.join(
                    attn_dir,
                    f"attn_{mode}_ep{ep_id}_{scene_id_safe}_rank{self.local_rank}_tokens.txt",
                )
                heatmap_path = os.path.join(
                    attn_dir,
                    f"attn_{mode}_ep{ep_id}_{scene_id_safe}_rank{self.local_rank}_heatmap.png",
                )

                try:
                    with open(tokens_path, "w") as f:
                        f.write(f"episode_id: {ep_id}\n")
                        f.write(f"scene_id: {scene_id}\n")
                        f.write(f"instruction_id: {inst_id}\n")
                        f.write(f"tokenizer_path: {tokenizer_path}\n")
                        f.write(f"tokenizer_backend: {tokenizer_backend}\n")
                        f.write("\n[tokens_masked]\n")
                        f.write(" ".join(tokens_masked) + "\n")
                        f.write("\n[detokenized]\n")
                        f.write(detok + "\n")
                        f.write("\n[action_cross_attn_per_step]  # step\taction_idx\ttop_tokens (token:weight)\n")
                except Exception as e:
                    logger.warning(f"[attn_dump] failed to write tokens txt: {e}")

                attn_states.append(
                    {
                        "episode_id": ep_id,
                        "scene_id": scene_id,
                        "instruction_id": inst_id,
                        "mask_idx": mask_idx,
                        "tokens_masked": tokens_masked,
                        "merged_tokens": merged_tokens,
                        "merge_groups": merge_groups,
                        "tokens_path": tokens_path,
                        "heatmap_path": heatmap_path,
                        "rows": [],
                        "steps": [],
                        "actions": [],
                        "title": f"ep{ep_id} {scene_id_safe}",
                        "finalize": _finalize_attn_state,
                        "cross_token_weights": _cross_attn_token_weights,
                    }
                )

        loss = 0.
        total_actions = 0.
        
        not_done_index = list(range(self.envs.num_envs)) 
        have_real_pos = (mode == 'train' or self.config.VIDEO_OPTION) 
        ghost_aug = self.config.IL.ghost_aug if mode == 'train' else 0
        self.gmaps = [GraphMap(have_real_pos, 
                               self.config.IL.loc_noise, 
                               self.config.MODEL.merge_ghost, 
                               ghost_aug) for _ in range(self.envs.num_envs)]
        
        for gmap in self.gmaps:
            gmap.collisions = []

        prev_vp = [None] * self.envs.num_envs
        step_col_counts = [0] * self.envs.num_envs
        last_col_counts = [0] * self.envs.num_envs

        for stepk in range(self.max_len): 
            total_actions += self.envs.num_envs
            txt_masks = all_txt_masks
            txt_embeds = all_txt_embeds
            
            wp_outputs = self.policy.net(
                mode = "waypoint",
                waypoint_predictor = self.waypoint_predictor,
                observations = batch,
                in_train = (mode == 'train' and self.config.IL.waypoint_aug), 
            )

            # pano encoder
            vp_inputs = self._vp_feature_variable(wp_outputs)
            vp_inputs.update({
                'mode': 'panorama',
            })
            pano_embeds, pano_masks = self.policy.net(**vp_inputs)
            avg_pano_embeds = torch.sum(pano_embeds * pano_masks.unsqueeze(2), 1) / \
                              torch.sum(pano_masks, 1, keepdim=True)

            cur_pos, cur_ori = self.get_pos_ori()
            cur_vp, cand_vp, cand_pos = [], [], []
            for i in range(self.envs.num_envs):
                cur_vp_i, cand_vp_i, cand_pos_i = self.gmaps[i].identify_node(
                    cur_pos[i], cur_ori[i], wp_outputs['cand_angles'][i], wp_outputs['cand_distances'][i]
                )
                cur_vp.append(cur_vp_i)
                cand_vp.append(cand_vp_i)
                cand_pos.append(cand_pos_i) 
            
            if mode == 'train' or self.config.VIDEO_OPTION:
                cand_real_pos = []
                for i in range(self.envs.num_envs):
                    cand_real_pos_i = [
                        self.envs.call_at(i, "get_cand_real_pos", {"angle": ang, "forward": dis})
                        for ang, dis in zip(wp_outputs['cand_angles'][i], wp_outputs['cand_distances'][i])
                    ]
                    cand_real_pos.append(cand_real_pos_i)
            else:
                cand_real_pos = [None] * self.envs.num_envs

            for i in range(self.envs.num_envs):
                cur_embeds = avg_pano_embeds[i]
                cand_embeds = pano_embeds[i][vp_inputs['nav_types'][i]==1] 
                self.gmaps[i].update_graph(prev_vp[i], stepk+1,
                                        cur_vp[i], cur_pos[i], cur_embeds,
                                        cand_vp[i], cand_pos[i], cand_embeds,
                                        cand_real_pos[i])

            nav_inputs = self._nav_gmap_variable(cur_vp, cur_pos, cur_ori, task_type)
            nav_inputs.update({
                'mode': 'navigation',
                'txt_embeds': txt_embeds, 
                'txt_masks': txt_masks,
                # Stage-A needs cross_attn_scores even when attention dumping is off.
                'return_attentions': dump_instr_attn or scoring_eval_on,
            })
            no_vp_left = nav_inputs.pop('no_vp_left') 
            nav_outs = self.policy.net(**nav_inputs)
            nav_logits = nav_outs['global_logits']

            if scoring_eval_on:
                scoring_out = self.scoring_reranker.rerank(
                    nav_outs=nav_outs,
                    txt_masks=all_txt_masks,
                    trainer=self,
                    nav_inputs=nav_inputs,
                    gmaps=self.gmaps,
                    cur_vp=cur_vp,
                    cur_pos=cur_pos,
                    cur_ori=cur_ori,
                    task_type=task_type,
                    stepk=stepk,
                    scoring_head=self.scoring_head,
                )
                self._log_scoring_debug(stepk, nav_outs, scoring_out)
                nav_logits = scoring_out['reranked_logits']

            if (mode == 'eval'
                    and self.scoring_head is not None
                    and self.scoring_reranker is not None
                    and hasattr(self, 'gt_data')):
                step_diag = self.scoring_reranker.diagnose_sh(
                    nav_outs=nav_outs,
                    txt_masks=all_txt_masks,
                    trainer=self,
                    nav_inputs=nav_inputs,
                    gmaps=self.gmaps,
                    cur_pos=cur_pos,
                    scoring_head=self.scoring_head,
                )
                for k, vs in step_diag.items():
                    self.sh_diag[k].extend(vs)

            if mode in ['eval', 'infer']:
                # instruction 블라인드 처리 → visual bias 추출
                empty_masks = torch.zeros_like(txt_masks, dtype=torch.bool)
                empty_masks[:, 0] = True

                nav_inputs_empty = nav_inputs.copy()
                nav_inputs_empty['txt_masks'] = empty_masks
                nav_inputs_empty['return_attentions'] = False

                with torch.no_grad():
                    nav_outs_empty = self.policy.net(**nav_inputs_empty)
                    logit_empty = nav_outs_empty['global_logits']

            nav_probs = F.softmax(nav_logits, 1)
            for i, gmap in enumerate(self.gmaps):
                gmap.node_stop_scores[cur_vp[i]] = nav_probs[i, 0].data.item() 

            if mode == 'train' or self.config.VIDEO_OPTION:
                teacher_actions = self._teacher_action_new(nav_inputs['gmap_vp_ids'], no_vp_left, mode == 'train')
            if mode == 'train':
                loss += F.cross_entropy(nav_logits, teacher_actions, reduction='sum', ignore_index=-100)
                if self.scoring_head is not None:
                    aux_out = self._scoring_aux_loss(
                        nav_logits=nav_logits,
                        nav_outs=nav_outs,
                        nav_inputs=nav_inputs,
                        cur_vp=cur_vp,
                        cur_pos=cur_pos,
                        cur_ori=cur_ori,
                        task_type=task_type,
                        stepk=stepk,
                        teacher_actions=teacher_actions,
                    )
                    if aux_out is None:
                        aux_out = {}
                    for k in (
                        "sh_kl_loss", "num_scoring_groups",
                        "sh_spearman_train",
                        "sh_pred_top1_oracle_delta",
                        "sh_base_top1_oracle_delta",
                        "sh_pred_std",
                        "sh_oracle_delta_std",
                        "sh_top1_acc",
                    ):
                        self.logs[k].append(aux_out.get(k, 0.0))

                    # ── Joint Score FT (J1): accumulate SH loss ──────────────
                    if self._joint_ft_mode:
                        wm_cfg = self._cfg_get(self.config.MODEL, "WM", None)
                        score_alpha = float(self._cfg_get(wm_cfg, "SCORE_ALPHA", 1.0)) if wm_cfg else 1.0

                        sh_loss_t = aux_out.get("sh_loss_tensor")
                        if sh_loss_t is not None and isinstance(sh_loss_t, torch.Tensor):
                            loss = loss + score_alpha * sh_loss_t
                            self.logs["joint_sh_kl_loss"].append(float(sh_loss_t.detach()))

                        self._joint_train_iter += 1

            # determine action
            if feedback == 'sample':
                c = torch.distributions.Categorical(nav_probs)
                a_t = c.sample().detach()
                a_t = torch.where(torch.rand_like(a_t, dtype=torch.float)<=sample_ratio, teacher_actions, a_t)

            elif feedback == 'argmax':
                a_t = nav_logits.argmax(dim=-1)
            else:
                raise NotImplementedError
            cpu_a_t = a_t.cpu().numpy()

            if dump_instr_attn and (attn_states is not None):
                try:
                    cross_scores = nav_outs.get('cross_attn_scores', None)
                    if cross_scores is not None:
                        for i in range(min(self.envs.num_envs, len(attn_states))):
                            state = attn_states[i]
                            action_idx = int(a_t[i].item()) if a_t.numel() > 0 else -1
                            tok_w = state["cross_token_weights"](cross_scores, env_idx=i, query_idx=action_idx)
                            mask_idx = state.get("mask_idx", [])
                            if tok_w.numel() == 0 or len(mask_idx) == 0:
                                continue

                            masked_w = tok_w[mask_idx].detach().float().cpu().numpy()
                            groups = state.get("merge_groups", [])
                            if len(groups) == 0:
                                continue
                            merged_w = np.array([masked_w[g].sum() for g in groups], dtype=np.float32)
                            s = float(merged_w.sum())
                            if s > 0:
                                merged_w = merged_w / s

                            state["rows"].append(merged_w)
                            state["steps"].append(int(stepk))
                            state["actions"].append(int(action_idx))

                            # append top-k tokens for quick inspection
                            merged_tokens = state.get("merged_tokens", [])
                            k = min(10, len(merged_w))
                            if k > 0 and len(merged_tokens) == len(merged_w):
                                top_idx = np.argsort(-merged_w)[:k]
                                top_parts = [f"{merged_tokens[j]}:{float(merged_w[j]):.6f}" for j in top_idx]
                                with open(state["tokens_path"], "a") as f:
                                    f.write(f"{stepk}\t{action_idx}\t" + " ".join(top_parts) + "\n")
                except Exception as e:
                    logger.warning(f"[attn_dump] failed to record per-step attention: {e}")

            # make equiv action
            env_actions = []
            use_tryout = (self.config.IL.tryout and not self.config.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING) 
            current_episodes = self.envs.current_episodes()
            for i, gmap in enumerate(self.gmaps):
                ep_id = str(current_episodes[i].episode_id)
                current_gt_path = []
                if hasattr(self, 'gt_data') and ep_id in self.gt_data:
                    current_gt_path = self.gt_data[ep_id]['locations']
                if cpu_a_t[i] == 0 or stepk == self.max_len - 1 or no_vp_left[i]: 
                    # stop at node with max stop_prob
                    vp_stop_scores = [(vp, stop_score) for vp, stop_score in gmap.node_stop_scores.items()]
                    stop_scores = [s[1] for s in vp_stop_scores]
                    stop_vp = vp_stop_scores[np.argmax(stop_scores)][0]
                    stop_pos = gmap.node_pos[stop_vp]

                    if self.config.IL.back_algo == 'control': 
                        back_path = [(vp, gmap.node_pos[vp]) for vp in gmap.shortest_path[cur_vp[i]][stop_vp]]
                        back_path = back_path[1:]
                    else:
                        back_path = None
                    vis_info = {
                            'nodes': list(gmap.node_pos.values()),
                            'ghosts': list(gmap.ghost_aug_pos.values()),
                            'predict_ghost': stop_pos,
                            'collisions': gmap.collisions,
                            'gt_path': current_gt_path,
                    }
                    env_actions.append(
                        {
                            'action': {
                                'act': 0,
                                'cur_vp': cur_vp[i],
                                'stop_vp': stop_vp, 'stop_pos': stop_pos,
                                'back_path': back_path,
                                'tryout': use_tryout
                            },
                            'vis_info': vis_info,
                        }
                    )
                    
                else:
                    ghost_vp = nav_inputs['gmap_vp_ids'][i][cpu_a_t[i]]
                    ghost_pos = gmap.ghost_aug_pos[ghost_vp]
                    _, front_vp = gmap.front_to_ghost_dist(ghost_vp) 
                    front_pos = gmap.node_pos[front_vp]
                    if self.config.VIDEO_OPTION:
                        teacher_action_cpu = teacher_actions[i].cpu().item()
                        if teacher_action_cpu in [0, -100]:
                            teacher_ghost = None
                        else:
                            teacher_ghost = gmap.ghost_aug_pos[nav_inputs['gmap_vp_ids'][i][teacher_action_cpu]]
                        vis_info = {
                            'nodes': list(gmap.node_pos.values()),
                            'ghosts': list(gmap.ghost_aug_pos.values()),
                            'predict_ghost': ghost_pos,
                            'teacher_ghost': teacher_ghost,
                            'collisions': gmap.collisions,
                            'gt_path': current_gt_path,
                        }
                    else:
                        vis_info = None
                    # teleport to front, then forward to ghost
                    if self.config.IL.back_algo == 'control':
                        back_path = [(vp, gmap.node_pos[vp]) for vp in gmap.shortest_path[cur_vp[i]][front_vp]]
                        back_path = back_path[1:]
                    else:
                        back_path = None
                    env_actions.append(
                        {
                            'action': {
                                'act': 4,
                                'cur_vp': cur_vp[i],
                                'front_vp': front_vp, 'front_pos': front_pos,
                                'ghost_vp': ghost_vp, 'ghost_pos': ghost_pos,
                                'back_path': back_path,
                                'tryout': use_tryout,
                            },
                            'vis_info': vis_info,
                        }
                    )
                    prev_vp[i] = front_vp
                    if self.config.MODEL.consume_ghost:
                        gmap.delete_ghost(ghost_vp)

            outputs = self.envs.step(env_actions)
            observations, _, dones, infos = [list(x) for x in zip(*outputs)]
            for i in range(self.envs.num_envs):
                col_info = infos[i].get('collisions', {'is_collision': False, 'count': 0})
                is_hard_col = col_info['is_collision'] # 쾅! (Hard Collision)
                current_col_count = col_info['count']  # 시뮬레이터 누적 충돌 수
                
                # 2. Hard Collision 카운트 (기존 매트릭용)
                if is_hard_col:
                    step_col_counts[i] += 1

                # 3. Sliding/Diff 계산 (VIDEO_OPTION이 꺼져있어도 계산됨)
                diff = current_col_count - last_col_counts[i]
                last_col_counts[i] = current_col_count # 상태 업데이트
            
            if self.config.VIDEO_OPTION:
                for i in range(self.envs.num_envs):

                    # 2. 좌표 가져오기 (c_pos)
                    c_pos = None
                    if 'position' in infos[i]:
                        c_pos = infos[i]['position']['position']
                    elif 'position_infer' in infos[i]:
                        c_pos = infos[i]['position_infer']['position'][-1]
                    
                    if c_pos is None:
                        action_data = env_actions[i]['action']
                        if action_data['act'] == 4: 
                            c_pos = action_data['ghost_pos']
                        else:
                            c_pos = action_data['stop_pos']

                    path_len = len(c_pos) if isinstance(c_pos, list) else 1
                    
                    # 3. 저장 및 로그 출력
                    if diff > 0: # 충돌 횟수가 늘어난 경우 (슬라이딩 포함)
                        
                        # 로그 메시지 설정
                        if is_hard_col and diff > 0:
                            log_tag = "[CRASH & SLIDE]"
                        elif is_hard_col:
                            log_tag = "[!!!CRASH!!!]"
                        else:
                            log_tag = "[SLIDING]"
                        
                        print(f"{log_tag} Step: {stepk}, Env: {i}, ColStep: {current_col_count} (+{diff}), PathLen: {path_len}")
                        
                        # [핵심 로직] 전체 경로의 끝부분에서 diff만큼만 잘라서 저장
                        if 'position' in infos[i] and 'position' in infos[i]['position']:
                            pos_data = infos[i]['position']['position'] # 전체 경로 리스트
                            
                            if isinstance(pos_data, list) and len(pos_data) >= diff:
                                # 뒤에서부터 diff 개수만큼 가져옴 (슬라이딩이 일어난 구간)
                                sliding_segment = pos_data[-diff:] 
                                
                                for idx, p in enumerate(sliding_segment):
                                    # 세그먼트의 마지막 점이면서, 하드 충돌 플래그가 있으면 -> Collision
                                    if is_hard_col and idx == len(sliding_segment) - 1:
                                        self.gmaps[i].collisions.append((p, "collision"))
                                    else:
                                        # 그 외에는 모두 Sliding
                                        self.gmaps[i].collisions.append((p, "sliding"))
                            
                            # (예외 처리) 경로 리스트가 아니라 단일 좌표로 들어오는 경우
                            elif not isinstance(pos_data, list) and pos_data is not None:
                                col_type = "collision" if is_hard_col else "sliding"
                                self.gmaps[i].collisions.append((pos_data, col_type))

                    elif is_hard_col: # 횟수는 안 늘었지만 충돌 플래그가 뜬 경우 (제자리 쿵)
                        print(f"[!!!CRASH!!!] Step: {stepk}, Env: {i}, ColStep: {current_col_count}, PathLen: {path_len}")
                        if 'position' in infos[i] and 'position' in infos[i]['position']:
                            pos_data = infos[i]['position']['position']
                            last_pos = pos_data[-1] if isinstance(pos_data, list) else pos_data
                            self.gmaps[i].collisions.append((last_pos, "collision"))

                    else:
                        print(f"[Normal Move] Step: {stepk}, Env: {i}, ColStep: {current_col_count}, PathLen: {path_len}")
                    
                

            # calculate metric
            if mode == 'eval':
                curr_eps = self.envs.current_episodes()
                for i in range(self.envs.num_envs):
                    if not dones[i]:
                        continue
                    info = infos[i]
                    ep_id = curr_eps[i].episode_id
                    gt_path = np.array(self.gt_data[str(ep_id)]['locations']).astype(np.float)
                    pred_path = np.array(info['position']['position'])
                    distances = np.array(info['position']['distance'])
                    metric = {}
                    metric['instruction'] = curr_eps[i].instruction.instruction_text
                    metric['scene_id'] = curr_eps[i].scene_id
                    metric['steps_taken'] = info['steps_taken']
                    metric['distance_to_goal'] = distances[-1]
                    metric['success'] = 1. if distances[-1] <= 3. else 0.
                    metric['oracle_success'] = 1. if (distances <= 3.).any() else 0.
                    metric['path_length'] = float(np.linalg.norm(pred_path[1:] - pred_path[:-1],axis=1).sum())
                    metric['collisions'] = info['collisions']['count'] / len(pred_path)
                    metric['collisions_step'] = step_col_counts[i]
                    metric['sliding_step'] = last_col_counts[i] - step_col_counts[i]
                    gt_length = distances[0]
                    metric['spl'] = metric['success'] * gt_length / max(gt_length, metric['path_length'])
                    dtw_distance = fastdtw(pred_path, gt_path, dist=NDTW.euclidean_distance)[0]
                    metric['ndtw'] = np.exp(-dtw_distance / (len(gt_path) * 3.))
                    metric['sdtw'] = metric['ndtw'] * metric['success']
                    metric['ghost_cnt'] = self.gmaps[i].ghost_cnt
                    metric['high_level_step'] = stepk
                    if ep_id in self.stat_eps:
                        print("ERROR!!!!!!!!!! ", ep_id)
                    self.stat_eps[ep_id] = metric
                    if self.pbar is not None:
                        self.pbar.update()

            # record path
            if mode == 'infer':
                curr_eps = self.envs.current_episodes()
                for i in range(self.envs.num_envs):
                    if not dones[i]:
                        continue
                    info = infos[i]
                    ep_id = curr_eps[i].episode_id
                    self.path_eps[ep_id] = [
                        {
                            'position': info['position_infer']['position'][0],
                            'heading': info['position_infer']['heading'][0],
                            'stop': False
                        }
                    ]
                    for p, h in zip(info['position_infer']['position'][1:], info['position_infer']['heading'][1:]):
                        if p != self.path_eps[ep_id][-1]['position']:
                            self.path_eps[ep_id].append({
                                'position': p,
                                'heading': h,
                                'stop': False
                            })
                    self.path_eps[ep_id] = self.path_eps[ep_id][:500]
                    self.path_eps[ep_id][-1]['stop'] = True
                    self.pbar.update()

            # pause env
            if sum(dones) > 0:
                for i in reversed(list(range(self.envs.num_envs))):
                    if dones[i]:
                        if dump_instr_attn and (attn_states is not None):
                            try:
                                attn_states[i]["finalize"](attn_states[i])
                            except Exception as e:
                                logger.warning(f"[attn_dump] failed to finalize heatmap: {e}")
                            attn_states.pop(i)

                        not_done_index.pop(i)
                        self.envs.pause_at(i)
                        observations.pop(i)
                        self.gmaps.pop(i)
                        prev_vp.pop(i)
                        all_txt_ids = torch.cat((all_txt_ids[:i], all_txt_ids[i + 1:]), dim=0)
                        all_txt_task_encoding = torch.cat((all_txt_task_encoding[:i], all_txt_task_encoding[i + 1:]), dim=0)
                        all_txt_masks = torch.cat((all_txt_masks[:i], all_txt_masks[i + 1:]), dim=0)
                        all_txt_embeds = torch.cat((all_txt_embeds[:i], all_txt_embeds[i + 1:]), dim=0)

            if self.envs.num_envs == 0:
                break

            # obs for next step
            observations = extract_instruction_tokens(observations, self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID, \
                                                                        max_length=instr_max_len, pad_id=instr_pad_id, task_type=task_type)
            batch = batch_obs(observations, self.device)
            batch = apply_obs_transforms_batch(batch, self.obs_transforms)

        if dump_instr_attn and (attn_states is not None):
            # safety net: if an episode didn't reach done within max_len, still save what we collected
            for state in attn_states:
                try:
                    state["finalize"](state)
                except Exception as e:
                    logger.warning(f"[attn_dump] failed to finalize heatmap (end of rollout): {e}")

        if mode == 'train':
            loss = ml_weight * loss / total_actions 
            self.loss += loss
            self.logs['IL_loss'].append(loss.item())
