"""SAM 3's tracker, driven exactly like SAM2.1's video predictor: every object is tracked on its own.

Meta's own SAM 3 tracker (Sam3TrackerPredictor) still uses the old batched multi-object logic: a frame that gets
clicks for one object becomes a conditioning frame for every object, with the others marked absent, so objects are
lost whenever they were clicked on different frames. The annotator relies on SAM2.1's per-object behaviour, so this
module puts SAM2.1's SAM2VideoPredictor interaction code (add_new_points_or_box, add_new_mask, propagate_in_video,
clear_all_prompts_in_frame, remove_object, ...) on top of SAM 3's tracker network. Only the three methods that call
into the network differ, and those come from SAM 3's own predictor (they pass the image to the memory encoder and
keep the scores SAM 3's memory selection reads).

Weights: the `tracker.*` and `detector.backbone.vision_backbone.*` tensors of facebook/sam3's sam3.pt.
The sam3 package and its small extra dependencies live in <project>/sam3src (see config.SAM3_SRC).
"""
import contextlib
import importlib
import importlib.util
import os
import sys

import torch

from webapp import config

_CLASS = None
MAX_POINTS = 16                 # Sam3TrackerPredictor's max_point_num_in_prompt_enc
IMG_MEAN = IMG_STD = (0.5, 0.5, 0.5)    # SAM 3's frame normalisation (SAM2.1 uses ImageNet's)

# SAM2VideoPredictor methods that only manage the per-object inference state (no model-specific calls)
_SAM2_METHODS = (
    'add_new_points_or_box', 'add_new_points', 'add_new_mask', '_get_orig_video_res_output',
    '_consolidate_temp_output_across_obj', 'propagate_in_video_preflight', 'propagate_in_video',
    'clear_all_prompts_in_frame', 'reset_state', '_reset_tracking_results', '_obj_id_to_idx', '_obj_idx_to_id',
    '_get_obj_num', 'remove_object',
)
# Sam3TrackerPredictor methods that call SAM 3's network
_SAM3_METHODS = ('_get_image_feature', '_run_memory_encoder', '_get_maskmem_pos_enc')


def _paths():
    for p in (config.SAM3_SRC, config.SAM2_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)
    # last, so packages installed in the environment win: an optional pip --target folder of SAM 3's extra
    # dependencies (einops, ftfy, ...)
    if os.path.isdir(config.SAM3_DEPS) and config.SAM3_DEPS not in sys.path:
        sys.path.append(config.SAM3_DEPS)


_STUB_DEPTH = [0]


@contextlib.contextmanager
def _triton_stub():
    """A stand-in `triton` while SAM 3's modules are imported, when no real triton is installed (Windows has none).
    Some SAM 3 modules import triton at the top, for kernels the annotator never calls (training-time click
    sampling, hole filling, detector NMS). PyTorch must never see the stand-in: it would take it for a real triton
    (newer versions then import triton.backends and fail). So torch's compiler stack is imported first, while there
    is no triton, and the stand-in is removed from sys.modules again afterwards."""
    if _STUB_DEPTH[0] or importlib.util.find_spec('triton') is not None:
        _STUB_DEPTH[0] += 1
        try:
            yield
        finally:
            _STUB_DEPTH[0] -= 1
        return
    import torch._dynamo  # noqa: F401  (torch checks for triton here, and caches the answer)
    pkg = os.path.join(config.SAM3_STUBS, 'triton')
    spec = importlib.util.spec_from_file_location('triton', os.path.join(pkg, '__init__.py'),
                                                  submodule_search_locations=[pkg])
    mod = importlib.util.module_from_spec(spec)
    sys.modules['triton'] = mod
    _STUB_DEPTH[0] += 1
    try:
        spec.loader.exec_module(mod)
        importlib.import_module('triton.language')
        yield
    finally:
        _STUB_DEPTH[0] -= 1
        for k in [k for k in sys.modules if k == 'triton' or k.startswith('triton.')]:
            del sys.modules[k]


def predictor_class():
    with _triton_stub():
        return _predictor_class()


def _predictor_class():
    global _CLASS
    if _CLASS is None:
        _paths()
        from sam2.sam2_video_predictor import SAM2VideoPredictor
        from sam3.model.sam3_tracker_base import Sam3TrackerBase
        from sam3.model.sam3_tracking_predictor import Sam3TrackerPredictor

        def __init__(self, **kw):
            Sam3TrackerBase.__init__(self, **kw)
            self.fill_hole_area = 0
            self.non_overlap_masks = False
            # as the annotator's SAM2.1 runs (SAM 3's own tracker clears memory around clicks only for one object)
            self.clear_non_cond_mem_around_input = False
            self.add_all_frames_to_correct_as_cond = True
            self.iter_use_prev_mask_pred = True

        run_frame = Sam3TrackerPredictor.__dict__['_run_single_frame_inference']

        def _run_single_frame_inference(self, inference_state, output_dict, frame_idx, batch_size,
                                        is_init_cond_frame, point_inputs, mask_inputs, reverse, run_mem_encoder,
                                        prev_sam_mask_logits=None):
            # SAM 3 was trained with few clicks: like its own predictor, give the prompt encoder at most the first
            # 8 and the last 8 points of a frame (all of them stay stored, so removing a click still works)
            n = MAX_POINTS
            if point_inputs is not None and point_inputs['point_coords'].size(1) > n:
                point_inputs = {k: torch.cat([x[:, :n // 2], x[:, -(n - n // 2):]], dim=1)
                                for k, x in point_inputs.items()}
            return run_frame(self, inference_state, output_dict, frame_idx, batch_size, is_init_cond_frame,
                             point_inputs, mask_inputs, reverse, run_mem_encoder, prev_sam_mask_logits)

        body = {'__init__': __init__}
        for n in _SAM2_METHODS:
            body[n] = SAM2VideoPredictor.__dict__[n]
        for n in _SAM3_METHODS:
            body[n] = Sam3TrackerPredictor.__dict__[n]
        body['_run_single_frame_inference'] = _run_single_frame_inference
        _CLASS = type('Sam3ObjectPredictor', (Sam3TrackerBase,), body)
    return _CLASS


def build(checkpoint=None, device='cuda'):
    """SAM 3's tracker with its vision backbone, per-object predictor, weights loaded, eval mode."""
    checkpoint = checkpoint or config.SAM3_CHECKPOINT
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f'weights not found at {checkpoint}. Download sam3.pt from huggingface.co/facebook/sam3 '
                                'into checkpoints/ (see README), or set ANNOT_SAM3_CHECKPOINT.')
    with _triton_stub():
        return _build(checkpoint, device)


def _build(checkpoint, device):
    cls = predictor_class()
    from sam3 import model_builder as mb
    from sam3.model.vl_combiner import SAM3VLBackbone
    backbone = SAM3VLBackbone(scalp=1, visual=mb._create_vision_backbone(compile_mode=None), text=None)
    # the same settings as sam3.model_builder.build_tracker, minus Sam3TrackerPredictor's own arguments
    model = cls(
        image_size=1008, num_maskmem=7, backbone=backbone, backbone_stride=14,
        transformer=mb._create_tracker_transformer(), maskmem_backbone=mb._create_tracker_maskmem_backbone(),
        multimask_output_in_sam=True, forward_backbone_per_frame_for_eval=True,
        trim_past_non_cond_mem_for_eval=False, multimask_output_for_tracking=True, multimask_min_pt_num=0,
        multimask_max_pt_num=1, non_overlap_masks_for_mem_enc=False, max_cond_frames_in_attn=4,
        offload_output_to_cpu_for_eval=False,
        sam_mask_decoder_extra_args={'dynamic_multimask_via_stability': True,
                                     'dynamic_multimask_stability_delta': 0.05,
                                     'dynamic_multimask_stability_thresh': 0.98},
        use_memory_selection=True)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(ck.get('model'), dict):
        ck = ck['model']
    sd = {k[len('tracker.'):]: v for k, v in ck.items() if k.startswith('tracker.')}
    sd.update({'backbone.' + k[len('detector.backbone.'):]: v for k, v in ck.items()
               if k.startswith('detector.backbone.vision_backbone.')})
    del ck
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f'SAM 3 checkpoint does not match: missing {missing[:5]}, unexpected {unexpected[:5]}')
    return model.to(device).eval()
