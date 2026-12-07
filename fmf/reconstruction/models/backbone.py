"""Validate the frozen visual backbone before loading recordings or allocating CUDA."""
import json
from pathlib import Path

from fmf.reconstruction.common import CHECKPOINTS
from fmf.reconstruction.models.contact import Backbone as FMFBackbone

BACKBONE = CHECKPOINTS / 'dinov3_vitb16'

REPO_ID = 'facebook/dinov3-vitb16-pretrain-lvd1689m'
SETUP = 'python -m fmf.reconstruction.models.setup_backbone'


def validate_backbone(path=BACKBONE):
    path = Path(path)
    config = path / 'config.json'
    if not config.is_file():
        raise FileNotFoundError(f'DINOv3 ViT-B/16 is missing at {path}. Run: {SETUP}')
    c = json.loads(config.read_text())
    if c.get('model_type') != 'dinov3_vit' or c.get('hidden_size') != 768 or c.get('patch_size') != 16:
        raise ValueError(f'Incompatible backbone at {path}: FMF requires DINOv3 ViT-B/16 '
                         f'(768 features, patch size 16), got hidden_size={c.get("hidden_size")}, '
                         f'patch_size={c.get("patch_size")}. Run: {SETUP}')
    if not (path / 'model.safetensors').is_file():
        index = path / 'model.safetensors.index.json'
        if not index.is_file():
            raise FileNotFoundError(f'DINOv3 weights missing at {path}. Run: {SETUP}')
        shards = set(json.loads(index.read_text())['weight_map'].values())
        if not shards or any(not (path / shard).is_file() for shard in shards):
            raise FileNotFoundError(f'Incomplete DINOv3 weights at {path}. Rerun: {SETUP}')
    return path


class Backbone(FMFBackbone):
    def __init__(self, path=BACKBONE):
        super().__init__(path=validate_backbone(path))
