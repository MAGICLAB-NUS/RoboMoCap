import json

import pytest

from fmf.reconstruction.models.backbone import validate_backbone


def test_missing_backbone_explains_setup_command(tmp_path):
    with pytest.raises(FileNotFoundError, match='setup_backbone'):
        validate_backbone(tmp_path)


def test_large_backbone_is_rejected_before_loading_weights(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps(dict(model_type='dinov3_vit', hidden_size=1024, patch_size=16)))
    with pytest.raises(ValueError, match='768 features'):
        validate_backbone(tmp_path)


def test_base_backbone_requires_complete_weights(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps(dict(model_type='dinov3_vit', hidden_size=768, patch_size=16)))
    with pytest.raises(FileNotFoundError, match='weights missing'):
        validate_backbone(tmp_path)
    (tmp_path / 'model.safetensors').touch()
    assert validate_backbone(tmp_path) == tmp_path
