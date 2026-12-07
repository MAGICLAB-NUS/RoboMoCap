"""Download the correct pretrained backbone without replacing other model folders."""
from huggingface_hub import snapshot_download

from fmf.reconstruction.models.backbone import BACKBONE, REPO_ID, validate_backbone


def main():
    snapshot_download(repo_id=REPO_ID, local_dir=str(BACKBONE),
        allow_patterns=['config.json', '*.safetensors', '*.safetensors.index.json',
                        'preprocessor_config.json', 'LICENSE*', 'README.md'])
    validate_backbone()
    print(f'DINOv3 ViT-B/16 ready: {BACKBONE}')


if __name__ == '__main__':
    main()
