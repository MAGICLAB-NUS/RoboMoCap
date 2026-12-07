"""Install a pinned official Mamba-2 kernel source into this method only.

Does not modify the shared Python environment or original FMF code.
"""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request

COMMIT = 'e9594ce1c732d97440f0332fdc43170a2294dbfa'


def main():
    target = Path(__file__).with_name('_vendor')
    target.mkdir(exist_ok=True)
    url = f'https://codeload.github.com/state-spaces/mamba/tar.gz/{COMMIT}'
    with urllib.request.urlopen(url, timeout=60) as response:
        archive = response.read()
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as tar:
        for item in tar.getmembers():
            rel = Path(*Path(item.name).parts[1:])
            if not item.isfile() or (not str(rel).startswith('mamba_ssm/') and str(rel) != 'LICENSE'):
                continue
            dst = target / rel
            if not dst.resolve().is_relative_to(target.resolve()):
                raise ValueError('Unsafe archive path')
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(item) as source, dst.open('wb') as output:
                shutil.copyfileobj(source, output)
    # Load only official ops, avoiding optional Mamba-1/3/LM import dependencies.
    (target/'mamba_ssm/__init__.py').write_text('"""Vendored official Mamba ops; see SOURCE.json."""\n')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', str(target), 'einops==0.8.1'], check=True)
    (target/'SOURCE.json').write_text(json.dumps(dict(commit=COMMIT, url=url,
        archive_sha256=hashlib.sha256(archive).hexdigest(), init_modified='ops-only imports', einops='0.8.1'), indent=2))
    from fmf.reconstruction.models.mamba2 import official_scan
    official_scan()
    print(f'Official Mamba-2 Triton scan ready: {target}')


if __name__ == '__main__':
    main()
