"""Fetch only the pinned Raven snapshot into its final shared-disk location."""
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

from raven_mezo.model import MODEL_ID, REVISION


def main():
    storage = Path(os.environ['RAVEN_STORAGE'])
    out = Path(os.environ['MODEL_DIR'])
    endpoints = ['https://huggingface.co', 'https://hf-mirror.com']
    for endpoint in endpoints:
        try:
            with urllib.request.urlopen(f'{endpoint}/api/models/{MODEL_ID}/revision/{REVISION}', timeout=12) as response:
                metadata = json.load(response)
            if metadata['sha'] != REVISION:
                raise RuntimeError('Unexpected checkpoint revision')
        except Exception as exc:
            print(f'{endpoint}: {type(exc).__name__}: {exc}', flush=True)
            continue
        env = dict(os.environ, HF_ENDPOINT=endpoint, HF_HUB_DISABLE_XET='1')
        program = ('from huggingface_hub import snapshot_download; '
                   f'snapshot_download({MODEL_ID!r}, revision={REVISION!r}, local_dir={str(out)!r}, max_workers=2)')
        completed = subprocess.run([sys.executable, '-c', program], env=env)
        if completed.returncode == 0 and (out/'model.safetensors').exists():
            record = dict(model_id=MODEL_ID, revision=REVISION, endpoint=endpoint,
                          directory=str(out), weights_bytes=(out/'model.safetensors').stat().st_size)
            (storage/'setup/model_download.json').write_text(json.dumps(record, indent=2)+'\n')
            print(json.dumps(record), flush=True)
            return
    raise SystemExit('Both Hugging Face endpoints failed; no training was started.')


if __name__ == '__main__':
    main()
