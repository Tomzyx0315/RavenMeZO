"""Download only the pinned official file, using existing Hugging Face authorization."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from .prepare import DATASET, REVISION


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    a=p.parse_args()
    # Credentials are only sent to the publisher's official host.
    os.environ['HF_ENDPOINT']='https://huggingface.co'
    from huggingface_hub import get_token, hf_hub_download
    root=Path(a.output)
    root.mkdir(parents=True,exist_ok=True)
    if not get_token():
        raise SystemExit('Authorize the official dataset and log in to Hugging Face first; do not put tokens in scripts.')
    path=Path(hf_hub_download(repo_id=DATASET,repo_type='dataset',revision=REVISION,
                             filename='xlam_function_calling_60k.json',local_dir=root,
                             endpoint='https://huggingface.co',token=True))
    result=dict(dataset=DATASET,revision=REVISION,path=str(path),bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source='official_authorized_download')
    (root/'download.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
