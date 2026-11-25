"""Resume a pinned large weight file with HTTP ranges; one data file, SHA-256 checked."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests

from raven_mezo.model import MODEL_ID, REVISION


def main():
    endpoint = 'https://hf-mirror.com'
    root = Path(os.environ['MODEL_DIR'])
    setup = Path(os.environ['RAVEN_STORAGE'])/'setup'
    url = f'{endpoint}/{MODEL_ID}/resolve/{REVISION}/model.safetensors?download=true'
    head = requests.head(url, allow_redirects=False, timeout=30)
    head.raise_for_status()
    location = head.headers['Location']
    size = int(head.headers['X-Linked-Size'])
    digest = head.headers['X-Linked-Etag'].strip('"')
    if size != 3376696344 or digest != '9f2f2599555d082838541bd9a3fa3391c07b56ba6d3d55a07d8b2fe264efd95c':
        raise RuntimeError('Pinned model size/hash differs from the published checkpoint')
    temporary = root/'model.safetensors.partial'
    progress = setup/'model_parts.json'
    chunk_size = 8*1024**2
    chunks = (size+chunk_size-1)//chunk_size
    done = set()
    if progress.exists() and temporary.exists():
        previous = json.loads(progress.read_text())
        if previous['sha256'] != digest or previous['chunk_size'] != chunk_size:
            raise RuntimeError('Incompatible partial download')
        done = set(previous['done'])
    fd = os.open(temporary, os.O_CREAT | os.O_RDWR, 0o644)
    os.ftruncate(fd, size)
    sessions = threading.local()
    def download(i):
        if not hasattr(sessions, 'client'):
            sessions.client = requests.Session()
        start, end = i*chunk_size, min(size, (i+1)*chunk_size)-1
        for attempt in range(4):
            try:
                with sessions.client.get(location, headers={'Range': f'bytes={start}-{end}'},
                                         stream=True, timeout=(20, 60)) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise RuntimeError(f'Invalid range response for chunk {i}')
                    content = response.content
                if len(content) != end-start+1:
                    raise RuntimeError(f'Incomplete chunk {i}')
                offset = 0
                while offset < len(content):
                    offset += os.pwrite(fd, content[offset:], start+offset)
                return i
            except Exception as exc:
                print(json.dumps(dict(chunk=i, attempt=attempt+1, error=type(exc).__name__)), flush=True)
                if attempt == 3:
                    raise
                time.sleep(2*(attempt+1))
    started = time.monotonic()
    try:
        failures = []
        with ThreadPoolExecutor(max_workers=int(os.environ.get('DOWNLOAD_WORKERS', '64'))) as pool:
            futures = [pool.submit(download, i) for i in range(chunks) if i not in done]
            for future in as_completed(futures):
                try:
                    done.add(future.result())
                except Exception as exc:
                    failures.append(type(exc).__name__)
                    continue
                state = dict(sha256=digest, size=size, chunk_size=chunk_size, done=sorted(done))
                tmp = progress.with_suffix('.tmp')
                tmp.write_text(json.dumps(state)+'\n')
                tmp.replace(progress)
                if len(done) % 8 == 0 or len(done) == chunks:
                    print(json.dumps(dict(completed=len(done), chunks=chunks, seconds=time.monotonic()-started)), flush=True)
        if failures:
            raise RuntimeError(f'{len(failures)} chunks failed; completed chunks remain resumable')
        os.fsync(fd)
    finally:
        os.close(fd)
    actual = hashlib.sha256()
    with temporary.open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            actual.update(block)
    if actual.hexdigest() != digest:
        raise RuntimeError('Downloaded weights failed SHA-256 verification')
    temporary.replace(root/'model.safetensors')
    record = dict(model_id=MODEL_ID, revision=REVISION, endpoint=endpoint, method='http_ranges',
                  directory=str(root), weights_bytes=size, sha256=digest)
    (setup/'model_download.json').write_text(json.dumps(record, indent=2)+'\n')
    (setup/'model_download.exit').write_text('0\n')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
