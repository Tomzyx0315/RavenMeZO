"""Download pinned snapshots to shared storage, with resumable checked ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests


def digest(path, lfs):
    h = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def fetch(endpoint, spec, entry, root):
    name = entry['rfilename']
    path = root/name
    lfs = bool(entry.get('lfs'))
    expected = entry['lfs']['sha256'] if lfs else entry['blobId']
    size = entry['size']
    if path.exists() and path.stat().st_size == size and digest(path, lfs) == expected:
        return
    url = f"{endpoint}/{spec['model_id']}/resolve/{spec['revision']}/{name}?download=true"
    partial = path.with_name(name+'.partial')
    if size < 64*1024**2:
        response = requests.get(url, timeout=(20, 90))
        response.raise_for_status()
        partial.write_bytes(response.content)
    else:
        response = requests.head(url, allow_redirects=False, timeout=(20, 30))
        response.raise_for_status()
        location = response.headers.get('Location', url)
        chunk_size = 16*1024**2
        progress = path.with_name(name+'.parts.json')
        old = json.loads(progress.read_text()) if progress.exists() and partial.exists() else {}
        if old and (old['digest'] != expected or old['chunk_size'] != chunk_size):
            raise ValueError('Incompatible partial download')
        done = set(old.get('done', []))
        chunks = (size+chunk_size-1)//chunk_size
        fd = os.open(partial, os.O_CREAT | os.O_RDWR, 0o644)
        os.ftruncate(fd, size)
        clients = threading.local()
        def download(i):
            if not hasattr(clients, 'session'):
                clients.session = requests.Session()
            start, end = i*chunk_size, min(size, (i+1)*chunk_size)-1
            for attempt in range(5):
                try:
                    r = clients.session.get(location, headers={'Range': f'bytes={start}-{end}'}, timeout=(20, 90))
                    r.raise_for_status()
                    if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise RuntimeError('Invalid range response')
                    content = r.content
                    if len(content) != end-start+1:
                        raise RuntimeError('Incomplete range')
                    offset = 0
                    while offset < len(content):
                        offset += os.pwrite(fd, content[offset:], start+offset)
                    return i
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2*(attempt+1))
        try:
            with ThreadPoolExecutor(max_workers=16) as pool:
                futures = [pool.submit(download, i) for i in range(chunks) if i not in done]
                for future in as_completed(futures):
                    done.add(future.result())
                    temp = progress.with_suffix('.tmp')
                    temp.write_text(json.dumps(dict(digest=expected,chunk_size=chunk_size,done=sorted(done)))+'\n')
                    temp.replace(progress)
                    if len(done)%16 == 0 or len(done)==chunks:
                        print(json.dumps(dict(file=name,complete_chunks=len(done),chunks=chunks)),flush=True)
            os.fsync(fd)
        finally:
            os.close(fd)
    if partial.stat().st_size != size or digest(partial, lfs) != expected:
        raise RuntimeError(f'Hash/size mismatch: {name}')
    partial.replace(path)
    print(json.dumps(dict(verified=name,bytes=size)),flush=True)


def main():
    storage = Path(os.environ.get('PAIR_STORAGE','/data_fs/zhangyuxuan/RavenMeZO/llama32_pair_20261129'))
    specs = json.loads(Path(__file__).with_name('sources.json').read_text())
    for family, spec in specs.items():
        root = storage/'models'/family
        root.mkdir(parents=True,exist_ok=True)
        for endpoint in ['https://hf-mirror.com', 'https://huggingface.co']:
            try:
                for entry in spec['files']:
                    fetch(endpoint,spec,entry,root)
                (root/'verified.json').write_text(json.dumps(dict(**spec,endpoint=endpoint),indent=2)+'\n')
                break
            except Exception as exc:
                print(json.dumps(dict(family=family,endpoint=endpoint,error=str(exc))),flush=True)
        else:
            raise RuntimeError(f'Download failed for {family}; verified chunks retained')
    (storage/'downloads_complete.json').write_text(json.dumps(specs,indent=2)+'\n')


if __name__ == '__main__':
    main()
