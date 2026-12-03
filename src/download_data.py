"""Download official archive in parallel, verifying each HTTP range."""
from pathlib import Path
import concurrent.futures, urllib.request, time, os

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz'
SIZE = 3235203923
CHUNK = 32 * 1024 * 1024

def fetch(i):
    start = i * CHUNK
    end = min(SIZE, start + CHUNK) - 1
    path = ROOT / 'data' / 'parts' / f'{i:04d}'
    if path.exists() and path.stat().st_size == end-start+1:
        return i
    for attempt in range(20):
        try:
            temp=path.with_suffix('.tmp')
            offset=temp.stat().st_size if temp.exists() else 0
            if offset==end-start+1:
                temp.replace(path)
                return i
            # Bound each request to 4 MiB so interrupted slow transfers do not
            # monopolize a worker; retain every validated partial range.
            request_end=min(end,start+offset+4*1024*1024-1)
            req = urllib.request.Request(URL, headers={'Range': f'bytes={start+offset}-{request_end}'})
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status != 206 or not r.headers.get('Content-Range', '').startswith(f'bytes {start+offset}-{request_end}/'):
                    raise RuntimeError('Server did not honor range')
                with temp.open('ab') as f:
                    while b := r.read(1024*1024): f.write(b)
            if path.with_suffix('.tmp').stat().st_size != end-start+1:
                continue
            path.with_suffix('.tmp').replace(path)
            print('finished', i, flush=True)
            return i
        except Exception as e:
            print('retry', i, repr(e), flush=True)
            time.sleep(2*(attempt+1))
    raise RuntimeError(f'Failed part {i}')

if __name__ == '__main__':
    (ROOT/'data/parts').mkdir(exist_ok=True)
    n = (SIZE+CHUNK-1)//CHUNK
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        list(pool.map(fetch, range(n)))
    out = ROOT/'data/Penn_Action.complete.tar.gz'
    with out.open('wb') as f:
        for i in range(n):
            with (ROOT/'data/parts'/f'{i:04d}').open('rb') as g:
                while b := g.read(1024*1024): f.write(b)
    assert out.stat().st_size == SIZE
    print('complete', out, flush=True)
