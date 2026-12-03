from pathlib import Path
import zipfile,json,argparse,concurrent.futures,io,urllib.request,struct,zlib,time
from remote_subset import RemoteZip,URL
R=Path(__file__).resolve().parents[3];OUT=R/'data/mpi3dhp_subset'
def fetch(info):
    target=OUT/Path(info.filename).relative_to('mpi_inf_3dhp_test_set')
    if target.exists():return 0
    # Fetch one local record including its short header; decompress only that file.
    lo=info.header_offset;hi=lo+30+len(info.filename.encode())+len(info.extra)+info.compress_size+4096
    for attempt in range(4):
        try:
            req=urllib.request.Request(URL,headers={'Range':f'bytes={lo}-{hi}'})
            with urllib.request.urlopen(req,timeout=60) as response:
                assert response.status==206
                data=response.read(hi-lo+1)
            name_len,extra_len=struct.unpack_from('<HH',data,26);start=30+name_len+extra_len
            compressed=data[start:start+info.compress_size]
            content=zlib.decompress(compressed,-15) if info.compress_type==8 else compressed
            assert len(content)==info.file_size and zlib.crc32(content)==info.CRC
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content);return len(data)
        except Exception:
            if attempt==3:raise
            time.sleep(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--frames',action='store_true');a=p.parse_args()
    remote=RemoteZip()
    with zipfile.ZipFile(remote) as z:entries=z.infolist()
    selected=[i for i in entries if i.filename.endswith('annot_data.mat')]
    if a.frames:
        manifest=json.loads((R/'experiments/refinement/mpi3dhp_subset.json').read_text());names={f"mpi_inf_3dhp_test_set/{r['subject']}/imageSequence/img_{t:06d}.jpg" for r in manifest for t in r['frames']}
        selected=[i for i in entries if i.filename in names];assert len(selected)==len(names)
    total=remote.transferred
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for k,size in enumerate(pool.map(fetch,selected)):
            total+=size
            if k%20==0:print(k+1,'/',len(selected),'bytes',total,flush=True)
    print('DONE transferred',total,flush=True)
