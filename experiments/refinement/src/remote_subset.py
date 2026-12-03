"""Read official ZIP directory through HTTP byte ranges; avoid full download."""
import io,json,urllib.request,zipfile
from pathlib import Path
URL='https://vcai.mpi-inf.mpg.de/3dhp-dataset/mpi_inf_3dhp_test_set.zip'
class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.size=int(urllib.request.urlopen(urllib.request.Request(URL,method='HEAD')).headers['Content-Length']);self.pos=0;self.transferred=0
    def seekable(self):return True
    def seek(self,n,whence=0):
        self.pos=n if whence==0 else self.pos+n if whence==1 else self.size+n
        return self.pos
    def tell(self):return self.pos
    def read(self,n=-1):
        n=min(n if n>=0 else self.size-self.pos,self.size-self.pos)
        if n<=0:return b''
        req=urllib.request.Request(URL,headers={'Range':f'bytes={self.pos}-{self.pos+n-1}'})
        with urllib.request.urlopen(req,timeout=60) as response:
            if response.status!=206:raise RuntimeError('Server did not honor byte range; full download forbidden')
            data=response.read(n)
        self.pos+=len(data);self.transferred+=len(data);return data
if __name__=='__main__':
    r=RemoteZip()
    with zipfile.ZipFile(r) as z:
        entries=[dict(name=i.filename,compressed=i.compress_size,bytes=i.file_size) for i in z.infolist()]
    out=Path(__file__).resolve().parents[1]/'results/mpi3dhp_remote_inventory.json';out.write_text(json.dumps(entries,indent=2))
    print('Directory bytes downloaded:',r.transferred,'entries:',len(entries));print(entries[:12])
