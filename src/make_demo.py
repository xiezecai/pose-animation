"""Course demonstration: median-error clip per action, slowed for inspection."""
from pathlib import Path
import json
import numpy as np,pandas as pd,cv2,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from figures import robot,plt
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'experiments/pilot/results/per_sequence.csv',dtype={'id':str});raw=df[df.method=='raw']
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def card(title,lines):
    im=Image.new('RGB',(1280,480),'#142536');d=ImageDraw.Draw(im)
    d.text((65,65),title,font=ImageFont.truetype(font,35),fill='#ffffff')
    for i,line in enumerate(lines):d.text((65,145+48*i),line,font=ImageFont.truetype(font,23),fill='#d2e3ef')
    return np.array(im)
selected=[]
with imageio.get_writer(ROOT/'output/demonstration.mp4',fps=8,codec='libx264',quality=8) as writer:
    title=card('Monocular Pose to 3-D Character Animation',[
        '60 Penn Action clips | 12 tuning + 48 held-out test clips',
        'Pretrained pose -> causal smoothing -> fixed-length hierarchy',
        'Four action examples selected by median raw error within each class',
        'Slow visualization at 8 fps; playback speed is not runtime evidence'])
    for _ in range(40):writer.append_data(title)
    for action in ['jumping_jacks','squat','tennis_serve','baseball_pitch']:
        subset=raw[raw.action==action].dropna(subset=['nme']).sort_values('nme');row=subset.iloc[len(subset)//2];sid=row.id
        a=np.load(ROOT/'experiments/pilot/results/animations'/f'{sid}_raw.npz');b=np.load(ROOT/'experiments/pilot/results/animations'/f'{sid}_constrained.npz')
        files=sorted((ROOT/'data/Penn_Action/frames'/sid).glob('*.jpg'))
        indices=np.unique(np.linspace(0,len(files)-1,min(len(files),120),dtype=int));selected.append(dict(action=action,id=sid,display_frames=indices.tolist()))
        intro=card(action.replace('_',' ').title(),[f'Sequence {sid}: median raw error within this action',f'Raw normalized keypoint error: {100*row.nme:.2f}%', 'Same target bone lengths in both animations','In-place motion; no foot-contact or global translation recovery'])
        for _ in range(16):writer.append_data(intro)
        for t in indices:
            fig=plt.figure(figsize=(12.8,4.8),dpi=100)
            ax=fig.add_subplot(131);ax.imshow(cv2.cvtColor(cv2.imread(str(files[t])),cv2.COLOR_BGR2RGB));ax.axis('off');ax.set_title(f'{action.replace("_"," ")} | {sid} | frame {t+1}')
            robot(fig.add_subplot(132,projection='3d'),a['positions'][t],'Raw retargeting')
            robot(fig.add_subplot(133,projection='3d'),b['positions'][t],'One Euro + angle constraints')
            fig.text(.5,.02,'Research visualization | fixed proportions | slowed playback | missing detections remain missing',ha='center',fontsize=10)
            fig.tight_layout(rect=[0,.045,1,1]);fig.canvas.draw();writer.append_data(np.asarray(fig.canvas.buffer_rgba())[:,:,:3]);plt.close(fig)
        print('rendered',action,sid,len(indices),flush=True)
    summary=card('Measured trade-off, not universal improvement',[
        'Angular second-difference RMS: 18.01 -> 12.68 (-29.6%)',
        '2-D normalized error: 9.31% -> 9.60% (slightly worse)',
        'CPU processing: 54.08 fps excluding rendering / capture / encoding',
        'Main limitations: wrong-person tracking, depth ambiguity, foot sliding'])
    for _ in range(48):writer.append_data(summary)
(ROOT/'experiments/pilot/results/demo_selection.json').write_text(json.dumps(selected,indent=2))
