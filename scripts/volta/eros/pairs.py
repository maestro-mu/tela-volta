"""Generate native-scale pairs on sweet. W8 left and audio, W4 right."""
from pathlib import Path
import json
import subprocess as sp
import sys

import numpy as np
from PIL import Image, ImageDraw
from inputs import public, sha
from media import base, ff, inspect
from run import titles

frames=[0,35,70,105,140]


def compare(scene, attention):
    first = scene=="mug"
    where = base if first else base/scene/"observed"
    k = 0 if attention=="dense" else 2
    a,b = [where/(s+".mp4") for s in titles[k:k+2]]
    result = where/("compare_"+attention+".mp4")
    group = "first" if first else "observed"
    def checked(p):
        rec=json.loads((public/f"{scene}_{group}_{p.stem}.json").read_text())
        assert sha(p)==rec["sha256"]
        return inspect(p)
    left,right=checked(a),checked(b)
    graph = ("[0:v][1:v]hstack=inputs=2,pad=1280:1200:0:48:black,"
             "drawtext=text='W8   /   AUDIO':fontsize=25:fontcolor=white:x=24:y=10,"
             "drawtext=text='W4':fontsize=25:fontcolor=white:x=664:y=10[v]")
    # Both original streams start at zero and have exactly 141 PTS at 24 Hz.
    ff("-i",a,"-i",b,"-filter_complex",graph,"-map","[v]","-map","0:a","-c:a","copy",
       "-c:v","libx264","-preset","fast","-crf","14","-pix_fmt","yuv420p","-movflags","+faststart",result)
    merged=inspect(result,paired=True)
    assert left["pcm"]==merged["pcm"]
    out=where/(attention+"_frames")
    out.mkdir()
    sources=[]
    for movie in (a,b):
        buf=ff("-i",movie,"-map","0:v","-f","rawvideo","-pix_fmt","rgb24","-")
        sources.append(np.frombuffer(buf,np.uint8).reshape(141,1152,640,3))
    strip=Image.new("RGB",(5*320,2*576+60))
    draw=ImageDraw.Draw(strip)
    boxes = ({"rim":(128,512,488,672),"handle":(418,576,638,872),
              "steam":(156,192,476,560),"window":(80,40,304,544)}
             if scene!="boat" else {"center":(60,256,580,896)})
    flicker={}
    for name, (x,y,x1,y1) in boxes.items():
        measurements=[]
        for src in sources:
            crop=src[:,y:y1,x:x1]
            delta=np.diff(crop.astype(np.int16),axis=0)
            change=abs(delta).mean(axis=(1,2,3))
            second=abs(np.diff(delta,axis=0)).mean(axis=(1,2,3))
            measurements.append(dict(mean=float(change.mean()),peak=float(change.max()),
                                     peak_frame=int(change.argmax())+1,second=float(second.mean())))
        flicker[name]=dict(zip(("w8","w4"),measurements))
    for i,t in enumerate(frames):
        pair=Image.new("RGB",(1280,1152))
        for j,src in enumerate(sources):
            im=Image.fromarray(src[t])
            pair.paste(im,(j*640,0))
            draw.text((320*i+8,606*j+7),f"{'W8' if j==0 else 'W4'}    {t:03d} / 140",fill="white")
            strip.paste(im.resize((320,576),Image.Resampling.LANCZOS),(320*i,606*j+30))
        pair.save(out/f"frame_{t:03}.png")
        for name,box in boxes.items():
            x,y,x1,y1=box
            canvas=Image.new("RGB",(2*(x1-x),y1-y))
            for j in range(2):
                canvas.paste(pair.crop((j*640+x,y,j*640+x1,y1)),(j*(x1-x),0))
            canvas.save(out/f"{name}_{t:03}.png")
    strip.save(out/"strip.png")
    docs={str(p.relative_to(base)):m for p,m in [(a,left),(b,right),(result,merged)]}
    data=dict(movies=docs, audio="left W8 stream copy", frames=frames, boxes=boxes, temporal=flicker,
              png={p.name:sha(p) for p in sorted(out.glob("*.png"))})
    (public/f"{scene}_{attention}-media.json").write_text(json.dumps(data,indent=2))


if __name__=="__main__":
    for key in sys.argv[2:]:
        compare(sys.argv[1],key)
