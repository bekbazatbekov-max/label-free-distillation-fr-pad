import numpy as np, pandas as pd, struct, cv2, time, threading, onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor
DATA='data'; RT='models/'
M=pd.read_csv('data/celeba2_meta.csv'); N=len(M)
subs=np.array(sorted(M.subject.unique())); np.random.default_rng(0).shuffle(subs); n=len(subs)
sp={s:('train' if i<0.7*n else 'devel' if i<0.8*n else 'test') for i,s in enumerate(subs)}; split=M.subject.map(sp).values
idx=np.where(split!='train')[0]; want=set(idx); pos={k:i for i,k in enumerate(M.name)}; IM={}
for p in [1,2,3]:
    with open(f'{DATA}/celeba2_frames_part{p}.bin','rb') as f:
        while True:
            h=f.read(8)
            if len(h)<8: break
            nl,dl=struct.unpack('<II',h); k=f.read(nl).decode(); d=f.read(dl); i=pos[k]
            if i in want: IM[i]=cv2.imdecode(np.frombuffer(d,np.uint8),cv2.IMREAD_COLOR)   # BGR
tl=threading.local()
def proc(i):
    if not hasattr(tl,'det'):
        tl.det=cv2.FaceDetectorYN.create(RT+'yunet.onnx','',(224,224),0.6,0.3,50); tl.rec=cv2.FaceRecognizerSF.create(RT+'sface.onnx','')
    big=cv2.resize(IM[i],(224,224),interpolation=cv2.INTER_CUBIC); _,f=tl.det.detect(big)
    if f is None or not len(f): return i,None,None,None
    f=f[np.argmax(f[:,2]*f[:,3])]; x,y,w,h=f[:4]; cx,cy,s=x+w/2,y+h/2,max(w,h)*1.3
    x0,y0,s=int(round(cx-s/2)),int(round(cy-s/2)),int(round(s)); pad=max(0,-x0,-y0,x0+s-224,y0+s-224); img=big
    if pad: img=cv2.copyMakeBorder(big,pad,pad,pad,pad,cv2.BORDER_REPLICATE); x0+=pad; y0+=pad
    c=cv2.resize(img[y0:y0+s,x0:x0+s],(112,112),interpolation=cv2.INTER_AREA)[:,:,::-1]
    e=tl.rec.feature(tl.rec.alignCrop(big,f)).ravel(); e=e/np.linalg.norm(e)
    return i,c,e,f[:4]/2.0   # box in 112-px crop coordinates
cv2.setNumThreads(1); t0=time.time()
with ThreadPoolExecutor(2) as ex: res=list(ex.map(proc,idx))
ok=np.array([r[1] is not None for r in res]); print('YuNet: %d images, failed %d (%.2f%%) %.0fs'%(len(idx),(~ok).sum(),100*(~ok).mean(),time.time()-t0),flush=True)
XC=np.stack([r[1] if r[1] is not None else np.zeros((112,112,3),np.uint8) for r in res]).transpose(0,3,1,2).astype(np.float32)
SF=np.stack([r[2] if r[2] is not None else np.zeros(128) for r in res]).astype(np.float32)
BX=np.stack([r[3] if r[3] is not None else np.full(4,np.nan) for r in res])
np.savez('yunet_inputs_meta.npz',idx=idx,ok=ok,SF=SF,box=BX)
def run(mdl):
    so=ort.SessionOptions(); so.intra_op_num_threads=2; s=ort.InferenceSession(mdl,so,providers=['CPUExecutionProvider']); L=np.zeros(len(idx),np.float32); E=np.zeros((len(idx),128),np.float32)
    for a in range(0,len(idx),64):
        o=s.run(None,{'x':XC[a:a+64]}); L[a:a+64]=o[0].ravel()
        if len(o)>1: E[a:a+64]=o[1]
    return L,E
for tag in ['fro_s0','fro_s1','fro_s2','mnv2_s0','mnv2_s1','mnv2_s2','kd3_s0']:
    L,E=run(tag+'.onnx'); np.savez(f'yunet_out_{tag}.npz',idx=idx,F=E,logit=L,ok=ok); print(tag,'done',flush=True)
