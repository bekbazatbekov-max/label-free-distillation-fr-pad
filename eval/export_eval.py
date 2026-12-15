import numpy as np, pandas as pd, struct, cv2, os, sys, time, torch, torch.nn as nn, torch.nn.functional as Fn, torchvision, onnx, onnxruntime as ort
from onnx import numpy_helper
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat
cv2.setNumThreads(2); torch.set_num_threads(2)
DATA='data'; D='weights'
M=pd.read_csv('data/celeba2_meta.csv'); N=len(M)
subs=np.array(sorted(M.subject.unique())); np.random.default_rng(0).shuffle(subs); n=len(subs)
sp={s:('train' if i<0.7*n else 'devel' if i<0.8*n else 'test') for i,s in enumerate(subs)}; split=M.subject.map(sp).values
need=np.where(split!='train')[0]; calib=np.where(split=='train')[0][::80][:300]
pos={k:i for i,k in enumerate(M.name)}; X=np.zeros((N,112,112,3),np.uint8); got=np.zeros(N,bool)
for p in [1,2,3]:
    with open(f'{DATA}/celeba2_frames_part{p}.bin','rb') as f:
        while True:
            h=f.read(8)
            if len(h)<8: break
            nl,dl=struct.unpack('<II',h); k=f.read(nl).decode(); d=f.read(dl); i=pos[k]
            X[i]=cv2.imdecode(np.frombuffer(d,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]; got[i]=True
print('images',got.sum(),flush=True); np.save('onnx/X_idx_ok.npy',got)
MEAN=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1); STD=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
class Deploy(nn.Module):           # 112-px RGB uint8-range float input; resize + normalisation INSIDE the model = training path
    def __init__(s,net): super().__init__(); s.net=net
    def forward(s,x):
        x=Fn.interpolate(x/255.,size=224,mode='bilinear',align_corners=False); return s.net((x-MEAN)/STD)
class Student(nn.Module):
    def __init__(s):
        super().__init__(); r=torchvision.models.resnet18(); r.fc=nn.Linear(512,1); s.body=nn.Sequential(*list(r.children())[:-1]); s.live=nn.Linear(512,1); s.emb=nn.Linear(512,128)
    def forward(s,x):
        f=s.body(x).flatten(1); return s.live(f).squeeze(1), Fn.normalize(s.emb(f),dim=1)
def mnv2():
    m=torchvision.models.mobilenet_v2(); m.classifier[1]=nn.Linear(m.classifier[1].in_features,1); return m
def flush(path):
    mm=onnx.load(path)
    for t in mm.graph.initializer:
        a=numpy_helper.to_array(t)
        if a.dtype==np.float32:
            k=(a!=0)&(np.abs(a)<1.2e-38)
            if k.any(): a=a.copy(); a[k]=0; t.CopyFrom(numpy_helper.from_array(a,t.name))
    onnx.save(mm,path)
inp=lambda idx: X[idx].transpose(0,3,1,2).astype(np.float32)
class DR(CalibrationDataReader):
    def __init__(s): s.it=iter([{'x':inp([i])} for i in calib])
    def get_next(s): return next(s.it,None)
idx=np.where((split!='train')&got)[0]
jobs=[(f'fro_s{s}',Student,f'{D}/8a/paper3/fro_s{s}_student.pt',['live','emb']) for s in range(3)]+[(f'mnv2_s{s}',mnv2,f'{D}/8f/paper3/pad_mnv2_s{s}.pt',['live']) for s in range(3)]
for tag,ctor,pt,outs in jobs:
    net=ctor(); net.load_state_dict(torch.load(pt,map_location='cpu')); net.eval(); m=Deploy(net).eval()
    f32=f'{tag}.onnx'; i8=f'{tag}_int8.onnx'
    if not os.path.exists(f32):
        torch.onnx.export(m,torch.zeros(1,3,112,112),f32,input_names=['x'],output_names=outs,opset_version=17,dynamic_axes={'x':{0:'b'}},dynamo=False); flush(f32)
    if not os.path.exists(i8): quantize_static(f32,i8,DR(),quant_format=QuantFormat.QDQ,per_channel=True,activation_type=QuantType.QUInt8,weight_type=QuantType.QInt8)
    # PyTorch reference on a few images: the ONNX model must match it
    with torch.no_grad(): ref=m(torch.from_numpy(inp(idx[:8])))
    for mdl in (f32,i8):
        so=ort.SessionOptions(); so.intra_op_num_threads=2; s=ort.InferenceSession(mdl,so,providers=['CPUExecutionProvider'])
        L=np.zeros(len(idx),np.float32); E=np.zeros((len(idx),128),np.float32); t0=time.time()
        for a in range(0,len(idx),64):
            o=s.run(None,{'x':inp(idx[a:a+64])}); L[a:a+64]=o[0].ravel()
            if len(o)>1: E[a:a+64]=o[1]
        if mdl==f32:
            r=ref[0] if isinstance(ref,tuple) else ref; print(tag,'max |onnx-torch| logit',float(np.abs(L[:8]-r.numpy().ravel()).max()),flush=True)
        np.savez(f'out_{mdl[:-5]}.npz',idx=idx,F=E,logit=L); print(mdl,'done %.0fs'%(time.time()-t0),flush=True)
