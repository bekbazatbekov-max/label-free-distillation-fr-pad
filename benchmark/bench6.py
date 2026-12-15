# -*- coding: utf-8 -*-
"""Real-time benchmark for the revised paper. Per-stage and end-to-end times in the SAME frame loop.
Run:  py -V:3.12 bench6.py [threads]   (Linux: python3 bench6.py)  -> bench6_<computer>_t<threads>.csv
Deployed models take the 112-px crop (RGB, 0-255) and resize/normalise inside the model."""
import os, sys, time, platform
import numpy as np, cv2, onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(HERE, f)
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
cv2.setNumThreads(1); TH = int(sys.argv[1]) if len(sys.argv) > 1 else 1
def sess(m):
    so = ort.SessionOptions(); so.intra_op_num_threads = TH; so.inter_op_num_threads = 1; so.log_severity_level = 3
    return ort.InferenceSession(P(m), so, providers=['CPUExecutionProvider'])
def crop112(img, f):
    x, y, w, h = f[:4]; cx, cy, s = x + w / 2, y + h / 2, max(w, h) * 1.3
    x0, y0, s = int(round(cx - s / 2)), int(round(cy - s / 2)), int(round(s))
    pad = max(0, -x0, -y0, x0 + s - img.shape[1], y0 + s - img.shape[0])
    if pad: img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE); x0 += pad; y0 += pad
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (112, 112), interpolation=cv2.INTER_AREA)
def to_deploy(c): return c[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)          # RGB 0..255, resize inside model
def to_r18(c):
    c = cv2.resize(c, (224, 224))[:, :, ::-1].astype(np.float32) / 255.; return ((c - MEAN) / STD).transpose(2, 0, 1)[None].copy()
frame = cv2.imread(P('frame.jpg'))
det = cv2.FaceDetectorYN.create(P('yunet.onnx'), '', (640, 480), 0.6, 0.3, 50); rec = cv2.FaceRecognizerSF.create(P('sface.onnx'), '')
pool = ThreadPoolExecutor(2)
def two(a, xa, b, xb, conc):
    if conc:
        f1 = pool.submit(a.run, None, xa); f2 = pool.submit(b.run, None, xb); f1.result(); f2.result()
    else: a.run(None, xa); b.run(None, xb)
def make(cfg):
    conc = cfg.endswith('conc'); q = '_int8' in cfg
    if cfg.startswith('sface'):              # SFace (aligned) + PAD network on the crop
        sf = sess('sface_int8.onnx' if q else 'sface_clean.onnx'); nm = sf.get_inputs()[0].name
        r18 = 'r18' in cfg; pd_ = sess(('pad_r18t_int8.onnx' if q else 'pad_r18t.onnx') if r18 else 'mnv2y_s0.onnx')
        def run(f):
            b = cv2.dnn.blobFromImage(rec.alignCrop(frame, f), 1.0, (112, 112), (0, 0, 0), True, False); c = crop112(frame, f)
            x = to_r18(c) if r18 else to_deploy(c); t1 = time.perf_counter(); two(sf, {nm: b}, pd_, {'x': x}, conc); return t1
        return run
    if cfg.startswith('dist'):               # distilled FR network + MobileNetV2 PAD (FP32), same 112-px crop
        fr = sess('fro_s0_int8.onnx' if q else 'fro_s0.onnx'); pd_ = sess('mnv2y_s0.onnx')
        def run(f):
            x = to_deploy(crop112(frame, f)); t1 = time.perf_counter(); two(fr, {'x': x}, pd_, {'x': x}, conc); return t1
        return run
    s = sess('kd3_s0_int8.onnx' if q else 'kd3_s0.onnx')                 # single shared network
    def run(f):
        x = to_deploy(crop112(frame, f)); t1 = time.perf_counter(); s.run(None, {'x': x}); return t1
    return run
CFGS = ['sface_r18_fp32_seq', 'sface_r18_fp32_conc', 'sface_r18_int8_seq', 'sface_r18_int8_conc',
        'sface_mnv2_fp32_seq', 'sface_mnv2_int8_seq', 'dist_fp32_seq', 'dist_int8_seq', 'dist_int8_conc', 'single_fp32', 'single_int8']
rows = []
for rep in range(3):
    for cfg in CFGS:
        run = make(cfg); D, PRE, NET, TOT = [], [], [], []
        for i in range(220):
            t0 = time.perf_counter(); _, fs = det.detect(frame); td = time.perf_counter()
            t1 = run(fs[0]); t2 = time.perf_counter()
            if i >= 20: D.append(td - t0); PRE.append(t1 - td); NET.append(t2 - t1); TOT.append(t2 - t0)
        m = lambda v: float(np.median(v) * 1000)
        # pipelined throughput: detection of frame t+1 runs in parallel with the networks of frame t
        pp = ThreadPoolExecutor(1); _, fs = det.detect(frame); t0 = time.perf_counter()
        for i in range(100):
            fut = pp.submit(det.detect, frame); run(fs[0]); _, fs = fut.result()
        pipe = (time.perf_counter() - t0) / 100 * 1000
        r = dict(cfg=cfg, rep=rep, threads=TH, det_ms=m(D), prep_ms=m(PRE), net_ms=m(NET), total_ms=m(TOT), p95_ms=float(np.percentile(TOT, 95) * 1000),
                 fps=1000 / m(TOT), pipelined_ms=pipe, pipelined_fps=1000 / pipe, cpu=platform.processor() or platform.machine())
        rows.append(r); print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items() if k != 'cpu'}, flush=True)
import pandas as pd
d = pd.DataFrame(rows); d.to_csv(P(f'bench6_{platform.node()}_t{TH}.csv'), index=False)
print(d.groupby('cfg')[['det_ms', 'prep_ms', 'net_ms', 'total_ms', 'p95_ms', 'fps', 'pipelined_ms', 'pipelined_fps']].median().round(1).to_string())
