# -*- coding: utf-8 -*-
"""
Teacher embeddings for distillation: SFace (OpenCV model zoo, face_recognition_sface_2021dec.onnx) applied to
every CelebA-Spoof crop of celeba2_meta.csv, on the face aligned by SFace's own alignCrop after YuNet detection.

    python data/make_sface_teacher.py data/celeba2

Writes sface_teacher_{0..3}.npz into the same folder: idx (row in celeba2_meta.csv), F (128-d, L2-normalised,
float16), ok (1 = face detected and embedded; rows with ok = 0 are ignored by the distillation loss).
Each 112x112 crop is upscaled to 224x224 (bicubic) before detection, as in the deployment pipeline.
"""
import io, os, struct, sys, urllib.request
import numpy as np, pandas as pd, cv2

ZOO = 'https://github.com/opencv/opencv_zoo/raw/main/models/'
def model(path, url):
    if not os.path.exists(path): urllib.request.urlretrieve(url, path)
    return path

def main(d):
    yn = model(os.path.join(d, 'yunet.onnx'), ZOO + 'face_detection_yunet/face_detection_yunet_2023mar.onnx')
    sf = model(os.path.join(d, 'sface.onnx'), ZOO + 'face_recognition_sface/face_recognition_sface_2021dec.onnx')
    det = cv2.FaceDetectorYN.create(yn, '', (224, 224), 0.6, 0.3, 50); rec = cv2.FaceRecognizerSF.create(sf, '')
    M = pd.read_csv(os.path.join(d, 'celeba2_meta.csv')); pos = {n: i for i, n in enumerate(M.name)}
    F = np.zeros((len(M), 128), np.float16); ok = np.zeros(len(M), np.uint8)
    for p in sorted(M.part.unique()):
        with open(os.path.join(d, f'celeba2_frames_part{p}.bin'), 'rb') as f:
            while True:
                h = f.read(8)
                if len(h) < 8: break
                nl, dl = struct.unpack('<II', h); name = f.read(nl).decode('utf-8'); jpg = f.read(dl)
                i = pos[name]; img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                big = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC); _, fc = det.detect(big)
                if fc is None or not len(fc): continue
                fc = fc[np.argmax(fc[:, 2] * fc[:, 3])]; e = rec.feature(rec.alignCrop(big, fc)).ravel()
                F[i] = e / (np.linalg.norm(e) + 1e-12); ok[i] = 1
        print('part', p, 'done; embedded so far', int(ok.sum()), flush=True)
    for k, idx in enumerate(np.array_split(np.arange(len(M)), 4)):
        np.savez(os.path.join(d, f'sface_teacher_{k}.npz'), idx=idx, F=F[idx], ok=ok[idx])
    print(f'{int(ok.sum())} of {len(M)} images embedded')

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'celeba2')
