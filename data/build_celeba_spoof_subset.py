# -*- coding: utf-8 -*-
"""
Rebuild the exact CelebA-Spoof subset used in the paper (3,000 subjects, 35,288 images) from the official
CelebA-Spoof archive, using the image list in splits/images.csv. No images are redistributed by us.

    python data/build_celeba_spoof_subset.py <CelebA-Spoof archive.zip or unpacked folder> --out data/celeba2

Output (the format every notebook expects):
    celeba2_frames_part{1,2,3}.bin   112x112 JPEG face crops; records <II>(name_len, data_len) + name + JPEG bytes
    celeba2_meta.csv                 name, part, split, subject, live, spoof_type, spoof_name, illumination, environment
    build_log.txt                    counts and any image that could not be found or cropped

Crop rule (identical to data/celeba_extract_cond.py, which selected the subjects with seed 2027): the face box from
the image's *_BB.txt file, square of 1.3x the longer side, replicate padding, resized to 112x112, JPEG quality 95.
The train / devel / test split of the paper is made later by subject (splits/subjects_split.csv; the notebooks
recompute it with numpy default_rng(0), 70/10/20).
"""
import argparse, csv, json, os, struct, sys, time, zipfile
from collections import defaultdict
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from celeba_extract_cond import crop, SPOOF_NAMES          # same crop function as the original extraction


class Source:
    """Reads members either from the zip archive or from an unpacked folder; names are matched from 'Data/' on."""
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path) if path.lower().endswith('.zip') else None
        self.root = None if self.zip else path
        names = self.zip.namelist() if self.zip else [os.path.relpath(os.path.join(d, f), path).replace('\\', '/')
                                                        for d, _, fs in os.walk(path) for f in fs]
        self.by_key = {}
        for n in names:
            k = n.replace('\\', '/'); i = k.find('Data/')
            if i >= 0: self.by_key[k[i:]] = n
        self.labels = {}
        for n in names:
            low = n.lower().replace('\\', '/')
            if low.endswith('_label.json') and 'intra_test' in low and ('train_label' in low or 'test_label' in low):
                for k, v in json.loads(self.read(n)).items():
                    k = k.replace('\\', '/'); i = k.find('Data/'); self.labels[k[i:] if i >= 0 else k] = v

    def read(self, n):
        if self.zip: return self.zip.read(n)
        with open(os.path.join(self.root, n), 'rb') as f: return f.read()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('source', help='CelebA-Spoof archive.zip or the unpacked CelebA_Spoof folder')
    p.add_argument('--list', default=os.path.join(HERE, '..', 'splits', 'images.csv'))
    p.add_argument('--out', default='celeba2')
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    rows = list(csv.DictReader(open(a.list, newline='', encoding='utf-8')))
    print(f'{len(rows)} images in the list; reading the archive index ...', flush=True)
    src = Source(a.source); print(f'{len(src.by_key)} files, {len(src.labels)} labels ({time.time() - t0:.0f} s)', flush=True)
    subjects = list(dict.fromkeys(r['subject'] for r in rows))           # order of first appearance = original order
    part_of = {s: 1 + i // 1000 for i, s in enumerate(subjects)}         # <= 1000 subjects per file, as originally
    outs = {}; log = open(os.path.join(a.out, 'build_log.txt'), 'w', encoding='utf-8')
    meta = open(os.path.join(a.out, 'celeba2_meta.csv'), 'w', newline='', encoding='utf-8'); mw = csv.writer(meta)
    mw.writerow(['name', 'part', 'split', 'subject', 'live', 'spoof_type', 'spoof_name', 'illumination', 'environment'])
    n_ok, missing = 0, []
    for i, r in enumerate(rows):
        key = r['name'].replace('\\', '/'); k = key[key.find('Data/'):]
        n = src.by_key.get(k); bb = src.by_key.get(k.rsplit('.', 1)[0] + '_BB.txt')
        c = None
        if n and bb:
            s = src.read(bb).decode('utf-8', 'ignore').split()
            box = [float(v) for v in s[:4]] if len(s) >= 4 else None
            img = cv2.imdecode(np.frombuffer(src.read(n), np.uint8), cv2.IMREAD_COLOR)
            c = crop(img, box) if (img is not None and box) else None
        if c is None:
            missing.append(key); log.write('MISSING_OR_UNCROPPABLE\t%s\n' % key); continue
        lab = src.labels.get(k)
        st = int(lab[40]) if lab else int(r['spoof_type']); ill = int(lab[41]) if lab else 0; env = int(lab[42]) if lab else 0
        if st != int(r['spoof_type']): log.write('LABEL_MISMATCH\t%s\t%s\t%s\n' % (key, st, r['spoof_type']))
        pt = part_of[r['subject']]
        if pt not in outs: outs[pt] = open(os.path.join(a.out, f'celeba2_frames_part{pt}.bin'), 'wb')
        data = cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes(); nb = key.encode('utf-8')
        outs[pt].write(struct.pack('<II', len(nb), len(data))); outs[pt].write(nb); outs[pt].write(data)
        split = 'train' if '/train/' in k else 'test'
        mw.writerow([key, pt, split, r['subject'], int(st == 0), st, SPOOF_NAMES.get(st, 'unknown'), ill, env]); n_ok += 1
        if (i + 1) % 2000 == 0: print(f'  {i + 1}/{len(rows)} ({time.time() - t0:.0f} s)', flush=True)
    for f in outs.values(): f.close()
    meta.close(); log.write(f'written\t{n_ok}\tmissing\t{len(missing)}\n'); log.close()
    print(f'Done: {n_ok} of {len(rows)} images written to {a.out} ({time.time() - t0:.0f} s).')
    if missing: print(f'WARNING: {len(missing)} images missing or not croppable, see build_log.txt')
    sys.exit(0 if n_ok == len(rows) else 1)


if __name__ == '__main__':
    main()
