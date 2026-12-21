# -*- coding: utf-8 -*-
"""
Paper 2 (robustness to capture conditions): extract NEW CelebA-Spoof subjects, balanced by the
illumination of the spoof images, directly from archive.zip (no unpacking).

Subjects used in paper 1 are excluded automatically (selected_subjects.csv next to the archive).

Run (Windows, cmd):
    py "%USERPROFILE%\\Downloads\\celeba_extract_cond.py" "%USERPROFILE%\\Downloads\\archive.zip"
Optional:
    --subjects 3000      number of new subjects (taken from both official parts; we re-split by subject later)
    --live 8             live images per subject
    --per-illum 3        spoof images per subject under NORMAL light; strong/back/dark get 2x this number
                         (most subjects were recorded under only 1-2 lighting conditions, so we take every
                         condition a subject has and oversample the rare ones)
    --seed 2027          random seed (different from paper 1)
    --exclude <csv>      subjects to exclude (default: selected_subjects.csv next to the archive)
Requires: pip install opencv-python numpy

Output (next to the archive, nothing else is changed):
    celeba2_frames_part1.bin, part2.bin, ...   face crops 112x112 JPEG, <= 1000 subjects per file
    celeba2_meta.csv            name, part, split, subject, live, spoof_type, spoof_name, illumination, environment
    selected_subjects_paper2.csv   the subjects of paper 2 (keep it; future papers exclude both csv files)
    celeba2_extract_log.txt
Note: in CelebA-Spoof, illumination (1 normal, 2 strong, 3 back, 4 dark) and environment (1 indoor,
2 outdoor) are annotated only for SPOOF images; live images carry 0.
"""
import argparse, csv, json, os, random, struct, sys, time, zipfile
from collections import defaultdict
import numpy as np
import cv2

SIZE, SCALE = 112, 1.3
SPOOF_NAMES = {0: 'live', 1: 'photo', 2: 'poster', 3: 'A4', 4: 'face_mask', 5: 'upper_body_mask',
               6: 'region_mask', 7: 'PC', 8: 'pad', 9: 'phone', 10: '3D_mask'}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('zip_path')
    p.add_argument('--subjects', type=int, default=3000)
    p.add_argument('--live', type=int, default=8)
    p.add_argument('--per-illum', type=int, default=3)
    p.add_argument('--seed', type=int, default=2027)
    p.add_argument('--exclude', default=None)
    return p.parse_args()


def find_split_and_subject(name):
    parts = name.replace('\\', '/').split('/')
    for i, s in enumerate(parts):
        if s in ('train', 'test') and 0 < i and i + 3 < len(parts) and parts[i - 1] == 'Data':
            return s, parts[i + 1], parts[i + 2]
    return None, None, None


def load_labels(zf, names):
    labels = {}
    for n in names:
        low = n.lower().replace('\\', '/')
        if low.endswith('_label.json') and 'intra_test' in low and ('train_label' in low or 'test_label' in low):
            with zf.open(n) as f:
                for k, v in json.load(f).items():
                    labels[k.replace('\\', '/')] = v
    return labels


def label_for(labels, name):
    key = name.replace('\\', '/')
    i = key.find('Data/')
    return labels.get(key[i:]) if i >= 0 and key[i:] in labels else labels.get(key)


def read_bbox(zf, img_name, members):
    bb = img_name.rsplit('.', 1)[0] + '_BB.txt'
    if bb not in members:
        return None
    with zf.open(bb) as f:
        s = f.read().decode('utf-8', 'ignore').split()
    return [float(v) for v in s[:4]] if len(s) >= 4 else None


def crop(img, box):
    H, W = img.shape[:2]
    x, y, w, h = box
    if x + w <= 224.5 and y + h <= 224.5 and (W > 230 or H > 230):
        x, w = x * W / 224.0, w * W / 224.0
        y, h = y * H / 224.0, h * H / 224.0
    if w < 8 or h < 8:
        return None
    cx, cy, side = x + w / 2.0, y + h / 2.0, max(w, h) * SCALE
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad > 0:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0 += pad; x1 += pad; y0 += pad; y1 += pad
    return cv2.resize(img[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def main():
    a = parse_args()
    out_dir = os.path.dirname(os.path.abspath(a.zip_path))
    excl_path = a.exclude or os.path.join(out_dir, 'selected_subjects.csv')
    if not os.path.exists(excl_path):
        print('ERROR: cannot find', excl_path, '- the subjects of paper 1 must be excluded. Use --exclude <path>.')
        sys.exit(1)
    with open(excl_path, newline='', encoding='utf-8') as f:
        excluded = {r['subject'] for r in csv.DictReader(f)}
    log = open(os.path.join(out_dir, 'celeba2_extract_log.txt'), 'w', encoding='utf-8')
    log.write('excluded_subjects\t%d\t(from %s)\n' % (len(excluded), excl_path))
    t0 = time.time()
    print('Reading the archive index (1-3 minutes)...', flush=True)
    zf = zipfile.ZipFile(a.zip_path); names = zf.namelist(); members = set(names)
    labels = load_labels(zf, names)
    print('entries %d, labels %d, excluded subjects %d (%.0f s)' % (len(names), len(labels), len(excluded), time.time() - t0), flush=True)
    if not labels:
        print('ERROR: label files not found in the archive - illumination is needed for this paper.'); sys.exit(1)

    # group images: subject -> live list, spoof by illumination
    groups = defaultdict(lambda: {'split': None, 'live': [], 'spoof': defaultdict(list)})
    for n in names:
        if not n.lower().endswith(('.jpg', '.png')):
            continue
        sp, subj, kind = find_split_and_subject(n)
        if not sp or kind not in ('live', 'spoof') or subj in excluded:
            continue
        lab = label_for(labels, n)
        if lab is None or len(lab) < 44:
            continue
        g = groups[subj]; g['split'] = sp
        if int(lab[43]) == 0:
            g['live'].append(n)
        else:
            g['spoof'][int(lab[41])].append(n)
    # eligible: has live images and at least one spoof image with an illumination label
    elig = sorted(s for s, g in groups.items() if g['live'] and any(g['spoof'][k] for k in (1, 2, 3, 4)))
    rng = random.Random(a.seed); rng.shuffle(elig); chosen = elig[:a.subjects]
    print('eligible new subjects: %d, taking %d' % (len(elig), len(chosen)), flush=True)
    log.write('eligible\t%d\ttaken\t%d\n' % (len(elig), len(chosen)))
    with open(os.path.join(out_dir, 'selected_subjects_paper2.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['split', 'subject', 'seed'])
        for s in chosen: w.writerow([groups[s]['split'], s, a.seed])

    meta = open(os.path.join(out_dir, 'celeba2_meta.csv'), 'w', newline='', encoding='utf-8')
    mw = csv.writer(meta); mw.writerow(['name', 'part', 'split', 'subject', 'live', 'spoof_type', 'spoof_name', 'illumination', 'environment'])
    out = None; part = 0; n_ok = defaultdict(int); n_skip = 0
    for i, s in enumerate(chosen):
        if i % 1000 == 0:
            if out: out.close()
            part += 1; out = open(os.path.join(out_dir, 'celeba2_frames_part%d.bin' % part), 'wb')
        g = groups[s]
        pick = rng.sample(g['live'], min(a.live, len(g['live'])))
        for k in (1, 2, 3, 4):
            cap = a.per_illum if k == 1 else 2 * a.per_illum
            lst = g['spoof'][k]; pick += rng.sample(lst, min(cap, len(lst)))
        for name in pick:
            box = read_bbox(zf, name, members)
            img = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR) if box else None
            c = crop(img, box) if img is not None else None
            if c is None:
                n_skip += 1; log.write('SKIP\t%s\n' % name); continue
            ok, buf = cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 95])
            key = name.replace('\\', '/'); lab = label_for(labels, key)
            st, ill, env, live = int(lab[40]), int(lab[41]), int(lab[42]), int(int(lab[43]) == 0)
            nb = key.encode('utf-8'); data = buf.tobytes()
            out.write(struct.pack('<II', len(nb), len(data))); out.write(nb); out.write(data)
            mw.writerow([key, part, g['split'], s, live, st, SPOOF_NAMES.get(st, 'unknown'), ill, env])
            n_ok['live' if live else 'illum%d' % ill] += 1
        if (i + 1) % 100 == 0 or i + 1 == len(chosen):
            print('%d/%d subjects, images %s, skipped %d, %.0f s' % (i + 1, len(chosen), dict(n_ok), n_skip, time.time() - t0), flush=True)
    out.close(); meta.close()
    log.write('images\t%s\tskipped\t%d\n' % (dict(n_ok), n_skip)); log.close()
    print('Done in %.0f s. Files celeba2_* are next to archive.zip' % (time.time() - t0))


if __name__ == '__main__':
    main()
