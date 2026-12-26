# Downloads and converts the real data for PROTOCOL.md into DATA_DIR (default ./data, not committed).
# Needs: curl, python3 with numpy, pyarrow, pillow.   usage: python3 fetch.py [DATA_DIR]
import os, sys, io, wave, hashlib, json, subprocess, tarfile, numpy as np, pyarrow.parquet as pq
from PIL import Image
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'); os.makedirs(D, exist_ok=True)
get = lambda url, out: os.path.exists(os.path.join(D, out)) or subprocess.run(['curl', '-sSL', '-o', os.path.join(D, out), url], check=True)
for s in ['train', 'test']: get(f'https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/{s}-00000-of-00001.parquet', f'cifar-{s}.parquet')
get('https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz', 'sc-test.tar.gz')
for s in ['train', 'test']:
    t = pq.read_table(os.path.join(D, f'cifar-{s}.parquet')).to_pydict(); ik = [k for k in t if 'im' in k][0]; lk = [k for k in t if 'label' in k][0]
    np.stack([np.asarray(Image.open(io.BytesIO(d['bytes'])).convert('RGB'), dtype=np.uint8) for d in t[ik]]).tofile(os.path.join(D, f'cifar-{s}.rgb'))
    np.array(t[lk], dtype=np.uint8).tofile(os.path.join(D, f'cifar-{s}.lab'))
sc = os.path.join(D, 'sc'); os.makedirs(sc, exist_ok=True); tarfile.open(os.path.join(D, 'sc-test.tar.gz')).extractall(sc)
words = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']; rows = {'train': [], 'test': []}
for wi, w in enumerate(words):
    for f in sorted(os.listdir(os.path.join(sc, w))):
        spk = f.split('_')[0]; split = 'test' if int(hashlib.sha1(spk.encode()).hexdigest(), 16) % 5 == 0 else 'train'   # by speaker
        with wave.open(os.path.join(sc, w, f)) as wv:
            assert wv.getframerate() == 16000 and wv.getnchannels() == 1 and wv.getsampwidth() == 2
            a = np.frombuffer(wv.readframes(wv.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        x = np.zeros(16000, np.float32); x[:min(16000, len(a))] = a[:16000]; rows[split].append((x, wi, spk))
for s in rows:
    np.stack([r[0] for r in rows[s]]).tofile(os.path.join(D, f'sc-{s}.f32')); np.array([r[1] for r in rows[s]], np.uint8).tofile(os.path.join(D, f'sc-{s}.lab'))
assert not ({r[2] for r in rows['train']} & {r[2] for r in rows['test']}), 'speaker on both sides'
json.dump({'cifar_classes': ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'], 'words': words}, open(os.path.join(D, 'meta.json'), 'w'))
print('data ready in', D)
