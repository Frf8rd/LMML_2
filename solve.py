import numpy as np, soundfile as sf, scipy.signal as sg, noisereduce as nr
import torch, re, sys
from transformers import Wav2Vec2ForCTC, AutoProcessor

IN = "voice_note.wav"
y, sr = sf.read(IN); y = y if y.ndim == 1 else y.mean(1)
y = y.astype(np.float32)

# 1) detectează automat liniile vuvuzelelor (vârfuri înguste, constante în timp)
f, P = sg.welch(y, sr, nperseg=1 << 16)           # rezoluție ~0.25 Hz
L = 10 * np.log10(P + 1e-18)
base = sg.medfilt(L, 401)
mask = (f > 80) & (f < 4000)
pk, _ = sg.find_peaks(np.where(mask, L - base, -99), height=8, distance=20)
freqs = f[pk]
print("Frecvențe notch:", np.round(freqs, 1))

# 2) notch pe fiecare vârf + high-pass
for fr in freqs:
    b, a = sg.iirnotch(fr, Q=60, fs=sr)
    y = sg.filtfilt(b, a, y)
b, a = sg.butter(4, 150, "highpass", fs=sr)
y = sg.filtfilt(b, a, y)

# 3) denoise
y = nr.reduce_noise(y=y, sr=sr, stationary=False, prop_decrease=0.9)
y = y / (np.abs(y).max() + 1e-9) * 0.9
sf.write("clean.wav", y, sr)

# 4) segmentul 6:45-8:15
S, E = 6 * 60 + 45, 8 * 60 + 15
seg = y[S * sr:E * sr]
sf.write("segment.wav", seg, sr)

# 5) ASR isiZulu cu MMS
name = "facebook/mms-1b-all"
proc = AutoProcessor.from_pretrained(name)
model = Wav2Vec2ForCTC.from_pretrained(name)
proc.tokenizer.set_target_lang("zul"); model.load_adapter("zul")
model.eval()

win, hop = 8 * sr, 4 * sr          # ferestre suprapuse, ca să nu tăiem cuvântul
for st in range(0, len(seg) - sr, hop):
    chunk = seg[st:st + win]
    inp = proc(chunk, sampling_rate=sr, return_tensors="pt")
    with torch.no_grad():
        ids = model(**inp).logits.argmax(-1)[0]
    txt = proc.decode(ids)
    t = S + st // sr
    print(f"[{t//60}:{t%60:02d}] {txt}")
    if re.search(r"k+h?o+d+i", txt, re.I):
        print("   <<< posibil 'ikhodi' – cuvântul următor e cheia")