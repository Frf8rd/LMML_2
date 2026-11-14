import wave
import numpy as np
import matplotlib.pyplot as plt

w = wave.open("challenge.wav")
samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
plt.specgram(samples, NFFT=1024, Fs=w.getframerate(), noverlap=768)
plt.ylim(2800, 4000)
plt.xlabel("Timp (s)")
plt.ylabel("Frecventa (Hz)")
plt.title("Spectrograma challenge.wav")
plt.show()

