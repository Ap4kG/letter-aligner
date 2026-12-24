import time, wave
from piper import PiperVoice

voice = PiperVoice.load("data/voices/ru_RU-dmitri-medium.onnx", include_alignments=True)
text = "Привет! Это проверка синтеза речи для нейросети. Сегодня хорошая погода, и мы идём гулять в парк."
t = time.time()
with wave.open("data/test_piper.wav", "wb") as f:
    alignments = voice.synthesize_wav(text, f, include_alignments=True)
elapsed = time.time() - t
info = wave.open("data/test_piper.wav")
print("elapsed", round(elapsed, 3), "s; audio", round(info.getnframes()/info.getframerate(), 2), "s")
if alignments:
    print("alignments:", len(alignments))
    for a in alignments[:8]:
        print(a)
