import librosa, numpy as np, crepe, matplotlib.pyplot as plt

def harmony_score(file1, file2):
    y1, sr1 = librosa.load(file1, sr=16000, mono=True)
    y2, sr2 = librosa.load(file2, sr=16000, mono=True)
    
    time1, f0_1, conf1, _ = crepe.predict(y1, sr1, viterbi=True)
    time2, f0_2, conf2, _ = crepe.predict(y2, sr2, viterbi=True)
    
    # extracting f0
    n = min(len(f0_1), len(f0_2))
    f0_1, f0_2 = f0_1[:n], f0_2[:n]
    conf1, conf2 = conf1[:n], conf2[:n]

    # cleaning audio  
    mask = (conf1 > 0.6) & (conf2 > 0.6)
    f0_1, f0_2 = f0_1[mask], f0_2[mask]
    
    interval_cents = 1200 * np.log2(f0_2 / f0_1)
    consonant_intervals = np.array([0, 300, 400, 500, 700, 1200])
    distances = np.min(np.abs(interval_cents - consonant_intervals[:, None]), axis=0)
    mean_distance = np.mean(distances)

    score = float(np.clip(100 - (mean_distance / 12), 1, 100))

    # ---- plot pitch contours ----
    plt.figure(figsize=(10, 4))
    plt.plot(f0_1, label='Voice 1', linewidth=1.5)
    plt.plot(f0_2, label='Voice 2', linewidth=1.5)
    plt.title(f'Pitch Contours — Harmony Score: {score:.1f}/100')
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (Hz)')
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    return score

print(harmony_score("voice1.wav", "voice2.wav"))
