import sounddevice as sd
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import threading
import crepe

# ---- CONFIG ----
fs = 16000        # sample rate
blocksize = 1024    # samples per block
duration = 5        # seconds shown in window
window_size = 500

computer_mic_index = 2
phone_mic_index = 0

# ---- BUFFERS ----
buffers = {
    "computer_mic": deque(maxlen=window_size),
    "phone_mic": deque(maxlen=window_size)
}

# Initialize with zeros
for b in buffers.values():
    b.extend(np.zeros(window_size))

counter = 0

# ---- CALLBACK FUNCTIONS ----
def callback_computer(indata, frames, time, status):
    time2, f0_2, conf2, _ = crepe.predict(indata, fs, viterbi=True)
    print(time2)
    if status:
        print("Computer mic:", status)
    buffers["computer_mic"].append(f0_2[0])


def callback_phone(indata, frames, time, status):
    time1, f0_1, conf1, _ = crepe.predict(indata, fs, viterbi=True)
    if status:
        print("Phone mic:", status)
    buffers["phone_mic"].append(f0_1[0])

# ---- START STREAMS ----
stream1 = sd.InputStream(
    device=computer_mic_index, samplerate=fs, channels=1,
    blocksize=blocksize, callback=callback_computer
)
stream2 = sd.InputStream(
    device=phone_mic_index, samplerate=fs, channels=1,
    blocksize=blocksize, callback=callback_phone
)

stream1.start()
stream2.start()

# ---- LIVE PLOTTING ----
plt.ion()
fig, ax = plt.subplots(figsize=(10, 5))
t = np.linspace(-duration, 0, window_size)

line1, = ax.plot(t, np.zeros(window_size), label="Computer Mic")
line2, = ax.plot(t, np.zeros(window_size), label="Phone Mic", alpha=0.7)

ax.set_ylim(0, 1000)
ax.set_xlim(-duration, 0)
ax.set_xlabel("Time [s]")
ax.set_ylabel("Pitch")
ax.legend()
ax.set_title("Live Microphone Streams")

print("🎤 Streaming... press Ctrl+C to stop.")


try:
    while True:
        # Convert deque → np.array for plotting
        y1 = np.array(buffers["computer_mic"])
        y2 = np.array(buffers["phone_mic"])

        line1.set_ydata(y1)
        line2.set_ydata(y2)
        plt.pause(0.01)

except KeyboardInterrupt:
    print("\nStopping streams...")
finally:
    stream1.stop()
    stream2.stop()
    stream1.close()
    stream2.close()
    plt.ioff()
    plt.show()
