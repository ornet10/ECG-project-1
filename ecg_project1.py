import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks , butter , filtfilt

record = wfdb.rdrecord('100', pn_dir='mitdb')

ecg_signal = record.p_signal[:, 0]
fs = record.fs
# Bandpass filter design (0.5–40 Hz)
lowcut = 0.5
highcut = 40

nyquist = 0.5 * fs
low = lowcut / nyquist
high = highcut / nyquist

b, a = butter(4, [low, high], btype='band')
filtered_ecg = filtfilt(b, a, ecg_signal)

time = np.arange(len(filtered_ecg)) / fs

#FIND PEAKS FIRST
peaks, _ = find_peaks(filtered_ecg, distance=fs*0.6)

#PLOT ECG
plt.figure(figsize=(10,4))
plt.plot(time, filtered_ecg)

#MARK PEAKS
plt.plot(time[peaks], filtered_ecg[peaks], 'ro')

plt.xlabel("Time (seconds)")
plt.ylabel("ECG Voltage (mV)")
plt.title("filtered ECG with Detected R-peaks")
plt.xlim(0,5)
plt.show()

#HEART RATE
peak_times = time[peaks]
rr_intervals = np.diff(peak_times)
heart_rate = 60 / np.mean(rr_intervals)

print("Estimated Heart Rate:", heart_rate, "bpm")
# ---------------- FFT ANALYSIS ----------------

# Compute FFT of raw and filtered signals
fft_raw = np.fft.fft(ecg_signal)
fft_filtered = np.fft.fft(filtered_ecg)

# Frequency axis
freqs = np.fft.fftfreq(len(ecg_signal), 1/fs)

# Keep only positive frequencies
positive = freqs > 0
freqs = freqs[positive]
fft_raw = np.abs(fft_raw[positive])
fft_filtered = np.abs(fft_filtered[positive])

# Plot frequency spectrum
plt.figure(figsize=(10,4))
plt.plot(freqs, fft_raw, label='Raw ECG')
plt.plot(freqs, fft_filtered, label='Filtered ECG')
plt.xlim(0,50)  # Focus on ECG relevant range
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title("Frequency Spectrum: Raw vs Filtered ECG")
plt.legend()
plt.show()
