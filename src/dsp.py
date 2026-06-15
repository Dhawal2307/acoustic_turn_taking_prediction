import torch as th
import torchaudio.transforms as T
import torchaudio.functional as F

class AcousticProsodyExtractor:
    '''
    Processes 16Khz mono audio waveforms and extracts prosody features into a multi features matrix.
    Representing log mels, F0 pitch, and Delta Energy
    '''
    def __init__(self, sampling_rate=16000, n_mels = 64, hop_len = 160):
        self.sample_rate = sampling_rate
        self.n_mels = n_mels
        self.hop_len = hop_len
        self.n_ftt = 400

        self.mel_transformer = T.MelSpectrogram(sample_rate=self.sample_rate, n_fft=self.n_ftt, win_length= self.n_ftt ,hop_length=self.hop_len, n_mels=self.n_mels, power=2.0)


    def __call__(self, waveform: th.tensor) -> th.tensor:
        '''
        Args:
            waveform: Tensor: Audio tensor of shape (1, num_samples) representing a mono audio signal sampled at 16kHz.
        Returns:
            Tensor: Feature matrix of shape (time_steps, 66) where 66 corresponds to 64 log mel spectrogram features, 1 F0 pitch feature, and 1 Delta Energy feature.

        Extracts the prosody features from the input waveform and returns a multi features matrix.
        '''

        if waveform.ndim == 2:
            waveform = waveform.squeeze(0)

        wave_1d = waveform.clone()
        wave_2d = wave_1d.unsqueeze(0)

        # --- 1. Compute Log-Mel Spectrogram ---
        mel_spec = self.mel_transformer(wave_2d)  # Shape: (1, n_mels, time_steps)
        log_mel = th.log(mel_spec + 1e-6)     # Stable log scaling to prevent log(0)
        log_mel = log_mel.squeeze(0)             # Shape: (n_mels, time_steps)
        time_steps = log_mel.shape[-1]

        # --- 2. Track fundamental frequency (F0 Pitch) ---
        # frame time must align with hop_len / sample rate = 64/1600 = 0.01 s(10ms)
        pitch = F.detect_pitch_frequency(
            wave_1d,
            sample_rate=self.sample_rate,
            frame_time=0.01,
            freq_low=85,
            freq_high=3500
        )  # Shape: (pitch_frames,)

        pitch_2d = pitch.unsqueeze(0).unsqueeze(0) # Shape: (1, 1, pitch_frames)
        pitch_aligned = th.nn.functional.interpolate(
            pitch_2d, size=time_steps, mode='linear', align_corners=False
        ).squeeze(0)  # Shape: (1, time_steps)

        # Min-max scale the pitch vector to bring it within stable neural operational limits
        pitch_max = pitch_aligned.max()
        pitch_min = pitch_aligned.min()
        if pitch_max > pitch_min:
            pitch_normalized = (pitch_aligned - pitch_min) / (pitch_max - pitch_min)
        else:
            pitch_normalized = th.zeros_like(pitch_aligned)

        # --- 3. Compute Delta RMS Energy Velocity ---
        # Calculate raw frame-level root-mean-square power from energy spectra
        rms_energy = th.sqrt(th.mean(mel_spec**2, dim=1)) # Shape: (1, time_steps)

        # Compute first discrete derivative (velocity) across adjacent steps
        delta_energy = th.zeros_like(rms_energy)
        delta_energy[:, 1:] = rms_energy[:, 1:] - rms_energy[:, :-1]
        delta_energy = delta_energy.squeeze(0).unsqueeze(0) # Shape: (1, time_steps)

        # --- 4. Matrix Concatenation ---
        # Stack channels column-wise: 64 (Mel) + 1 (Pitch) + 1 (Delta) = 66 total features
        feature_matrix = th.cat([log_mel, pitch_normalized, delta_energy], dim=0) # Shape: (66, time_steps)

        # Transpose to output structural layout: (Time, Features)
        return feature_matrix.T