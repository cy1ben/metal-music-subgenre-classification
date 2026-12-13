"""One feature extraction implementation for preprocessing and inference."""
import hashlib
import librosa
import numpy as np
from common import AUDIO_CONFIG

def check_config(config):
    required = set(AUDIO_CONFIG) - {'min_clip_rms'}
    if not required <= set(config) <= set(AUDIO_CONFIG):
        raise ValueError('Audio configuration keys are invalid.')
    if any(not np.isfinite(config[key]) or float(config[key]) <= 0 for key in required):
        raise ValueError('Audio parameters must be positive.')
    if not 0 <= float(config.get('min_clip_rms', 0.0)) <= 1:
        raise ValueError('The minimum clip RMS must be between zero and one.')
    if config['n_mfcc'] > config['n_mels']:
        raise ValueError('n_mfcc must not exceed n_mels.')

def frame_count(config):
    return 1 + int(round(config['sample_rate'] * config['clip_seconds'])) // config['hop_length']

def load_audio(path, config):
    check_config(config)
    audio, _ = librosa.load(path, sr=config['sample_rate'], mono=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f'Empty or non-finite audio: {path}')
    return audio.astype(np.float32)

def audio_clips(audio, config, *, silent_starts=None):
    samples = int(round(config['sample_rate'] * config['clip_seconds']))
    maximum = max(0, len(audio) - samples)
    # Keep start times at least one second apart; short songs get fewer clips.
    count = min(config['clips_per_song'], 1 + maximum // config['sample_rate'])
    starts = np.unique(np.linspace(0, maximum, count).astype(int))
    seen = set()
    min_rms = float(config.get('min_clip_rms', 0.0))
    for start in starts:
        clip = audio[start:start + samples]
        # Measure the decoded waveform before padding or peak normalization.
        if min_rms and np.mean(np.square(clip), dtype=np.float64) < min_rms ** 2:
            if silent_starts is not None:
                silent_starts.append(int(start))
            continue
        clip = np.pad(clip, (0, samples - len(clip))).astype(np.float32)
        digest = hashlib.sha256(clip.tobytes()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        yield int(start), clip

def feature_matrix(audio, config=None):
    config = dict(config or AUDIO_CONFIG)
    check_config(config)
    power = librosa.feature.melspectrogram(y=audio, sr=config['sample_rate'],
        n_fft=config['n_fft'], hop_length=config['hop_length'], n_mels=config['n_mels'], center=True)
    mel = librosa.power_to_db(power, ref=np.max)
    mfcc = librosa.feature.mfcc(S=mel, n_mfcc=config['n_mfcc'])
    mel, mfcc = mel.astype(np.float32), mfcc.astype(np.float32)
    frames = frame_count(config)
    for array, bands in ((mel, config['n_mels']), (mfcc, config['n_mfcc'])):
        if array.shape != (bands, frames) or not np.isfinite(array).all():
            raise ValueError(f'Invalid feature: shape={array.shape}, expected={(bands, frames)}')
    return mel, mfcc

def normalize_mel(mel):
    return ((mel - mel.mean()) / (mel.std() + 1e-6)).astype(np.float32)

def mfcc_vector(mfcc):
    if mfcc.ndim != 2 or mfcc.shape[0] != 40 or not np.isfinite(mfcc).all():
        raise ValueError('Expected a finite (40, frames) MFCC array.')
    return np.concatenate((mfcc.mean(axis=1), mfcc.std(axis=1))).astype(np.float32)
