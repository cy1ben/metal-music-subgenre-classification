"""Predict a genre from uniformly sampled song clips."""
import argparse
from pathlib import Path
import numpy as np
import torch
from common import ROOT, GENRES, validate_mapping
from cnn import MetalCNN
from cnn_optimized import SpectralEnsemble, make_spectral_cnn
from audio_utils import load_audio, audio_clips, feature_matrix, normalize_mel

FINAL_CHECKPOINT = 'cnn_optimized_15s_12clips_cleaned_v4.pth'

def load_model(checkpoint_path, device='cpu'):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    validate_mapping(checkpoint['label_mapping'])
    architecture = checkpoint.get('architecture', 'legacy')
    if architecture == 'legacy':
        model = MetalCNN(len(GENRES)).to(device)
    elif architecture == 'spectral_ensemble':
        member_architectures = checkpoint.get('member_architectures')
        if member_architectures is None:
            member_architectures = ['spectral_group' if enabled else 'spectral' for enabled in checkpoint['group_norm']]
        members = [make_spectral_cnn(name, len(GENRES)) for name in member_architectures]
        model = SpectralEnsemble(members).to(device)
    else:
        model = make_spectral_cnn(architecture, len(GENRES)).to(device)
    model.load_state_dict(checkpoint['model'])
    model.song_aggregation = checkpoint.get('song_aggregation', 'probability')
    model.eval()
    return model, checkpoint['audio_config']

def predict(audio_path, checkpoint_path, device=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, config = load_model(checkpoint_path, device)
    audio = load_audio(audio_path, config)
    probabilities = []
    with torch.inference_mode():
        for _, clip in audio_clips(audio, config):
            mel, _ = feature_matrix(clip, config)
            x = torch.from_numpy(normalize_mel(mel)[None, None]).to(device)
            scores = model(x).softmax(1)[0]
            if model.song_aggregation == 'vote':
                scores = torch.nn.functional.one_hot(scores.argmax(), len(GENRES)).float()
            probabilities.append(scores.cpu().numpy())
    if not probabilities:
        raise ValueError('No audio clips passed the silence check.')
    mean = np.mean(probabilities, axis=0)
    top = np.argsort(-mean, kind='stable')[:3]
    measure = 'vote_fraction' if model.song_aggregation == 'vote' else 'probability'
    print(f'Prediction: {GENRES[top[0]]}; {measure}={mean[top[0]]:.6f}; clips={len(probabilities)}')
    for index in top:
        print(f'{GENRES[index]}: {mean[index]:.6f}')
    return mean

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('audio', type=Path)
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--checkpoint', type=Path, help='Override the project checkpoint.')
    args = parser.parse_args()
    models = args.project_root / 'models'
    checkpoint = models / FINAL_CHECKPOINT
    if not checkpoint.is_file():
        checkpoint = models / 'best_cnn.pth'
    predict(args.audio, args.checkpoint or checkpoint)

if __name__ == '__main__':
    main()
