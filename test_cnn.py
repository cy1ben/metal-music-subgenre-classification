"""Check forward/backward propagation and optional real features."""
import numpy as np
import torch
from cnn import MetalCNN
from common import ROOT, AUDIO_CONFIG, read_csv
from audio_utils import frame_count, normalize_mel

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'CUDA available: {torch.cuda.is_available()}; device: {device}')
    model = MetalCNN().to(device)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')
    for frames in (431, frame_count(AUDIO_CONFIG)):
        model.zero_grad(set_to_none=True)
        x = torch.randn(4, 1, 128, frames, device=device)
        output = model(x)
        assert output.shape == (4, 10)
        output.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        print(f'Forward/backward passed: {tuple(x.shape)} -> {tuple(output.shape)}')
    path = ROOT / 'data/clips.csv'
    rows = read_csv(path) if path.exists() else []
    if rows:
        mel = np.load(ROOT / rows[0]['mel_path'], allow_pickle=False)
        with torch.inference_mode():
            model.eval()
            assert model(torch.from_numpy(normalize_mel(mel)[None, None]).to(device)).shape == (1, 10)
        print(f'Real feature passed: {mel.shape}')
    else:
        print('No real processed features yet.')

if __name__ == '__main__':
    main()
