# src/snore_infer.py
import torch
import torch.nn as nn
import numpy as np
import librosa
import soundfile as sf

def mel1s(audio_data, sr=16000):
    """Convert 1 second of audio to mel spectrogram"""
    if len(audio_data) != sr:
        audio_data = librosa.util.fix_length(audio_data, size=sr)
    S = librosa.feature.melspectrogram(y=audio_data, sr=sr, n_fft=512, hop_length=256, n_mels=64, fmin=20, fmax=6000)
    return librosa.power_to_db(S, ref=np.max).astype("float32")[None, None, ...]

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
          nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
          nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
          nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1,1)))
        self.fc = nn.Linear(64,2)
    def forward(self,x): return self.fc(self.net(x).flatten(1))

class SnoreDetector:
    def __init__(self, model_path="models/snore_cnn.pt"):
        self.model = TinyCNN()
        self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
        self.model.eval()
        
    def predict(self, audio_data, sr=16000):
        """Predict snore probability for 1 second of audio"""
        with torch.no_grad():
            mel = mel1s(audio_data, sr)
            mel_tensor = torch.tensor(mel)
            logits = self.model(mel_tensor)
            prob = torch.softmax(logits, dim=1)
            return float(prob[0][1])  # Return probability of snoring

if __name__ == "__main__":
    # Test the snore detector
    detector = SnoreDetector()
    
    # Test with a random audio signal
    test_audio = np.random.randn(16000)  # 1 second of random noise
    prob = detector.predict(test_audio)
    print(f"Snore probability for test audio: {prob:.3f}")
