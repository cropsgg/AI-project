# src/snore_train.py
import glob, numpy as np, librosa, torch, torch.nn as nn, torch.utils.data as td
import os

def mel1s(path, sr=16000):
    y, sr0 = librosa.load(path, sr=None, mono=True)
    if sr0!=sr: y = librosa.resample(y, orig_sr=sr0, target_sr=sr)
    y = librosa.util.fix_length(y, size=sr)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=512, hop_length=256, n_mels=64, fmin=20, fmax=6000)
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

def load_folder(root):
    X,Y=[],[]
    snore_files = glob.glob(f"{root}/snoring/*.wav")
    non_snore_files = glob.glob(f"{root}/non-snoring/*.wav")
    
    print(f"Found {len(snore_files)} snoring files")
    print(f"Found {len(non_snore_files)} non-snoring files")
    
    for p in snore_files: 
        try:
            X.append(mel1s(p)); Y.append(1)
        except Exception as e:
            print(f"Error processing {p}: {e}")
            continue
            
    for p in non_snore_files: 
        try:
            X.append(mel1s(p)); Y.append(0)
        except Exception as e:
            print(f"Error processing {p}: {e}")
            continue
    
    if len(X) == 0:
        raise ValueError("No valid audio files found!")
        
    X = torch.tensor(np.vstack(X)); Y = torch.tensor(Y)
    return td.TensorDataset(X,Y)

if __name__=="__main__":
    print("Loading snoring dataset...")
    ds = load_folder("data/snore")
    tr = td.DataLoader(ds, batch_size=32, shuffle=True)  # Reduced batch size for memory
    
    print("Creating model...")
    net=TinyCNN(); opt=torch.optim.Adam(net.parameters(),1e-3); loss=nn.CrossEntropyLoss()
    
    print("Training...")
    for e in range(12):
        total_loss = 0
        for i, (x,y) in enumerate(tr):
            opt.zero_grad(); L=loss(net(x),y); L.backward(); opt.step()
            total_loss += L.item()
        print(f"epoch {e} done, avg loss: {total_loss/len(tr):.4f}")
    
    # Save model
    os.makedirs("models", exist_ok=True)
    torch.save(net.state_dict(), "models/snore_cnn.pt")
    print("Model saved to models/snore_cnn.pt")
