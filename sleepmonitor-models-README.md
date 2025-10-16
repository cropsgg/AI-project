# SleepMonitor Models Repository

This repository hosts the trained model files for the SleepMonitor application.

## 📦 Available Models

### Posture Detection Model
- **File**: `yolov5s_sleep.pt`
- **Size**: 14MB
- **Purpose**: Detects sleep postures (supine, left, right)
- **Performance**: 91.6% mAP50
- **Download**: [Latest Release](https://github.com/yourusername/sleepmonitor-models/releases/latest)

### Snore Detection Model
- **File**: `snore_cnn.pt`
- **Size**: 1MB
- **Purpose**: Detects snoring in audio
- **Performance**: 90-97% accuracy
- **Download**: [Latest Release](https://github.com/yourusername/sleepmonitor-models/releases/latest)

## 🚀 Quick Download

```bash
# Download all models
wget https://github.com/yourusername/sleepmonitor-models/releases/download/v1.0/yolov5s_sleep.pt
wget https://github.com/yourusername/sleepmonitor-models/releases/download/v1.0/snore_cnn.pt

# Or use the download script
python download_models.py
```

## 📊 Model Details

### YOLOv5 Sleep Posture Model
- **Architecture**: YOLOv5s
- **Input**: 640x640 RGB images
- **Output**: 3 classes (supine, left, right)
- **Training Data**: IEEE VIP Cup 2021 dataset
- **Training Epochs**: 30
- **Optimizer**: Adam
- **Learning Rate**: 0.01

### Tiny CNN Snore Detection Model
- **Architecture**: 3-layer CNN
- **Input**: 64x64 mel-spectrograms
- **Output**: 2 classes (snore, non-snore)
- **Training Data**: Kaggle Snoring Dataset
- **Training Epochs**: 12
- **Optimizer**: Adam
- **Learning Rate**: 0.001

## 🔧 Usage

Place the downloaded models in your SleepMonitor directory:

```
sleepmonitor/
└── models/
    ├── yolov5s_sleep.pt
    └── snore_cnn.pt
```

Then run the application:

```bash
python sleepmonitor/src/quick_demo.py
```

## 📈 Performance Metrics

### Posture Detection
- **Overall mAP50**: 91.6%
- **Overall mAP50-95**: 87.5%
- **Precision**: 89.3%
- **Recall**: 89.2%

### Snore Detection
- **Snoring samples**: 90-97% snore probability
- **Non-snoring samples**: 0-7% snore probability
- **Processing speed**: Real-time (1-second chunks)

## 🛠️ Model Training

If you want to train your own models:

1. **Download datasets**:
   - IEEE VIP Cup 2021 (posture data)
   - Kaggle Snoring Dataset (audio data)

2. **Train posture model**:
   ```bash
   cd sleepmonitor/third_party/yolov5
   python train.py --data ../data/sleep_posture/data.yaml --weights yolov5s.pt --epochs 30
   ```

3. **Train snore model**:
   ```bash
   cd sleepmonitor
   python src/snore_train.py
   ```

## 📄 License

These models are released under the same license as the main SleepMonitor project.

## 🤝 Contributing

To contribute improved models:

1. Train your model
2. Test thoroughly
3. Submit a pull request with:
   - Model file
   - Performance metrics
   - Training details

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/sleepmonitor-models/issues)
- **Main Project**: [SleepMonitor](https://github.com/yourusername/sleepmonitor)

---

**Note**: This is a template for the models repository. Create this as a separate repository to host your model files.
