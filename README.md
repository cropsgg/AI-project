# SleepMonitor - AI-Powered Sleep Analysis System

A comprehensive sleep monitoring system that combines computer vision and audio processing to analyze sleep patterns in real-time.

## 🌟 Features

- **Sleep Posture Detection**: YOLOv5-based classification of sleeping positions (supine, left, right)
- **Snore Detection**: Tiny CNN for real-time snoring detection from audio
- **Timeline Generation**: JSON output with sleep statistics and restfulness score
- **Multiple Interfaces**: Web, GUI, and command-line options
- **Real-time Processing**: Simultaneous audio and video analysis
- **Privacy-First**: Camera only sees the sleeping area, not the person

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone https://github.com/yourusername/sleepmonitor.git
cd sleepmonitor
python setup.py
```

### 2. Download Required Files

The setup script will guide you through downloading:
- **Trained Models**: Download from [Releases](https://github.com/yourusername/sleepmonitor/releases)
- **Datasets**: Download from Kaggle (links provided by setup script)

### 3. Run the Application

```bash
# Quick demo
python sleepmonitor/src/quick_demo.py

# Web interface
python sleepmonitor/src/web_test_interface.py
# Open http://localhost:8080

# Full monitoring
python sleepmonitor/src/sleep_monitor_integrated.py
```

## 📊 Performance Metrics

### Posture Detection
- **Overall mAP50**: 91.6%
- **Overall mAP50-95**: 87.5%
- **Precision**: 89.3%
- **Recall**: 89.2%

### Snore Detection
- **Snoring samples**: 90-97% snore probability
- **Non-snoring samples**: 0-7% snore probability
- **Real-time processing**: 1-second audio chunks

## 🏗️ System Architecture

```
Audio Input (Mic) → SnoreDetector → Timeline
Video Input (Cam) → YOLOv5 Posture → Timeline
                                    ↓
                              JSON Export + Restfulness Score
```

## 📁 Project Structure

```
sleepmonitor/
├── models/                    # Trained models (download separately)
├── data/                      # Datasets (download separately)
├── src/                       # Source code
│   ├── sleep_monitor_integrated.py  # Main monitoring system
│   ├── snore_infer.py         # Snore detection
│   ├── posture_infer_runner.py # Posture detection
│   ├── web_test_interface.py  # Web interface
│   └── quick_demo.py          # Quick demo
├── third_party/              # YOLOv5 (downloaded by setup)
└── README.md                 # This file
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- Webcam and microphone
- 4GB+ RAM recommended

### Dependencies
```bash
pip install torch torchvision opencv-python librosa sounddevice pyaudio flask pillow scikit-learn
```

## 📦 Required Files (Download Separately)

Due to GitHub's file size limits, these files must be downloaded separately:

### Models (Required)
- `sleepmonitor/models/yolov5s_sleep.pt` - Posture detection model (14MB)
- `sleepmonitor/models/snore_cnn.pt` - Snore detection model (1MB)

### Datasets (Optional - for training)
- IEEE VIP Cup 2021 dataset (3.2GB)
- Kaggle Snoring Dataset (500MB)

### Third-party (Auto-downloaded)
- YOLOv5 repository (downloaded by setup script)

## 🎮 Usage Examples

### Web Interface
```bash
python sleepmonitor/src/web_test_interface.py
# Open http://localhost:8080 in your browser
```

### Command Line Testing
```bash
# Test both models
python sleepmonitor/src/quick_demo.py

# Test individual components
python sleepmonitor/src/test_models.py
```

### Full Monitoring
```bash
python sleepmonitor/src/sleep_monitor_integrated.py
```

## 📊 Output Format

The system generates a JSON file with:
- **Summary**: Overall sleep statistics and restfulness score (0-100)
- **Timeline**: Detailed event log with timestamps
- **Metrics**: Posture distribution, snore rate, movement patterns

Example output:
```json
{
  "summary": {
    "total_duration_seconds": 3600,
    "posture_distribution": {"supine": 45, "left": 30, "right": 25},
    "posture_changes": 12,
    "snore_events": 8,
    "snore_rate": 0.15,
    "restfulness_score": 78
  },
  "timeline": [...]
}
```

## 🔧 Troubleshooting

### Models Not Loading
- Ensure model files are in `sleepmonitor/models/`
- Check file permissions
- Run `python sleepmonitor/src/quick_demo.py` to test

### Camera/Microphone Issues
- Check device permissions
- Try different camera/microphone
- Use file upload options in web interface

### Import Errors
```bash
pip install -r requirements.txt
```

## 📈 Training (Advanced)

### Train Posture Model
```bash
cd sleepmonitor/third_party/yolov5
python train.py --data ../data/sleep_posture/data.yaml --weights yolov5s.pt --epochs 30
```

### Train Snore Model
```bash
cd sleepmonitor
python src/snore_train.py
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **IEEE VIP Cup 2021** for sleep posture dataset
- **Kaggle** for snoring dataset
- **Ultralytics** for YOLOv5
- **PyTorch** team for the deep learning framework

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/sleepmonitor/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/sleepmonitor/discussions)
- **Documentation**: [Wiki](https://github.com/yourusername/sleepmonitor/wiki)

## 🎯 Roadmap

- [ ] Water-glass trigger system for event-driven analysis
- [ ] Integration with sleep tracking apps
- [ ] Real-time alerts for sleep disturbances
- [ ] Advanced sleep stage detection
- [ ] Mobile app companion
- [ ] Cloud-based analysis

---

**Made with ❤️ for better sleep monitoring**
