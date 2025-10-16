# SleepMonitor MVP - YOLOv5 Sleeping-Posture + SnoreNet

A software-only sleep monitoring system that combines:
- **Posture Detection**: YOLOv5-based classification of sleeping positions (supine, left, right)
- **Snore Detection**: Tiny CNN for real-time snoring detection from audio
- **Timeline Generation**: JSON output with sleep statistics and restfulness score

## Quick Start

1. **Install dependencies**:
```bash
cd sleepmonitor
source ../.venv/bin/activate
pip install ultralytics opencv-python pyaudio librosa soundfile scikit-learn
```

2. **Run the integrated monitor**:
```bash
python src/sleep_monitor_integrated.py
```

3. **View results**: Check the generated `sleep_timeline_*.json` file for detailed sleep analysis.

## System Architecture

```
Audio Input (Mic) → SnoreDetector → Timeline
Video Input (Cam) → YOLOv5 Posture → Timeline
                                    ↓
                              JSON Export + Restfulness Score
```

## Features

- **Real-time Processing**: Simultaneous audio and video analysis
- **Privacy-First**: Camera only sees the sleeping area, not the person
- **Energy Efficient**: Optimized models for low-power operation
- **Comprehensive Output**: Detailed timeline with posture changes, snore events, and restfulness metrics

## Model Performance

- **Snore Detection**: 78.6% accuracy on test dataset
- **Posture Detection**: 56.4% mAP50 on synthetic dataset
- **Processing Speed**: ~1 FPS for posture, real-time for audio

## Output Format

The system generates a JSON file with:
- **Summary**: Overall sleep statistics and restfulness score (0-100)
- **Timeline**: Detailed event log with timestamps
- **Metrics**: Posture distribution, snore rate, movement patterns

## Future Enhancements

- Water-glass trigger system for event-driven video analysis
- Integration with sleep tracking apps
- Real-time alerts for sleep disturbances
- Advanced sleep stage detection

## Dependencies

- Python 3.8+
- PyTorch
- OpenCV
- Librosa
- PyAudio
- Ultralytics YOLOv5
