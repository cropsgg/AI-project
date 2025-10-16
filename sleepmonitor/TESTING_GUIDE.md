# SleepMonitor Model Testing Guide

## 🎯 Testing Interface Overview

I've created multiple ways to test your SleepMonitor models:

### 1. **GUI Testing Interface** (Recommended)
- **File**: `src/simple_test_gui.py`
- **Features**: Easy-to-use graphical interface
- **Best for**: Interactive testing and demonstrations

### 2. **Command-Line Testing**
- **File**: `src/quick_test.py`
- **Features**: Quick command-line testing
- **Best for**: Automated testing and scripting

### 3. **Advanced GUI** (Full-featured)
- **File**: `src/model_test_gui.py`
- **Features**: Real-time monitoring with timeline
- **Best for**: Advanced testing and development

## 🚀 Quick Start

### Option 1: GUI Testing (Easiest)

```bash
cd /Users/crops/Desktop/ai_project/sleepmonitor
source ../.venv/bin/activate
python src/simple_test_gui.py
```

**Features:**
- ✅ Model status display
- 📷 Test posture detection with camera
- 🖼️ Test posture detection with image files
- 🎤 Test snore detection with microphone
- 🔊 Test snore detection with audio files
- 📊 Real-time results display

### Option 2: Command-Line Testing

```bash
# Test posture detection on image
python src/quick_test.py --posture-image path/to/image.jpg

# Test posture detection with camera
python src/quick_test.py --posture-camera

# Test snore detection on audio file
python src/quick_test.py --snore-audio path/to/audio.wav

# Test snore detection with microphone
python src/quick_test.py --snore-mic
```

## 📋 Testing Scenarios

### Posture Detection Testing

**1. Test with Image Files:**
- Use images of people lying in bed
- Try different poses: supine, left side, right side
- Test with various lighting conditions

**2. Test with Camera:**
- Position camera to see bed area
- Lie in different positions
- Test real-time detection

**Expected Results:**
- **Supine**: Person lying on back
- **Left**: Person lying on left side
- **Right**: Person lying on right side
- **Confidence**: Should be > 30% for reliable detection

### Snore Detection Testing

**1. Test with Audio Files:**
- Use real snoring audio samples
- Test with normal breathing sounds
- Test with background noise

**2. Test with Microphone:**
- Record 3 seconds of audio
- Make snoring sounds
- Test with normal speech

**Expected Results:**
- **Snoring**: Probability > 50%
- **Non-snoring**: Probability < 50%
- **Clear distinction** between snore and non-snore

## 🎮 GUI Interface Guide

### Main Window Features

1. **Model Status Panel**
   - Shows loading status of both models
   - Green ✅ = Loaded successfully
   - Red ❌ = Error loading

2. **Test Buttons**
   - **Test Image File**: Select image for posture detection
   - **Test Camera**: Real-time posture detection
   - **Test Audio File**: Select audio for snore detection
   - **Test Microphone**: Record and test snore detection

3. **Results Panel**
   - Shows test results with timestamps
   - Scrollable log of all tests
   - Clear button to reset results

### Camera Testing Controls

When testing with camera:
- **Press 'q'**: Quit camera test
- **Press 's'**: Save current result
- **Real-time display**: Shows detected posture on video

### Microphone Testing

When testing with microphone:
- **3-second recording**: Automatically records audio
- **Real-time analysis**: Processes audio immediately
- **Clear results**: Shows snore probability

## 🔧 Troubleshooting

### Common Issues

**1. Models Not Loading**
```
❌ Error loading models: [error message]
```
- **Solution**: Check that model files exist in `models/` directory
- **Files needed**: `yolov5s_sleep.pt`, `snore_cnn.pt`

**2. Camera Not Working**
```
❌ Could not open camera
```
- **Solution**: Check camera permissions and availability
- **Alternative**: Use image file testing instead

**3. Microphone Not Working**
```
❌ Error in microphone test
```
- **Solution**: Check microphone permissions
- **Alternative**: Use audio file testing instead

**4. Import Errors**
```
ModuleNotFoundError: No module named 'cv2'
```
- **Solution**: Install missing dependencies
```bash
pip install opencv-python sounddevice librosa
```

## 📊 Expected Performance

### Posture Detection
- **Accuracy**: 91.6% mAP50 (from training results)
- **Confidence**: > 30% for reliable detection
- **Speed**: ~1 FPS processing (every 30th frame)

### Snore Detection
- **Accuracy**: 90-97% for snoring samples
- **False positives**: < 10% for non-snoring samples
- **Processing**: Real-time (1 second chunks)

## 🎯 Test Data Recommendations

### For Posture Testing
- **Good test images**: Clear view of person in bed
- **Lighting**: Well-lit, avoid shadows
- **Angle**: Top-down or side view of bed
- **Poses**: Try all three positions (supine, left, right)

### For Snore Testing
- **Good test audio**: Clear snoring sounds
- **Duration**: 1-3 seconds is sufficient
- **Quality**: Avoid background noise
- **Types**: Test both snoring and normal breathing

## 🚀 Advanced Testing

### Real-Time Monitoring
For advanced testing with real-time monitoring:

```bash
python src/model_test_gui.py
```

**Features:**
- Real-time camera and microphone
- Timeline of events
- Continuous monitoring
- Export results to JSON

### Integration Testing
Test the complete system:

```bash
python src/test_models.py
```

**Features:**
- Tests both models together
- Generates test timeline
- Validates system integration

## 📈 Performance Monitoring

### Key Metrics to Watch

1. **Posture Detection**
   - Detection confidence
   - Processing speed
   - Accuracy across different poses

2. **Snore Detection**
   - Snore probability
   - False positive rate
   - Real-time processing capability

3. **System Integration**
   - Model loading time
   - Memory usage
   - Overall system stability

## 🎉 Success Indicators

Your models are working correctly when:

✅ **Posture Detection**
- Detects supine, left, right poses
- Confidence > 30% for clear poses
- Real-time processing at ~1 FPS

✅ **Snore Detection**
- High probability (>50%) for snoring sounds
- Low probability (<50%) for normal sounds
- Clear distinction between snore/non-snore

✅ **System Integration**
- Both models load successfully
- GUI responds smoothly
- No crashes or errors

## 🆘 Getting Help

If you encounter issues:

1. **Check the logs** in the GUI results panel
2. **Verify model files** exist in `models/` directory
3. **Test individual components** using command-line tools
4. **Check dependencies** are installed correctly

The testing interface provides comprehensive feedback to help you validate your SleepMonitor system! 🎯
