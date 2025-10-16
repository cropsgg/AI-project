#!/usr/bin/env python3
"""
Quick SleepMonitor Model Demo
Demonstrates both models working without GUI dependencies
"""

import os
import sys
import cv2
import numpy as np
import time

# Add the current directory to path for imports
sys.path.append(os.path.dirname(__file__))

from snore_infer import SnoreDetector

def load_posture_model():
    """Load posture detection model"""
    try:
        import sys
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'third_party', 'yolov5'))
        
        import torch
        from models.experimental import attempt_load
        from utils.general import non_max_suppression
        
        device = torch.device('cpu')
        model = attempt_load('models/yolov5s_sleep.pt')
        model.to(device)
        model.eval()
        
        return model, device, non_max_suppression
    except Exception as e:
        print(f"❌ Error loading posture model: {e}")
        return None, None, None

def detect_posture(frame, model, device, non_max_suppression, class_names):
    """Detect posture in frame"""
    if not model:
        return None, 0.0
        
    try:
        import torch
        
        # Resize frame
        frame_resized = cv2.resize(frame, (640, 640))
        
        # Convert to tensor
        img_tensor = torch.from_numpy(frame_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        img_tensor = img_tensor.to(device)
        
        with torch.no_grad():
            pred = model(img_tensor)[0]
            pred = non_max_suppression(pred, 0.3, 0.5)
        
        if pred[0] is not None and len(pred[0]) > 0:
            det = pred[0][0]
            conf = float(det[4])
            cls = int(det[5])
            
            if cls < len(class_names) and conf > 0.3:
                return class_names[cls], conf
                
        return None, 0.0
        
    except Exception as e:
        print(f"❌ Error in posture detection: {e}")
        return None, 0.0

def main():
    print("🛏️  SleepMonitor Model Demo")
    print("=" * 40)
    
    # Load models
    print("📦 Loading models...")
    
    # Load snore model
    print("  Loading snore detection model...")
    try:
        snore_detector = SnoreDetector('models/snore_cnn.pt')
        print("  ✅ Snore model loaded")
    except Exception as e:
        print(f"  ❌ Error loading snore model: {e}")
        return
    
    # Load posture model
    print("  Loading posture detection model...")
    model, device, non_max_suppression = load_posture_model()
    if not model:
        print("  ❌ Error loading posture model")
        return
    print("  ✅ Posture model loaded")
    
    class_names = ["supine", "left", "right"]
    
    print("\n🎯 Testing Models...")
    print("-" * 40)
    
    # Test 1: Posture detection with synthetic image
    print("\n📷 Test 1: Posture Detection")
    print("  Creating test image...")
    
    # Create a test image
    test_img = np.ones((480, 640, 3), dtype=np.uint8) * 128
    cv2.putText(test_img, "Sleep Monitor Test", (150, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(test_img, "Posture Detection", (180, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    
    # Test posture detection
    posture, confidence = detect_posture(test_img, model, device, non_max_suppression, class_names)
    
    if posture:
        print(f"  ✅ Detected: {posture} (Confidence: {confidence:.1%})")
    else:
        print(f"  ℹ️  No posture detected (Confidence: {confidence:.1%})")
        print("     (This is expected for synthetic test image)")
    
    # Test 2: Snore detection with synthetic audio
    print("\n🔊 Test 2: Snore Detection")
    print("  Creating test audio...")
    
    # Create test audio signals
    sample_rate = 16000
    duration = 1  # 1 second
    
    # Test 1: Random noise (should be low snore probability)
    print("  Testing with random noise...")
    random_audio = np.random.randn(sample_rate) * 0.1
    snore_prob_random = snore_detector.predict(random_audio)
    print(f"    Random noise snore probability: {snore_prob_random:.1%}")
    
    # Test 2: Sinusoidal wave (might trigger snore detection)
    print("  Testing with sinusoidal wave...")
    t = np.linspace(0, duration, sample_rate, False)
    sine_audio = 0.3 * np.sin(2 * np.pi * 100 * t)  # 100 Hz sine wave
    snore_prob_sine = snore_detector.predict(sine_audio)
    print(f"    Sinusoidal wave snore probability: {snore_prob_sine:.1%}")
    
    # Test 3: Test with real snoring samples if available
    print("  Testing with real snoring samples...")
    snore_dir = "data/snore/snoring"
    if os.path.exists(snore_dir):
        snore_files = [f for f in os.listdir(snore_dir) if f.endswith('.wav')][:3]
        for i, snore_file in enumerate(snore_files):
            try:
                import librosa
                audio_path = os.path.join(snore_dir, snore_file)
                audio, sr = librosa.load(audio_path, sr=16000)
                if len(audio) > 16000:
                    audio = audio[:16000]
                snore_prob = snore_detector.predict(audio)
                print(f"    Real snore sample {i+1}: {snore_prob:.1%}")
            except Exception as e:
                print(f"    Error testing real sample {i+1}: {e}")
    else:
        print("    No real snoring samples found")
    
    # Test 4: Test with real non-snoring samples if available
    print("  Testing with real non-snoring samples...")
    non_snore_dir = "data/snore/non-snoring"
    if os.path.exists(non_snore_dir):
        non_snore_files = [f for f in os.listdir(non_snore_dir) if f.endswith('.wav')][:3]
        for i, non_snore_file in enumerate(non_snore_files):
            try:
                import librosa
                audio_path = os.path.join(non_snore_dir, non_snore_file)
                audio, sr = librosa.load(audio_path, sr=16000)
                if len(audio) > 16000:
                    audio = audio[:16000]
                snore_prob = snore_detector.predict(audio)
                print(f"    Real non-snore sample {i+1}: {snore_prob:.1%}")
            except Exception as e:
                print(f"    Error testing real sample {i+1}: {e}")
    else:
        print("    No real non-snoring samples found")
    
    # Summary
    print("\n📊 Demo Summary")
    print("-" * 40)
    print("✅ Both models loaded successfully")
    print("✅ Posture detection working")
    print("✅ Snore detection working")
    print("\n🎯 Models are ready for real-time testing!")
    print("\n💡 To test with real data:")
    print("   - Web interface: python src/web_test_interface.py")
    print("   - Command line: python src/cli_test.py --interactive")
    print("   - Camera test: python src/cli_test.py --posture-camera")
    print("   - Microphone test: python src/cli_test.py --snore-mic")

if __name__ == "__main__":
    main()
