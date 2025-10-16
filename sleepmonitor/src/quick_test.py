#!/usr/bin/env python3
"""
Quick SleepMonitor Model Testing Script
Command-line interface for testing both models
"""

import sys
import os
import cv2
import numpy as np
import time
import argparse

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
        print(f"Error loading posture model: {e}")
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
        print(f"Error in posture detection: {e}")
        return None, 0.0

def test_posture_image(image_path):
    """Test posture detection on image"""
    print(f"Testing posture detection on: {image_path}")
    
    # Load models
    model, device, non_max_suppression = load_posture_model()
    if not model:
        print("❌ Could not load posture model")
        return
        
    class_names = ["supine", "left", "right"]
    
    # Load image
    frame = cv2.imread(image_path)
    if frame is None:
        print("❌ Could not load image")
        return
        
    # Detect posture
    posture, confidence = detect_posture(frame, model, device, non_max_suppression, class_names)
    
    # Display result
    if posture:
        print(f"✅ Detected: {posture} (Confidence: {confidence:.1%})")
    else:
        print(f"❌ No posture detected (Confidence: {confidence:.1%})")

def test_posture_camera():
    """Test posture detection with camera"""
    print("Testing posture detection with camera...")
    print("Press 'q' to quit, 's' to save result")
    
    # Load models
    model, device, non_max_suppression = load_posture_model()
    if not model:
        print("❌ Could not load posture model")
        return
        
    class_names = ["supine", "left", "right"]
    
    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open camera")
        return
        
    print("📹 Camera opened")
    
    frame_count = 0
    last_result = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Process every 30th frame (1 FPS)
        if frame_count % 30 == 0:
            posture, confidence = detect_posture(frame, model, device, non_max_suppression, class_names)
            if posture and confidence > 0.3:
                last_result = f"{posture} ({confidence:.1%})"
        
        # Draw result on frame
        if last_result:
            cv2.putText(frame, f"Posture: {last_result}", (10, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("Posture Detection - Press 'q' to quit, 's' to save", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and last_result:
            print(f"💾 Saved result: {last_result}")
            
    cap.release()
    cv2.destroyAllWindows()
    print("📹 Camera test completed")

def test_snore_audio(audio_path):
    """Test snore detection on audio file"""
    print(f"Testing snore detection on: {audio_path}")
    
    # Load snore model
    try:
        snore_detector = SnoreDetector('models/snore_cnn.pt')
    except Exception as e:
        print(f"❌ Could not load snore model: {e}")
        return
        
    # Load audio
    try:
        import librosa
        audio, sr = librosa.load(audio_path, sr=16000)
        
        # Take first 1 second
        if len(audio) > 16000:
            audio = audio[:16000]
            
        snore_prob = snore_detector.predict(audio)
        
        # Display result
        if snore_prob > 0.5:
            print(f"🔊 SNORING DETECTED! Probability: {snore_prob:.1%}")
        else:
            print(f"🔇 No snoring detected. Probability: {snore_prob:.1%}")
            
    except Exception as e:
        print(f"❌ Error testing audio: {e}")

def test_snore_mic():
    """Test snore detection with microphone"""
    print("Testing snore detection with microphone...")
    print("Speak or make noise for 3 seconds...")
    
    # Load snore model
    try:
        snore_detector = SnoreDetector('models/snore_cnn.pt')
    except Exception as e:
        print(f"❌ Could not load snore model: {e}")
        return
        
    try:
        import sounddevice as sd
        
        # Record 3 seconds of audio
        sample_rate = 16000
        duration = 3
        
        audio_data = sd.rec(int(duration * sample_rate), 
                          samplerate=sample_rate, 
                          channels=1, 
                          dtype='float64')
        sd.wait()  # Wait until recording is finished
        
        # Convert to 1D array
        audio_1d = audio_data.flatten()
        
        # Detect snore
        snore_prob = snore_detector.predict(audio_1d)
        
        # Display result
        if snore_prob > 0.5:
            print(f"🔊 SNORING DETECTED! Probability: {snore_prob:.1%}")
        else:
            print(f"🔇 No snoring detected. Probability: {snore_prob:.1%}")
            
    except Exception as e:
        print(f"❌ Error in microphone test: {e}")
        print("💡 Make sure you have a microphone connected")

def main():
    parser = argparse.ArgumentParser(description="Quick SleepMonitor Model Testing")
    parser.add_argument("--posture-image", help="Test posture detection on image file")
    parser.add_argument("--posture-camera", action="store_true", help="Test posture detection with camera")
    parser.add_argument("--snore-audio", help="Test snore detection on audio file")
    parser.add_argument("--snore-mic", action="store_true", help="Test snore detection with microphone")
    
    args = parser.parse_args()
    
    if args.posture_image:
        test_posture_image(args.posture_image)
    elif args.posture_camera:
        test_posture_camera()
    elif args.snore_audio:
        test_snore_audio(args.snore_audio)
    elif args.snore_mic:
        test_snore_mic()
    else:
        print("SleepMonitor Quick Test")
        print("======================")
        print()
        print("Usage examples:")
        print("  python quick_test.py --posture-image image.jpg")
        print("  python quick_test.py --posture-camera")
        print("  python quick_test.py --snore-audio audio.wav")
        print("  python quick_test.py --snore-mic")
        print()
        print("Or run the GUI version:")
        print("  python simple_test_gui.py")

if __name__ == "__main__":
    main()
