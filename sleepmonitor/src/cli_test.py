#!/usr/bin/env python3
"""
Command-Line SleepMonitor Model Testing Interface
No GUI dependencies required
"""

import os
import sys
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

def test_posture_image(image_path):
    """Test posture detection on image"""
    print(f"🖼️  Testing posture detection on: {image_path}")
    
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
    print("📷 Testing posture detection with camera...")
    print("Press 'q' to quit, 's' to save result, SPACE to capture")
    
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
        
        cv2.imshow("Posture Detection - Press 'q' to quit, 's' to save, SPACE to capture", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and last_result:
            print(f"💾 Saved result: {last_result}")
        elif key == ord(' '):  # Space bar
            if last_result:
                print(f"📸 Captured: {last_result}")
            else:
                print("📸 No posture detected in current frame")
            
    cap.release()
    cv2.destroyAllWindows()
    print("📹 Camera test completed")

def test_snore_audio(audio_path):
    """Test snore detection on audio file"""
    print(f"🔊 Testing snore detection on: {audio_path}")
    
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
    print("🎤 Testing snore detection with microphone...")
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
        
        print("🔴 Recording...")
        audio_data = sd.rec(int(duration * sample_rate), 
                          samplerate=sample_rate, 
                          channels=1, 
                          dtype='float64')
        sd.wait()  # Wait until recording is finished
        print("⏹️  Recording finished")
        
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

def interactive_menu():
    """Interactive menu for testing"""
    while True:
        print("\n" + "="*50)
        print("🛏️  SleepMonitor Model Testing Interface")
        print("="*50)
        print("1. Test Posture Detection (Image File)")
        print("2. Test Posture Detection (Camera)")
        print("3. Test Snore Detection (Audio File)")
        print("4. Test Snore Detection (Microphone)")
        print("5. Test Both Models (Quick Test)")
        print("6. Exit")
        print("="*50)
        
        choice = input("Enter your choice (1-6): ").strip()
        
        if choice == '1':
            image_path = input("Enter path to image file: ").strip()
            if os.path.exists(image_path):
                test_posture_image(image_path)
            else:
                print("❌ File not found")
                
        elif choice == '2':
            test_posture_camera()
            
        elif choice == '3':
            audio_path = input("Enter path to audio file: ").strip()
            if os.path.exists(audio_path):
                test_snore_audio(audio_path)
            else:
                print("❌ File not found")
                
        elif choice == '4':
            test_snore_mic()
            
        elif choice == '5':
            print("🚀 Running quick test...")
            # Test with sample data
            print("\n📊 Testing posture detection with synthetic data...")
            # Create a simple test image
            test_img = np.ones((480, 640, 3), dtype=np.uint8) * 128
            cv2.putText(test_img, "Test Image", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
            cv2.imwrite("test_image.jpg", test_img)
            test_posture_image("test_image.jpg")
            os.remove("test_image.jpg")
            
            print("\n🔊 Testing snore detection with synthetic data...")
            # Create a simple test audio
            test_audio = np.random.randn(16000) * 0.1
            snore_detector = SnoreDetector('models/snore_cnn.pt')
            snore_prob = snore_detector.predict(test_audio)
            print(f"Test audio snore probability: {snore_prob:.1%}")
            
        elif choice == '6':
            print("👋 Goodbye!")
            break
            
        else:
            print("❌ Invalid choice. Please enter 1-6.")

def main():
    parser = argparse.ArgumentParser(description="SleepMonitor Model Testing CLI")
    parser.add_argument("--posture-image", help="Test posture detection on image file")
    parser.add_argument("--posture-camera", action="store_true", help="Test posture detection with camera")
    parser.add_argument("--snore-audio", help="Test snore detection on audio file")
    parser.add_argument("--snore-mic", action="store_true", help="Test snore detection with microphone")
    parser.add_argument("--interactive", action="store_true", help="Run interactive menu")
    
    args = parser.parse_args()
    
    if args.interactive or (not args.posture_image and not args.posture_camera and 
                          not args.snore_audio and not args.snore_mic):
        interactive_menu()
    else:
        if args.posture_image:
            test_posture_image(args.posture_image)
        if args.posture_camera:
            test_posture_camera()
        if args.snore_audio:
            test_snore_audio(args.snore_audio)
        if args.snore_mic:
            test_snore_mic()

if __name__ == "__main__":
    main()
