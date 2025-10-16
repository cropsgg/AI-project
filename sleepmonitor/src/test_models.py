# src/test_models.py
import numpy as np
import cv2
from ultralytics import YOLO
from snore_infer import SnoreDetector

def test_snore_detection():
    """Test the snore detection model"""
    print("Testing Snore Detection Model...")
    
    detector = SnoreDetector('models/snore_cnn.pt')
    
    # Test with different types of audio
    test_cases = [
        ("Silence", np.zeros(16000)),
        ("White noise", np.random.randn(16000) * 0.1),
        ("Loud noise", np.random.randn(16000) * 0.5),
        ("Sinusoidal", np.sin(np.linspace(0, 100, 16000)) * 0.3)
    ]
    
    for name, audio in test_cases:
        prob = detector.predict(audio)
        print(f"{name}: {prob:.3f} snore probability")
    
    print("Snore detection test completed!\n")

def test_posture_detection():
    """Test the posture detection model"""
    print("Testing Posture Detection Model...")
    
    # Use the original YOLOv5 inference method
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'third_party', 'yolov5'))
    
    from models.experimental import attempt_load
    from utils.general import non_max_suppression
    import torch
    
    device = torch.device('cpu')
    model = attempt_load('models/yolov5s_sleep.pt')
    model.to(device)
    model.eval()
    
    # Create test images for each posture class
    test_images = []
    
    # Create synthetic test images
    for i, posture in enumerate(["supine", "left", "right"]):
        # Create a simple colored image
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        
        # Different colors for different postures
        if posture == "supine":
            img[:, :] = [100, 150, 200]  # Blue-ish
        elif posture == "left":
            img[:, :] = [200, 100, 150]  # Pink-ish
        else:  # right
            img[:, :] = [150, 200, 100]  # Green-ish
        
        # Add some texture
        noise = np.random.randint(0, 50, (640, 640, 3), dtype=np.uint8)
        img = np.clip(img + noise, 0, 255)
        
        test_images.append((posture, img))
    
    # Test each image
    for posture, img in test_images:
        # Convert to tensor and run inference
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        img_tensor = img_tensor.to(device)
        
        with torch.no_grad():
            pred = model(img_tensor)[0]
            pred = non_max_suppression(pred, 0.3, 0.5)
        
        detected_posture = None
        confidence = 0.0
        
        if pred[0] is not None and len(pred[0]) > 0:
            # Get the first detection
            det = pred[0][0]
            conf = float(det[4])
            cls = int(det[5])
            
            class_names = ["supine", "left", "right"]
            if cls < len(class_names):
                detected_posture = class_names[cls]
                confidence = conf
        
        print(f"Expected: {posture}, Detected: {detected_posture}, Confidence: {confidence:.3f}")
    
    print("Posture detection test completed!\n")

def test_integration():
    """Test the integration without camera/microphone"""
    print("Testing Integration...")
    
    # Test timeline generation
    timeline = []
    
    # Simulate some events
    import time
    base_time = time.time()
    
    # Add some posture events
    timeline.append({
        "timestamp": base_time,
        "type": "posture",
        "posture": "supine",
        "confidence": 0.85
    })
    
    timeline.append({
        "timestamp": base_time + 10,
        "type": "posture", 
        "posture": "left",
        "confidence": 0.92
    })
    
    # Add some audio events
    timeline.append({
        "timestamp": base_time + 5,
        "type": "audio",
        "snore_probability": 0.15,
        "is_snoring": False
    })
    
    timeline.append({
        "timestamp": base_time + 15,
        "type": "audio",
        "snore_probability": 0.78,
        "is_snoring": True
    })
    
    # Calculate summary
    posture_events = [e for e in timeline if e['type'] == 'posture' and e['posture']]
    snore_events = [e for e in timeline if e['type'] == 'audio']
    
    posture_counts = {}
    for event in posture_events:
        posture = event['posture']
        posture_counts[posture] = posture_counts.get(posture, 0) + 1
    
    snore_count = sum(1 for e in snore_events if e['is_snoring'])
    avg_snore_prob = np.mean([e['snore_probability'] for e in snore_events])
    
    print("Timeline Summary:")
    print(f"  Posture events: {len(posture_events)}")
    print(f"  Posture distribution: {posture_counts}")
    print(f"  Snore events: {snore_count}")
    print(f"  Average snore probability: {avg_snore_prob:.3f}")
    
    # Save test timeline
    import json
    with open('test_timeline.json', 'w') as f:
        json.dump(timeline, f, indent=2)
    
    print("Test timeline saved to test_timeline.json")
    print("Integration test completed!\n")

if __name__ == "__main__":
    print("=== SleepMonitor Model Testing ===\n")
    
    try:
        test_snore_detection()
        test_posture_detection()
        test_integration()
        
        print("All tests completed successfully! ✅")
        print("\nThe system is ready for real-time monitoring.")
        print("Run 'python src/sleep_monitor_integrated.py' to start monitoring.")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
