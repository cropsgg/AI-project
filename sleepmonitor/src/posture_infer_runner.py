# src/posture_infer_runner.py
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'third_party', 'Sitting-Posture-Detection-YOLOv5'))

import cv2
import numpy as np
from app_models.load_model import LoadModel
from app_models.model import Model
import time
import json

class SleepPostureDetector:
    def __init__(self, model_path="models/yolov5s_sleep.pt"):
        self.model_path = model_path
        self.class_names = ["supine", "left", "right"]
        self.load_model()
        
    def load_model(self):
        """Load the YOLOv5 model"""
        try:
            self.model_loader = LoadModel()
            self.model = self.model_loader.load_model(self.model_path)
            print(f"Model loaded from {self.model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
    
    def predict_frame(self, frame):
        """Predict posture from a single frame"""
        if self.model is None:
            return None, 0.0
            
        try:
            # Run inference
            results = self.model(frame)
            
            # Parse results
            for result in results:
                boxes = result.boxes
                if boxes is not None and len(boxes) > 0:
                    # Get the first detection
                    box = boxes[0]
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    
                    if cls < len(self.class_names):
                        return self.class_names[cls], conf
            
            return None, 0.0
        except Exception as e:
            print(f"Error in prediction: {e}")
            return None, 0.0
    
    def run_on_video(self, video_source=0, duration=30):
        """Run posture detection on video source"""
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print("Error: Could not open video source")
            return
        
        # Set resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        timeline = []
        start_time = time.time()
        
        print(f"Starting posture detection for {duration} seconds...")
        print("Press 'q' to quit early")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            current_time = time.time() - start_time
            if current_time > duration:
                break
            
            # Predict posture
            posture, confidence = self.predict_frame(frame)
            
            # Add to timeline
            timeline.append({
                "timestamp": current_time,
                "posture": posture,
                "confidence": confidence
            })
            
            # Display result
            if posture:
                cv2.putText(frame, f"{posture}: {confidence:.2f}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "No detection", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow('Sleep Posture Detection', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Save timeline
        with open("posture_timeline.json", "w") as f:
            json.dump(timeline, f, indent=2)
        
        print(f"Timeline saved to posture_timeline.json")
        return timeline

if __name__ == "__main__":
    detector = SleepPostureDetector()
    timeline = detector.run_on_video(duration=10)  # Run for 10 seconds
