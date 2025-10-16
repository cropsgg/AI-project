# src/sleep_monitor_integrated.py
import cv2
import numpy as np
import time
import json
import threading
import queue
import pyaudio
import librosa
from datetime import datetime
import os
import sys

# Add the third-party YOLOv5 path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'third_party', 'yolov5'))

# Use original YOLOv5 instead of ultralytics
import torch
from snore_infer import SnoreDetector

class SleepMonitor:
    def __init__(self):
        # Load YOLOv5 model using original method
        from models.experimental import attempt_load
        from utils.general import non_max_suppression
        
        self.device = torch.device('cpu')
        self.posture_model = attempt_load('models/yolov5s_sleep.pt')
        self.posture_model.to(self.device)
        self.posture_model.eval()
        self.non_max_suppression = non_max_suppression
        
        self.snore_detector = SnoreDetector('models/snore_cnn.pt')
        
        # Audio settings
        self.sample_rate = 16000
        self.chunk_size = 1024
        self.audio_buffer = queue.Queue()
        
        # Video settings
        self.video_source = 0  # Webcam
        self.cap = None
        
        # Data collection
        self.timeline = []
        self.running = False
        
        # Posture classes
        self.class_names = ["supine", "left", "right"]
        
    def audio_callback(self, in_data, frame_count, time_info, status):
        """Audio callback for real-time processing"""
        self.audio_buffer.put(in_data)
        return (in_data, pyaudio.paContinue)
    
    def process_audio(self):
        """Process audio in real-time for snore detection"""
        audio_data = b''
        
        while self.running:
            try:
                # Collect 1 second of audio
                while len(audio_data) < self.sample_rate * 2:  # 2 bytes per sample (16-bit)
                    if not self.audio_buffer.empty():
                        chunk = self.audio_buffer.get_nowait()
                        audio_data += chunk
                    else:
                        time.sleep(0.01)
                
                # Convert to numpy array
                audio_array = np.frombuffer(audio_data[:self.sample_rate * 2], dtype=np.int16)
                audio_array = audio_array.astype(np.float32) / 32768.0  # Normalize to [-1, 1]
                
                # Detect snoring
                snore_prob = self.snore_detector.predict(audio_array)
                
                # Add to timeline
                self.timeline.append({
                    "timestamp": time.time(),
                    "type": "audio",
                    "snore_probability": snore_prob,
                    "is_snoring": snore_prob > 0.5
                })
                
                # Reset buffer
                audio_data = audio_data[self.sample_rate * 2:]
                
            except queue.Empty:
                time.sleep(0.01)
            except Exception as e:
                print(f"Audio processing error: {e}")
                time.sleep(0.1)
    
    def process_video(self):
        """Process video for posture detection"""
        self.cap = cv2.VideoCapture(self.video_source)
        
        if not self.cap.isOpened():
            print("Error: Could not open video source")
            return
        
        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        frame_count = 0
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Process every 30th frame (1 FPS for posture detection)
            if frame_count % 30 == 0:
                # Detect posture using original YOLOv5
                img_tensor = torch.from_numpy(frame).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                img_tensor = img_tensor.to(self.device)
                
                with torch.no_grad():
                    pred = self.posture_model(img_tensor)[0]
                    pred = self.non_max_suppression(pred, 0.3, 0.5)
                
                posture = None
                confidence = 0.0
                
                if pred[0] is not None and len(pred[0]) > 0:
                    # Get the first detection
                    det = pred[0][0]
                    conf = float(det[4])
                    cls = int(det[5])
                    
                    if cls < len(self.class_names) and conf > 0.3:  # Confidence threshold
                        posture = self.class_names[cls]
                        confidence = conf
                
                # Add to timeline
                self.timeline.append({
                    "timestamp": time.time(),
                    "type": "posture",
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
            
            cv2.imshow('Sleep Monitor', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break
            
            frame_count += 1
        
        self.cap.release()
        cv2.destroyAllWindows()
    
    def start_monitoring(self, duration=60):
        """Start the sleep monitoring system"""
        print(f"Starting sleep monitoring for {duration} seconds...")
        print("Press 'q' to quit early")
        
        self.running = True
        self.timeline = []
        
        # Initialize audio
        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size,
            stream_callback=self.audio_callback
        )
        
        # Start audio processing thread
        audio_thread = threading.Thread(target=self.process_audio)
        audio_thread.daemon = True
        audio_thread.start()
        
        # Start video processing
        start_time = time.time()
        self.process_video()
        
        # Stop audio
        stream.stop_stream()
        stream.close()
        p.terminate()
        
        # Save timeline
        self.save_timeline()
        
        print("Monitoring completed!")
    
    def save_timeline(self):
        """Save the monitoring timeline to JSON"""
        filename = f"sleep_timeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        # Sort timeline by timestamp
        self.timeline.sort(key=lambda x: x['timestamp'])
        
        # Calculate summary statistics
        summary = self.calculate_summary()
        
        output = {
            "summary": summary,
            "timeline": self.timeline
        }
        
        with open(filename, 'w') as f:
            json.dump(output, f, indent=2)
        
        print(f"Timeline saved to {filename}")
        return filename
    
    def calculate_summary(self):
        """Calculate summary statistics from the timeline"""
        posture_events = [e for e in self.timeline if e['type'] == 'posture' and e['posture']]
        snore_events = [e for e in self.timeline if e['type'] == 'audio']
        
        # Posture statistics
        posture_counts = {}
        for event in posture_events:
            posture = event['posture']
            posture_counts[posture] = posture_counts.get(posture, 0) + 1
        
        # Snore statistics
        snore_count = sum(1 for e in snore_events if e['is_snoring'])
        avg_snore_prob = np.mean([e['snore_probability'] for e in snore_events]) if snore_events else 0
        
        # Calculate restfulness score (0-100)
        # Higher score = more restful sleep
        # Factors: fewer posture changes, lower snore rate, more stable breathing
        
        posture_changes = len([i for i in range(1, len(posture_events)) 
                              if posture_events[i]['posture'] != posture_events[i-1]['posture']])
        
        snore_rate = snore_count / len(snore_events) if snore_events else 0
        
        # Simple restfulness calculation
        restfulness = max(0, 100 - (posture_changes * 10) - (snore_rate * 50))
        
        return {
            "total_duration_seconds": len(self.timeline) * 0.1 if self.timeline else 0,
            "posture_distribution": posture_counts,
            "posture_changes": posture_changes,
            "snore_events": snore_count,
            "snore_rate": snore_rate,
            "average_snore_probability": avg_snore_prob,
            "restfulness_score": restfulness
        }

def main():
    monitor = SleepMonitor()
    
    try:
        # Run for 30 seconds as a demo
        monitor.start_monitoring(duration=30)
    except KeyboardInterrupt:
        print("\nMonitoring stopped by user")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
