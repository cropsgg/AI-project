#!/usr/bin/env python3
"""
Simple SleepMonitor Model Testing GUI
Easy-to-use interface for testing both models
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
import threading
import time
import os
import sys
from PIL import Image, ImageTk
import librosa

# Add the current directory to path for imports
sys.path.append(os.path.dirname(__file__))

from snore_infer import SnoreDetector

class SimpleTestGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("SleepMonitor Model Tester")
        self.root.geometry("800x600")
        
        # Model instances
        self.snore_detector = None
        self.posture_model = None
        self.class_names = ["supine", "left", "right"]
        
        self.setup_ui()
        self.load_models()
        
    def setup_ui(self):
        """Setup the user interface"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(main_frame, text="SleepMonitor Model Tester", 
                               font=("Arial", 18, "bold"))
        title_label.pack(pady=(0, 20))
        
        # Model status frame
        status_frame = ttk.LabelFrame(main_frame, text="Model Status", padding="10")
        status_frame.pack(fill=tk.X, pady=(0, 20))
        
        self.snore_status = ttk.Label(status_frame, text="Snore Model: Loading...", foreground="orange")
        self.snore_status.pack(anchor=tk.W, pady=2)
        
        self.posture_status = ttk.Label(status_frame, text="Posture Model: Loading...", foreground="orange")
        self.posture_status.pack(anchor=tk.W, pady=2)
        
        # Test buttons frame
        test_frame = ttk.LabelFrame(main_frame, text="Test Models", padding="10")
        test_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Posture testing
        posture_frame = ttk.Frame(test_frame)
        posture_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(posture_frame, text="Posture Detection:", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        
        posture_btn_frame = ttk.Frame(posture_frame)
        posture_btn_frame.pack(fill=tk.X, pady=(5, 0))
        
        ttk.Button(posture_btn_frame, text="Test Image File", 
                  command=self.test_posture_image).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(posture_btn_frame, text="Test Camera", 
                  command=self.test_posture_camera).pack(side=tk.LEFT)
        
        # Snore testing
        snore_frame = ttk.Frame(test_frame)
        snore_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(snore_frame, text="Snore Detection:", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        
        snore_btn_frame = ttk.Frame(snore_frame)
        snore_btn_frame.pack(fill=tk.X, pady=(5, 0))
        
        ttk.Button(snore_btn_frame, text="Test Audio File", 
                  command=self.test_snore_audio).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(snore_btn_frame, text="Test Microphone", 
                  command=self.test_snore_mic).pack(side=tk.LEFT)
        
        # Results frame
        results_frame = ttk.LabelFrame(main_frame, text="Test Results", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        self.results_text = tk.Text(results_frame, height=15, width=70)
        self.results_text.pack(fill=tk.BOTH, expand=True)
        
        # Scrollbar for results
        results_scroll = ttk.Scrollbar(results_frame, orient="vertical", command=self.results_text.yview)
        results_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.configure(yscrollcommand=results_scroll.set)
        
        # Clear button
        ttk.Button(main_frame, text="Clear Results", 
                  command=self.clear_results).pack(pady=(10, 0))
        
    def log(self, message):
        """Add message to results"""
        timestamp = time.strftime("%H:%M:%S")
        log_message = f"[{timestamp}] {message}\n"
        self.results_text.insert(tk.END, log_message)
        self.results_text.see(tk.END)
        self.root.update_idletasks()
        
    def load_models(self):
        """Load both models"""
        def load_models_thread():
            try:
                # Load snore model
                self.log("Loading snore detection model...")
                self.snore_detector = SnoreDetector('models/snore_cnn.pt')
                self.snore_status.config(text="Snore Model: ✅ Loaded", foreground="green")
                self.log("✅ Snore model loaded successfully")
                
                # Load posture model
                self.log("Loading posture detection model...")
                import sys
                sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'third_party', 'yolov5'))
                
                import torch
                from models.experimental import attempt_load
                from utils.general import non_max_suppression
                
                self.device = torch.device('cpu')
                self.posture_model = attempt_load('models/yolov5s_sleep.pt')
                self.posture_model.to(self.device)
                self.posture_model.eval()
                self.non_max_suppression = non_max_suppression
                
                self.posture_status.config(text="Posture Model: ✅ Loaded", foreground="green")
                self.log("✅ Posture model loaded successfully")
                self.log("🎉 All models loaded successfully! Ready for testing.")
                
            except Exception as e:
                self.log(f"❌ Error loading models: {str(e)}")
                self.snore_status.config(text="Snore Model: ❌ Error", foreground="red")
                self.posture_status.config(text="Posture Model: ❌ Error", foreground="red")
        
        threading.Thread(target=load_models_thread, daemon=True).start()
        
    def test_posture_image(self):
        """Test posture detection with image file"""
        if not self.posture_model:
            messagebox.showerror("Error", "Posture model not loaded yet")
            return
            
        file_path = filedialog.askopenfilename(
            title="Select Image for Posture Detection",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if file_path:
            try:
                self.log(f"Testing posture detection on: {os.path.basename(file_path)}")
                
                # Load and process image
                frame = cv2.imread(file_path)
                if frame is None:
                    self.log("❌ Could not load image")
                    return
                    
                posture, confidence = self.detect_posture(frame)
                
                # Display result
                if posture:
                    result = f"✅ Detected: {posture} (Confidence: {confidence:.1%})"
                else:
                    result = f"❌ No posture detected (Confidence: {confidence:.1%})"
                    
                self.log(result)
                
            except Exception as e:
                self.log(f"❌ Error testing image: {str(e)}")
                
    def test_posture_camera(self):
        """Test posture detection with camera"""
        if not self.posture_model:
            messagebox.showerror("Error", "Posture model not loaded yet")
            return
            
        try:
            self.log("Starting camera for posture detection...")
            
            # Open camera
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                self.log("❌ Could not open camera")
                return
                
            self.log("📹 Camera opened. Press 'q' to quit, 's' to save result")
            
            # Create camera window
            cv2.namedWindow("Posture Detection - Press 'q' to quit, 's' to save", cv2.WINDOW_NORMAL)
            
            frame_count = 0
            last_result = None
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_count += 1
                
                # Process every 30th frame (1 FPS)
                if frame_count % 30 == 0:
                    posture, confidence = self.detect_posture(frame)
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
                    self.log(f"💾 Saved result: {last_result}")
                    
            cap.release()
            cv2.destroyAllWindows()
            self.log("📹 Camera test completed")
            
        except Exception as e:
            self.log(f"❌ Error in camera test: {str(e)}")
            
    def test_snore_audio(self):
        """Test snore detection with audio file"""
        if not self.snore_detector:
            messagebox.showerror("Error", "Snore model not loaded yet")
            return
            
        file_path = filedialog.askopenfilename(
            title="Select Audio File for Snore Detection",
            filetypes=[("Audio files", "*.wav *.mp3 *.flac")]
        )
        
        if file_path:
            try:
                self.log(f"Testing snore detection on: {os.path.basename(file_path)}")
                
                # Load audio
                audio, sr = librosa.load(file_path, sr=16000)
                
                # Take first 1 second
                if len(audio) > 16000:
                    audio = audio[:16000]
                    
                snore_prob = self.snore_detector.predict(audio)
                
                # Display result
                if snore_prob > 0.5:
                    result = f"🔊 SNORING DETECTED! Probability: {snore_prob:.1%}"
                else:
                    result = f"🔇 No snoring detected. Probability: {snore_prob:.1%}"
                    
                self.log(result)
                
            except Exception as e:
                self.log(f"❌ Error testing audio: {str(e)}")
                
    def test_snore_mic(self):
        """Test snore detection with microphone"""
        if not self.snore_detector:
            messagebox.showerror("Error", "Snore model not loaded yet")
            return
            
        try:
            import sounddevice as sd
            
            self.log("🎤 Starting microphone test...")
            self.log("Speak or make noise for 3 seconds...")
            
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
            snore_prob = self.snore_detector.predict(audio_1d)
            
            # Display result
            if snore_prob > 0.5:
                result = f"🔊 SNORING DETECTED! Probability: {snore_prob:.1%}"
            else:
                result = f"🔇 No snoring detected. Probability: {snore_prob:.1%}"
                
            self.log(result)
            self.log("🎤 Microphone test completed")
            
        except Exception as e:
            self.log(f"❌ Error in microphone test: {str(e)}")
            self.log("💡 Make sure you have a microphone connected")
            
    def detect_posture(self, frame):
        """Detect posture in frame"""
        if not self.posture_model:
            return None, 0.0
            
        try:
            import torch
            
            # Resize frame
            frame_resized = cv2.resize(frame, (640, 640))
            
            # Convert to tensor
            img_tensor = torch.from_numpy(frame_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            img_tensor = img_tensor.to(self.device)
            
            with torch.no_grad():
                pred = self.posture_model(img_tensor)[0]
                pred = self.non_max_suppression(pred, 0.3, 0.5)
            
            if pred[0] is not None and len(pred[0]) > 0:
                det = pred[0][0]
                conf = float(det[4])
                cls = int(det[5])
                
                if cls < len(self.class_names) and conf > 0.3:
                    return self.class_names[cls], conf
                    
            return None, 0.0
            
        except Exception as e:
            self.log(f"Error in posture detection: {str(e)}")
            return None, 0.0
            
    def clear_results(self):
        """Clear results text"""
        self.results_text.delete(1.0, tk.END)
        self.log("Results cleared")

def main():
    root = tk.Tk()
    app = SimpleTestGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
