#!/usr/bin/env python3
"""
SleepMonitor Model Testing GUI
Real-time testing interface for both posture and snore detection models
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
import threading
import time
import json
import os
import sys
from PIL import Image, ImageTk
import sounddevice as sd
import soundfile as sf
import queue

# Add the current directory to path for imports
sys.path.append(os.path.dirname(__file__))

from snore_infer import SnoreDetector

class SleepMonitorTestGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("SleepMonitor Model Testing Interface")
        self.root.geometry("1200x800")
        
        # Model instances
        self.snore_detector = None
        self.posture_model = None
        self.class_names = ["supine", "left", "right"]
        
        # Camera and audio
        self.camera = None
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.is_camera_running = False
        
        # Results
        self.current_posture = "Unknown"
        self.current_confidence = 0.0
        self.current_snore_prob = 0.0
        self.timeline = []
        
        self.setup_ui()
        self.load_models()
        
    def setup_ui(self):
        """Setup the user interface"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="SleepMonitor Model Testing Interface", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Left panel - Controls
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Model status
        ttk.Label(control_frame, text="Model Status:", font=("Arial", 12, "bold")).grid(row=0, column=0, sticky=tk.W, pady=(0, 10))
        
        self.snore_status = ttk.Label(control_frame, text="Snore Model: Loading...", foreground="orange")
        self.snore_status.grid(row=1, column=0, sticky=tk.W, pady=(0, 5))
        
        self.posture_status = ttk.Label(control_frame, text="Posture Model: Loading...", foreground="orange")
        self.posture_status.grid(row=2, column=0, sticky=tk.W, pady=(0, 10))
        
        # Camera controls
        ttk.Label(control_frame, text="Camera Controls:", font=("Arial", 12, "bold")).grid(row=3, column=0, sticky=tk.W, pady=(0, 10))
        
        self.camera_btn = ttk.Button(control_frame, text="Start Camera", command=self.toggle_camera)
        self.camera_btn.grid(row=4, column=0, sticky=(tk.W, tk.E), pady=(0, 5))
        
        # Audio controls
        ttk.Label(control_frame, text="Audio Controls:", font=("Arial", 12, "bold")).grid(row=5, column=0, sticky=tk.W, pady=(20, 10))
        
        self.audio_btn = ttk.Button(control_frame, text="Start Audio Recording", command=self.toggle_audio)
        self.audio_btn.grid(row=6, column=0, sticky=(tk.W, tk.E), pady=(0, 5))
        
        # Test file buttons
        ttk.Label(control_frame, text="Test Files:", font=("Arial", 12, "bold")).grid(row=7, column=0, sticky=tk.W, pady=(20, 10))
        
        ttk.Button(control_frame, text="Test Image", command=self.test_image).grid(row=8, column=0, sticky=(tk.W, tk.E), pady=(0, 5))
        ttk.Button(control_frame, text="Test Audio", command=self.test_audio).grid(row=9, column=0, sticky=(tk.W, tk.E), pady=(0, 5))
        
        # Results display
        ttk.Label(control_frame, text="Current Results:", font=("Arial", 12, "bold")).grid(row=10, column=0, sticky=tk.W, pady=(20, 10))
        
        self.posture_result = ttk.Label(control_frame, text="Posture: Unknown", font=("Arial", 10))
        self.posture_result.grid(row=11, column=0, sticky=tk.W, pady=(0, 5))
        
        self.confidence_result = ttk.Label(control_frame, text="Confidence: 0.0%", font=("Arial", 10))
        self.confidence_result.grid(row=12, column=0, sticky=tk.W, pady=(0, 5))
        
        self.snore_result = ttk.Label(control_frame, text="Snore Probability: 0.0%", font=("Arial", 10))
        self.snore_result.grid(row=13, column=0, sticky=tk.W, pady=(0, 5))
        
        # Timeline
        ttk.Label(control_frame, text="Timeline:", font=("Arial", 12, "bold")).grid(row=14, column=0, sticky=tk.W, pady=(20, 10))
        
        self.timeline_text = tk.Text(control_frame, height=8, width=30)
        self.timeline_text.grid(row=15, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # Scrollbar for timeline
        timeline_scroll = ttk.Scrollbar(control_frame, orient="vertical", command=self.timeline_text.yview)
        timeline_scroll.grid(row=15, column=1, sticky=(tk.N, tk.S))
        self.timeline_text.configure(yscrollcommand=timeline_scroll.set)
        
        # Clear timeline button
        ttk.Button(control_frame, text="Clear Timeline", command=self.clear_timeline).grid(row=16, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Right panel - Camera view
        camera_frame = ttk.LabelFrame(main_frame, text="Camera View", padding="10")
        camera_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.camera_label = ttk.Label(camera_frame, text="Camera not started", 
                                     background="black", foreground="white")
        self.camera_label.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure camera frame grid
        camera_frame.columnconfigure(0, weight=1)
        camera_frame.rowconfigure(0, weight=1)
        
        # Bottom panel - Logs
        log_frame = ttk.LabelFrame(main_frame, text="System Logs", padding="10")
        log_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        self.log_text = tk.Text(log_frame, height=6, width=100)
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        log_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.log_text.configure(yscrollcommand=log_scroll.set)
        
        log_frame.columnconfigure(0, weight=1)
        
    def log(self, message):
        """Add message to log"""
        timestamp = time.strftime("%H:%M:%S")
        log_message = f"[{timestamp}] {message}\n"
        self.log_text.insert(tk.END, log_message)
        self.log_text.see(tk.END)
        self.root.update_idletasks()
        
    def load_models(self):
        """Load both models"""
        def load_models_thread():
            try:
                # Load snore model
                self.log("Loading snore detection model...")
                self.snore_detector = SnoreDetector('models/snore_cnn.pt')
                self.snore_status.config(text="Snore Model: ✅ Loaded", foreground="green")
                self.log("Snore model loaded successfully")
                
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
                self.log("Posture model loaded successfully")
                self.log("All models loaded successfully!")
                
            except Exception as e:
                self.log(f"Error loading models: {str(e)}")
                self.snore_status.config(text="Snore Model: ❌ Error", foreground="red")
                self.posture_status.config(text="Posture Model: ❌ Error", foreground="red")
        
        threading.Thread(target=load_models_thread, daemon=True).start()
        
    def toggle_camera(self):
        """Toggle camera on/off"""
        if not self.is_camera_running:
            self.start_camera()
        else:
            self.stop_camera()
            
    def start_camera(self):
        """Start camera"""
        try:
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                messagebox.showerror("Error", "Could not open camera")
                return
                
            self.is_camera_running = True
            self.camera_btn.config(text="Stop Camera")
            self.log("Camera started")
            
            # Start camera thread
            threading.Thread(target=self.camera_loop, daemon=True).start()
            
        except Exception as e:
            self.log(f"Error starting camera: {str(e)}")
            messagebox.showerror("Error", f"Could not start camera: {str(e)}")
            
    def stop_camera(self):
        """Stop camera"""
        self.is_camera_running = False
        if self.camera:
            self.camera.release()
        self.camera_btn.config(text="Start Camera")
        self.camera_label.config(image="", text="Camera stopped")
        self.log("Camera stopped")
        
    def camera_loop(self):
        """Camera processing loop"""
        frame_count = 0
        
        while self.is_camera_running:
            ret, frame = self.camera.read()
            if not ret:
                break
                
            frame_count += 1
            
            # Process every 30th frame (1 FPS for posture detection)
            if frame_count % 30 == 0 and self.posture_model:
                try:
                    # Detect posture
                    posture, confidence = self.detect_posture(frame)
                    self.current_posture = posture
                    self.current_confidence = confidence
                    
                    # Update UI
                    self.root.after(0, self.update_posture_results)
                    
                    # Add to timeline
                    if posture and confidence > 0.3:
                        self.add_to_timeline("posture", {"posture": posture, "confidence": confidence})
                        
                except Exception as e:
                    self.log(f"Error in posture detection: {str(e)}")
            
            # Display frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            frame_pil = frame_pil.resize((640, 480), Image.Resampling.LANCZOS)
            frame_tk = ImageTk.PhotoImage(frame_pil)
            
            self.root.after(0, lambda: self.camera_label.config(image=frame_tk, text=""))
            self.root.after(0, lambda: setattr(self, 'current_frame', frame_tk))
            
            time.sleep(0.033)  # ~30 FPS
            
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
            
    def toggle_audio(self):
        """Toggle audio recording"""
        if not self.is_recording:
            self.start_audio_recording()
        else:
            self.stop_audio_recording()
            
    def start_audio_recording(self):
        """Start audio recording"""
        try:
            self.is_recording = True
            self.audio_btn.config(text="Stop Audio Recording")
            self.log("Audio recording started")
            
            # Start audio thread
            threading.Thread(target=self.audio_loop, daemon=True).start()
            
        except Exception as e:
            self.log(f"Error starting audio: {str(e)}")
            messagebox.showerror("Error", f"Could not start audio: {str(e)}")
            
    def stop_audio_recording(self):
        """Stop audio recording"""
        self.is_recording = False
        self.audio_btn.config(text="Start Audio Recording")
        self.log("Audio recording stopped")
        
    def audio_loop(self):
        """Audio processing loop"""
        sample_rate = 16000
        chunk_size = sample_rate  # 1 second chunks
        
        def audio_callback(indata, frames, time, status):
            if status:
                self.log(f"Audio status: {status}")
            self.audio_queue.put(indata.copy())
        
        try:
            with sd.InputStream(samplerate=sample_rate, channels=1, 
                              blocksize=chunk_size, callback=audio_callback):
                while self.is_recording:
                    if not self.audio_queue.empty():
                        audio_data = self.audio_queue.get()
                        
                        if self.snore_detector:
                            try:
                                # Convert to 1D array
                                audio_1d = audio_data.flatten()
                                
                                # Detect snore
                                snore_prob = self.snore_detector.predict(audio_1d)
                                self.current_snore_prob = snore_prob
                                
                                # Update UI
                                self.root.after(0, self.update_snore_results)
                                
                                # Add to timeline if significant
                                if snore_prob > 0.5:
                                    self.add_to_timeline("snore", {"probability": snore_prob})
                                    
                            except Exception as e:
                                self.log(f"Error in snore detection: {str(e)}")
                                
                    time.sleep(0.1)
                    
        except Exception as e:
            self.log(f"Error in audio loop: {str(e)}")
            
    def update_posture_results(self):
        """Update posture results in UI"""
        self.posture_result.config(text=f"Posture: {self.current_posture}")
        self.confidence_result.config(text=f"Confidence: {self.current_confidence:.1%}")
        
    def update_snore_results(self):
        """Update snore results in UI"""
        self.snore_result.config(text=f"Snore Probability: {self.current_snore_prob:.1%}")
        
    def add_to_timeline(self, event_type, data):
        """Add event to timeline"""
        timestamp = time.time()
        event = {
            "timestamp": timestamp,
            "type": event_type,
            "data": data
        }
        self.timeline.append(event)
        
        # Update timeline display
        time_str = time.strftime("%H:%M:%S", time.localtime(timestamp))
        if event_type == "posture":
            timeline_text = f"{time_str} - {data['posture']} ({data['confidence']:.1%})\n"
        else:
            timeline_text = f"{time_str} - Snore ({data['probability']:.1%})\n"
            
        self.timeline_text.insert(tk.END, timeline_text)
        self.timeline_text.see(tk.END)
        
    def clear_timeline(self):
        """Clear timeline"""
        self.timeline.clear()
        self.timeline_text.delete(1.0, tk.END)
        self.log("Timeline cleared")
        
    def test_image(self):
        """Test with image file"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if file_path:
            try:
                # Load and process image
                frame = cv2.imread(file_path)
                if frame is None:
                    messagebox.showerror("Error", "Could not load image")
                    return
                    
                posture, confidence = self.detect_posture(frame)
                
                # Display result
                result_text = f"Image: {os.path.basename(file_path)}\n"
                result_text += f"Detected Posture: {posture}\n"
                result_text += f"Confidence: {confidence:.1%}"
                
                messagebox.showinfo("Posture Detection Result", result_text)
                self.log(f"Tested image: {posture} ({confidence:.1%})")
                
            except Exception as e:
                self.log(f"Error testing image: {str(e)}")
                messagebox.showerror("Error", f"Error processing image: {str(e)}")
                
    def test_audio(self):
        """Test with audio file"""
        file_path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio files", "*.wav *.mp3 *.flac")]
        )
        
        if file_path:
            try:
                import librosa
                
                # Load audio
                audio, sr = librosa.load(file_path, sr=16000)
                
                # Take first 1 second
                if len(audio) > 16000:
                    audio = audio[:16000]
                    
                snore_prob = self.snore_detector.predict(audio)
                
                # Display result
                result_text = f"Audio: {os.path.basename(file_path)}\n"
                result_text += f"Snore Probability: {snore_prob:.1%}"
                
                messagebox.showinfo("Snore Detection Result", result_text)
                self.log(f"Tested audio: {snore_prob:.1%} snore probability")
                
            except Exception as e:
                self.log(f"Error testing audio: {str(e)}")
                messagebox.showerror("Error", f"Error processing audio: {str(e)}")

def main():
    root = tk.Tk()
    app = SleepMonitorTestGUI(root)
    
    # Handle window closing
    def on_closing():
        app.stop_camera()
        app.stop_audio_recording()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()
