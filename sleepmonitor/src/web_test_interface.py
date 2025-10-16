#!/usr/bin/env python3
"""
Web-based SleepMonitor Model Testing Interface
No tkinter required - uses Flask web interface
"""

import os
import sys
import cv2
import numpy as np
import time
import base64
import io
from PIL import Image
import json
import threading
import queue

# Add the current directory to path for imports
sys.path.append(os.path.dirname(__file__))

from snore_infer import SnoreDetector

# Try to import Flask, install if not available
try:
    from flask import Flask, render_template, request, jsonify, send_file
except ImportError:
    print("Installing Flask...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "flask"])
    from flask import Flask, render_template, request, jsonify, send_file

app = Flask(__name__)

class ModelManager:
    def __init__(self):
        self.snore_detector = None
        self.posture_model = None
        self.device = None
        self.non_max_suppression = None
        self.class_names = ["supine", "left", "right"]
        self.load_models()
        
    def load_models(self):
        """Load both models"""
        try:
            # Load snore model
            print("Loading snore detection model...")
            self.snore_detector = SnoreDetector('models/snore_cnn.pt')
            print("✅ Snore model loaded successfully")
            
            # Load posture model
            print("Loading posture detection model...")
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
            
            print("✅ Posture model loaded successfully")
            print("🎉 All models loaded successfully!")
            
        except Exception as e:
            print(f"❌ Error loading models: {str(e)}")
            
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
            
            print(f"Posture input tensor shape: {img_tensor.shape}")
            
            with torch.no_grad():
                pred = self.posture_model(img_tensor)[0]
                print(f"Posture model raw prediction shape: {pred.shape}")
                
                # Apply NMS with lower thresholds for better detection
                pred = self.non_max_suppression(pred, 0.25, 0.45)
                print(f"NMS detections: {len(pred[0]) if pred[0] is not None else 0}")
            
            if pred[0] is not None and len(pred[0]) > 0:
                det = pred[0][0]
                conf = float(det[4])
                cls = int(det[5])
                
                print(f"Detection: class={cls}, confidence={conf:.3f}")
                
                if cls < len(self.class_names) and conf > 0.25:  # Lower threshold
                    return self.class_names[cls], conf
                    
            return None, 0.0
            
        except Exception as e:
            print(f"Error in posture detection: {e}")
            import traceback
            traceback.print_exc()
            return None, 0.0
            
    def detect_snore(self, audio_data):
        """Detect snore in audio"""
        if not self.snore_detector:
            return 0.0
            
        try:
            # Ensure audio is 1 second (16000 samples)
            if len(audio_data) > 16000:
                audio_data = audio_data[:16000]
            elif len(audio_data) < 16000:
                # Pad with zeros if too short
                audio_data = np.pad(audio_data, (0, 16000 - len(audio_data)), 'constant')
            
            # Ensure audio is float32 and normalized
            if audio_data.dtype != np.float32:
                audio_data = audio_data.astype(np.float32)
            
            # Normalize if needed
            if np.max(np.abs(audio_data)) > 1.0:
                audio_data = audio_data / np.max(np.abs(audio_data))
                
            return self.snore_detector.predict(audio_data)
            
        except Exception as e:
            print(f"Error in snore detection: {e}")
            return 0.0

# Global model manager
model_manager = ModelManager()

@app.route('/')
def index():
    """Main page"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>SleepMonitor Model Tester</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }
            .container { max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .header { text-align: center; color: #333; margin-bottom: 30px; }
            .section { margin: 20px 0; padding: 20px; border: 1px solid #ddd; border-radius: 5px; }
            .section h3 { color: #2c3e50; margin-top: 0; }
            .button { background: #3498db; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; margin: 5px; }
            .button:hover { background: #2980b9; }
            .button:disabled { background: #bdc3c7; cursor: not-allowed; }
            .result { background: #ecf0f1; padding: 15px; border-radius: 5px; margin: 10px 0; }
            .success { background: #d5f4e6; border-left: 4px solid #27ae60; }
            .error { background: #fadbd8; border-left: 4px solid #e74c3c; }
            .info { background: #d6eaf8; border-left: 4px solid #3498db; }
            .status { display: inline-block; padding: 5px 10px; border-radius: 3px; font-weight: bold; }
            .status.loading { background: #f39c12; color: white; }
            .status.success { background: #27ae60; color: white; }
            .status.error { background: #e74c3c; color: white; }
            .camera-container { text-align: center; margin: 20px 0; }
            .camera-video { max-width: 100%; border: 2px solid #ddd; border-radius: 5px; }
            .file-input { margin: 10px 0; }
            .progress { width: 100%; height: 20px; background: #ecf0f1; border-radius: 10px; overflow: hidden; }
            .progress-bar { height: 100%; background: #3498db; transition: width 0.3s; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🛏️ SleepMonitor Model Tester</h1>
                <p>Test your posture and snore detection models</p>
            </div>
            
            <div class="section">
                <h3>📊 Model Status</h3>
                <div id="model-status">
                    <p>Snore Model: <span class="status loading" id="snore-status">Loading...</span></p>
                    <p>Posture Model: <span class="status loading" id="posture-status">Loading...</span></p>
                </div>
            </div>
            
            <div class="section">
                <h3>📷 Posture Detection Testing</h3>
                <div class="file-input">
                    <input type="file" id="image-file" accept="image/*" style="margin: 10px 0;">
                    <button class="button" onclick="testPostureImage()">Test Image File</button>
                </div>
                <div class="camera-container">
                    <video id="camera-video" class="camera-video" width="640" height="480" style="display: none;"></video>
                    <canvas id="camera-canvas" style="display: none;"></canvas>
                    <br>
                    <button class="button" onclick="toggleCamera()" id="camera-btn">Start Camera</button>
                    <button class="button" onclick="capturePosture()" id="capture-btn" disabled>Capture & Test</button>
                </div>
                <div id="posture-result" class="result" style="display: none;"></div>
            </div>
            
            <div class="section">
                <h3>🔊 Snore Detection Testing</h3>
                <div class="file-input">
                    <input type="file" id="audio-file" accept="audio/*" style="margin: 10px 0;">
                    <button class="button" onclick="testSnoreAudio()">Test Audio File</button>
                </div>
                <div>
                    <button class="button" onclick="toggleMicrophone()" id="mic-btn">Start Microphone Test</button>
                    <div id="mic-progress" class="progress" style="display: none;">
                        <div class="progress-bar" id="mic-progress-bar"></div>
                    </div>
                </div>
                <div id="snore-result" class="result" style="display: none;"></div>
            </div>
            
            <div class="section">
                <h3>📝 Test Log</h3>
                <div id="test-log" style="max-height: 200px; overflow-y: auto; background: #f8f9fa; padding: 10px; border-radius: 5px;">
                    <p>Ready for testing...</p>
                </div>
                <button class="button" onclick="clearLog()">Clear Log</button>
            </div>
        </div>
        
        <script>
            let cameraStream = null;
            let isRecording = false;
            let mediaRecorder = null;
            let audioChunks = [];
            
            // Check model status on load
            window.onload = function() {
                checkModelStatus();
            };
            
            function checkModelStatus() {
                fetch('/api/status')
                    .then(response => response.json())
                    .then(data => {
                        document.getElementById('snore-status').textContent = data.snore_loaded ? 'Loaded ✅' : 'Error ❌';
                        document.getElementById('snore-status').className = 'status ' + (data.snore_loaded ? 'success' : 'error');
                        document.getElementById('posture-status').textContent = data.posture_loaded ? 'Loaded ✅' : 'Error ❌';
                        document.getElementById('posture-status').className = 'status ' + (data.posture_loaded ? 'success' : 'error');
                    })
                    .catch(error => {
                        log('Error checking model status: ' + error);
                    });
            }
            
            function log(message) {
                const logDiv = document.getElementById('test-log');
                const timestamp = new Date().toLocaleTimeString();
                logDiv.innerHTML += '<p>[' + timestamp + '] ' + message + '</p>';
                logDiv.scrollTop = logDiv.scrollHeight;
            }
            
            function clearLog() {
                document.getElementById('test-log').innerHTML = '<p>Log cleared...</p>';
            }
            
            function showResult(elementId, message, type = 'info') {
                const element = document.getElementById(elementId);
                element.style.display = 'block';
                element.textContent = message;
                element.className = 'result ' + type;
            }
            
            function testPostureImage() {
                const fileInput = document.getElementById('image-file');
                const file = fileInput.files[0];
                
                if (!file) {
                    alert('Please select an image file');
                    return;
                }
                
                log('Testing posture detection on image: ' + file.name);
                
                const formData = new FormData();
                formData.append('image', file);
                
                fetch('/api/test-posture-image', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        const message = data.posture ? 
                            '✅ Detected: ' + data.posture + ' (Confidence: ' + (data.confidence * 100).toFixed(1) + '%)' :
                            '❌ No posture detected (Confidence: ' + (data.confidence * 100).toFixed(1) + '%)';
                        showResult('posture-result', message, data.posture ? 'success' : 'error');
                        log(message);
                    } else {
                        showResult('posture-result', '❌ Error: ' + data.error, 'error');
                        log('Error: ' + data.error);
                    }
                })
                .catch(error => {
                    showResult('posture-result', '❌ Error: ' + error, 'error');
                    log('Error: ' + error);
                });
            }
            
            function toggleCamera() {
                const video = document.getElementById('camera-video');
                const button = document.getElementById('camera-btn');
                const captureBtn = document.getElementById('capture-btn');
                
                if (cameraStream) {
                    // Stop camera
                    cameraStream.getTracks().forEach(track => track.stop());
                    cameraStream = null;
                    video.style.display = 'none';
                    button.textContent = 'Start Camera';
                    captureBtn.disabled = true;
                    log('Camera stopped');
                } else {
                    // Start camera
                    navigator.mediaDevices.getUserMedia({ video: true })
                        .then(stream => {
                            cameraStream = stream;
                            video.srcObject = stream;
                            video.style.display = 'block';
                            button.textContent = 'Stop Camera';
                            captureBtn.disabled = false;
                            log('Camera started');
                        })
                        .catch(error => {
                            log('Error starting camera: ' + error);
                            alert('Could not access camera. Please check permissions.');
                        });
                }
            }
            
            function capturePosture() {
                if (!cameraStream) {
                    alert('Please start camera first');
                    return;
                }
                
                const video = document.getElementById('camera-video');
                const canvas = document.getElementById('camera-canvas');
                const ctx = canvas.getContext('2d');
                
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
                ctx.drawImage(video, 0, 0);
                
                canvas.toBlob(function(blob) {
                    const formData = new FormData();
                    formData.append('image', blob, 'capture.jpg');
                    
                    log('Testing posture detection on camera capture');
                    
                    fetch('/api/test-posture-image', {
                        method: 'POST',
                        body: formData
                    })
                    .then(response => response.json())
                    .then(data => {
                        if (data.success) {
                            const message = data.posture ? 
                                '✅ Detected: ' + data.posture + ' (Confidence: ' + (data.confidence * 100).toFixed(1) + '%)' :
                                '❌ No posture detected (Confidence: ' + (data.confidence * 100).toFixed(1) + '%)';
                            showResult('posture-result', message, data.posture ? 'success' : 'error');
                            log(message);
                        } else {
                            showResult('posture-result', '❌ Error: ' + data.error, 'error');
                            log('Error: ' + data.error);
                        }
                    })
                    .catch(error => {
                        showResult('posture-result', '❌ Error: ' + error, 'error');
                        log('Error: ' + error);
                    });
                });
            }
            
            function testSnoreAudio() {
                const fileInput = document.getElementById('audio-file');
                const file = fileInput.files[0];
                
                if (!file) {
                    alert('Please select an audio file');
                    return;
                }
                
                log('Testing snore detection on audio: ' + file.name);
                
                const formData = new FormData();
                formData.append('audio', file);
                
                fetch('/api/test-snore-audio', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        const message = data.snore_prob > 0.5 ? 
                            '🔊 SNORING DETECTED! Probability: ' + (data.snore_prob * 100).toFixed(1) + '%' :
                            '🔇 No snoring detected. Probability: ' + (data.snore_prob * 100).toFixed(1) + '%';
                        showResult('snore-result', message, data.snore_prob > 0.5 ? 'success' : 'info');
                        log(message);
                    } else {
                        showResult('snore-result', '❌ Error: ' + data.error, 'error');
                        log('Error: ' + data.error);
                    }
                })
                .catch(error => {
                    showResult('snore-result', '❌ Error: ' + error, 'error');
                    log('Error: ' + error);
                });
            }
            
            function toggleMicrophone() {
                const button = document.getElementById('mic-btn');
                const progress = document.getElementById('mic-progress');
                const progressBar = document.getElementById('mic-progress-bar');
                
                if (isRecording) {
                    // Stop recording
                    if (mediaRecorder && mediaRecorder.state === 'recording') {
                        mediaRecorder.stop();
                    }
                    isRecording = false;
                    button.textContent = 'Start Microphone Test';
                    progress.style.display = 'none';
                    log('Microphone recording stopped');
                } else {
                    // Start recording
                    navigator.mediaDevices.getUserMedia({ audio: true })
                        .then(stream => {
                            mediaRecorder = new MediaRecorder(stream);
                            audioChunks = [];
                            
                            mediaRecorder.ondataavailable = function(event) {
                                audioChunks.push(event.data);
                            };
                            
                            mediaRecorder.onstop = function() {
                                const audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
                                testSnoreMicrophone(audioBlob);
                                stream.getTracks().forEach(track => track.stop());
                            };
                            
                            mediaRecorder.start();
                            isRecording = true;
                            button.textContent = 'Stop Recording';
                            progress.style.display = 'block';
                            
                            // Animate progress bar for 3 seconds
                            let progressValue = 0;
                            const progressInterval = setInterval(() => {
                                progressValue += 1;
                                progressBar.style.width = progressValue + '%';
                                
                                if (progressValue >= 100) {
                                    clearInterval(progressInterval);
                                    if (mediaRecorder && mediaRecorder.state === 'recording') {
                                        mediaRecorder.stop();
                                    }
                                }
                            }, 30);
                            
                            log('Recording audio for 3 seconds...');
                        })
                        .catch(error => {
                            log('Error accessing microphone: ' + error);
                            alert('Could not access microphone. Please check permissions.');
                        });
                }
            }
            
            function testSnoreMicrophone(audioBlob) {
                const formData = new FormData();
                formData.append('audio', audioBlob, 'microphone.wav');
                
                log('Testing snore detection on microphone recording');
                
                fetch('/api/test-snore-audio', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        const message = data.snore_prob > 0.5 ? 
                            '🔊 SNORING DETECTED! Probability: ' + (data.snore_prob * 100).toFixed(1) + '%' :
                            '🔇 No snoring detected. Probability: ' + (data.snore_prob * 100).toFixed(1) + '%';
                        showResult('snore-result', message, data.snore_prob > 0.5 ? 'success' : 'info');
                        log(message);
                    } else {
                        showResult('snore-result', '❌ Error: ' + data.error, 'error');
                        log('Error: ' + data.error);
                    }
                })
                .catch(error => {
                    showResult('snore-result', '❌ Error: ' + error, 'error');
                    log('Error: ' + error);
                });
            }
        </script>
    </body>
    </html>
    """

@app.route('/api/status')
def api_status():
    """API endpoint to check model status"""
    return jsonify({
        'snore_loaded': model_manager.snore_detector is not None,
        'posture_loaded': model_manager.posture_model is not None
    })

@app.route('/api/test-posture-image', methods=['POST'])
def api_test_posture_image():
    """API endpoint to test posture detection on image"""
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image file provided'})
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No image file selected'})
        
        # Read image
        image_data = file.read()
        nparr = np.frombuffer(image_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'success': False, 'error': 'Could not decode image'})
        
        # Detect posture
        posture, confidence = model_manager.detect_posture(frame)
        
        return jsonify({
            'success': True,
            'posture': posture,
            'confidence': confidence
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/test-snore-audio', methods=['POST'])
def api_test_snore_audio():
    """API endpoint to test snore detection on audio"""
    try:
        if 'audio' not in request.files:
            return jsonify({'success': False, 'error': 'No audio file provided'})
        
        file = request.files['audio']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No audio file selected'})
        
        # Read audio
        audio_data = file.read()
        
        # Try to load with librosa for proper audio processing
        try:
            import librosa
            import io
            
            # Load audio with librosa (handles various formats)
            audio_array, sr = librosa.load(io.BytesIO(audio_data), sr=16000)
            
            # Detect snore
            snore_prob = model_manager.detect_snore(audio_array)
            
        except Exception as librosa_error:
            print(f"Librosa error, trying raw processing: {librosa_error}")
            
            # Fallback: try different audio formats
            try:
                # Try 16-bit audio
                audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            except:
                try:
                    # Try 32-bit float audio
                    audio_array = np.frombuffer(audio_data, dtype=np.float32)
                except:
                    # Try 8-bit audio
                    audio_array = np.frombuffer(audio_data, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
            
            # Detect snore
            snore_prob = model_manager.detect_snore(audio_array)
        
        return jsonify({
            'success': True,
            'snore_prob': snore_prob
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

def main():
    print("🌐 Starting SleepMonitor Web Testing Interface...")
    print("📱 Open your browser and go to: http://localhost:8080")
    print("🛑 Press Ctrl+C to stop the server")
    print()
    
    app.run(host='0.0.0.0', port=8080, debug=False)

if __name__ == "__main__":
    main()
