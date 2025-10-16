#!/usr/bin/env python3
"""
SleepMonitor Setup Script
Downloads required datasets and models for the SleepMonitor application
"""

import os
import sys
import subprocess
import urllib.request
import zipfile
import tarfile
from pathlib import Path

def run_command(cmd, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e.stderr}")
        return False

def download_file(url, destination, description):
    """Download a file from URL"""
    print(f"🔄 {description}...")
    try:
        urllib.request.urlretrieve(url, destination)
        print(f"✅ {description} completed")
        return True
    except Exception as e:
        print(f"❌ {description} failed: {e}")
        return False

def extract_archive(archive_path, extract_to, description):
    """Extract archive file"""
    print(f"🔄 {description}...")
    try:
        if archive_path.endswith('.zip'):
            with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
        elif archive_path.endswith(('.tar.gz', '.tgz')):
            with tarfile.open(archive_path, 'r:gz') as tar_ref:
                tar_ref.extractall(extract_to)
        elif archive_path.endswith('.tar'):
            with tarfile.open(archive_path, 'r') as tar_ref:
                tar_ref.extractall(extract_to)
        
        print(f"✅ {description} completed")
        return True
    except Exception as e:
        print(f"❌ {description} failed: {e}")
        return False

def setup_sleepmonitor():
    """Main setup function"""
    print("🛏️  SleepMonitor Setup")
    print("=" * 50)
    
    # Create necessary directories
    directories = [
        "sleepmonitor/data",
        "sleepmonitor/models", 
        "sleepmonitor/third_party",
        "sleepmonitor/data/sleep_posture",
        "sleepmonitor/data/snore"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Created directory: {directory}")
    
    print("\n📦 Setting up dependencies...")
    
    # Install Python dependencies
    if not run_command("pip install torch torchvision opencv-python librosa sounddevice pyaudio flask pillow scikit-learn", 
                      "Installing Python dependencies"):
        return False
    
    print("\n🤖 Setting up models...")
    
    # Download YOLOv5
    yolov5_path = "sleepmonitor/third_party/yolov5"
    if not os.path.exists(yolov5_path):
        if not run_command("git clone https://github.com/ultralytics/yolov5.git sleepmonitor/third_party/yolov5", 
                          "Cloning YOLOv5 repository"):
            return False
    
    # Download trained models (you'll need to host these)
    models_to_download = [
        {
            "url": "https://github.com/yourusername/sleepmonitor-models/releases/download/v1.0/yolov5s_sleep.pt",
            "destination": "sleepmonitor/models/yolov5s_sleep.pt",
            "description": "Downloading posture detection model"
        },
        {
            "url": "https://github.com/yourusername/sleepmonitor-models/releases/download/v1.0/snore_cnn.pt", 
            "destination": "sleepmonitor/models/snore_cnn.pt",
            "description": "Downloading snore detection model"
        }
    ]
    
    for model in models_to_download:
        if not os.path.exists(model["destination"]):
            print(f"⚠️  Please download {model['description']} manually:")
            print(f"   URL: {model['url']}")
            print(f"   Save to: {model['destination']}")
    
    print("\n📊 Setting up datasets...")
    
    # Instructions for dataset setup
    print("📋 Dataset Setup Instructions:")
    print("1. Download IEEE VIP Cup 2021 dataset from:")
    print("   https://www.kaggle.com/datasets/ieee-vip-cup-2021")
    print("   Extract to: sleepmonitor/data/vipcup/")
    print()
    print("2. Download Snoring Dataset from:")
    print("   https://www.kaggle.com/datasets/snoring-dataset")
    print("   Extract to: sleepmonitor/data/snore/")
    print()
    print("3. Run dataset conversion:")
    print("   cd sleepmonitor")
    print("   python src/convert_vipcup_to_yolo.py")
    
    print("\n🧪 Testing setup...")
    
    # Test if models can be loaded
    test_script = """
import sys
import os
sys.path.append('sleepmonitor/src')

try:
    from snore_infer import SnoreDetector
    print("✅ Snore detector import successful")
except Exception as e:
    print(f"❌ Snore detector import failed: {e}")

try:
    import torch
    from models.experimental import attempt_load
    print("✅ YOLOv5 import successful")
except Exception as e:
    print(f"❌ YOLOv5 import failed: {e}")
"""
    
    with open("test_setup.py", "w") as f:
        f.write(test_script)
    
    if run_command("python test_setup.py", "Testing imports"):
        os.remove("test_setup.py")
        print("\n🎉 Setup completed successfully!")
        print("\n📖 Next steps:")
        print("1. Download the datasets as instructed above")
        print("2. Download the trained models")
        print("3. Run: python sleepmonitor/src/quick_demo.py")
        print("4. Start the web interface: python sleepmonitor/src/web_test_interface.py")
        return True
    else:
        print("\n❌ Setup test failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = setup_sleepmonitor()
    sys.exit(0 if success else 1)
