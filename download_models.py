#!/usr/bin/env python3
"""
SleepMonitor Model Downloader
Downloads the required model files for the SleepMonitor application
"""

import os
import urllib.request
import sys
from pathlib import Path

def download_file(url, destination, description):
    """Download a file from URL with progress"""
    print(f"🔄 {description}...")
    try:
        def progress_hook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100, (downloaded * 100) / total_size)
                sys.stdout.write(f"\r📥 {description}: {percent:.1f}% ({downloaded//1024//1024}MB/{total_size//1024//1024}MB)")
                sys.stdout.flush()
        
        urllib.request.urlretrieve(url, destination, progress_hook)
        print(f"\n✅ {description} completed")
        return True
    except Exception as e:
        print(f"\n❌ {description} failed: {e}")
        return False

def main():
    """Download all required models"""
    print("🤖 SleepMonitor Model Downloader")
    print("=" * 40)
    
    # Create models directory
    models_dir = Path("sleepmonitor/models")
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Model URLs (you'll need to host these files)
    models = [
        {
            "name": "Posture Detection Model",
            "url": "https://github.com/yourusername/sleepmonitor-models/releases/download/v1.0/yolov5s_sleep.pt",
            "destination": models_dir / "yolov5s_sleep.pt",
            "size": "14MB"
        },
        {
            "name": "Snore Detection Model", 
            "url": "https://github.com/yourusername/sleepmonitor-models/releases/download/v1.0/snore_cnn.pt",
            "destination": models_dir / "snore_cnn.pt",
            "size": "1MB"
        }
    ]
    
    print("📋 Available Models:")
    for i, model in enumerate(models, 1):
        print(f"  {i}. {model['name']} ({model['size']})")
    
    print("\n⚠️  Note: These models need to be hosted separately.")
    print("   Please upload them to GitHub Releases or another hosting service.")
    print("   Update the URLs in this script with the actual download links.")
    
    # Check if models already exist
    existing_models = []
    for model in models:
        if model["destination"].exists():
            existing_models.append(model["name"])
    
    if existing_models:
        print(f"\n✅ Found existing models: {', '.join(existing_models)}")
        response = input("Do you want to re-download them? (y/N): ")
        if response.lower() != 'y':
            print("Skipping download.")
            return True
    
    # Download models
    success_count = 0
    for model in models:
        if not model["destination"].exists():
            if download_file(model["url"], model["destination"], model["name"]):
                success_count += 1
        else:
            print(f"✅ {model['name']} already exists")
            success_count += 1
    
    print(f"\n📊 Download Summary: {success_count}/{len(models)} models ready")
    
    if success_count == len(models):
        print("🎉 All models downloaded successfully!")
        print("\n📖 Next steps:")
        print("1. Run: python sleepmonitor/src/quick_demo.py")
        print("2. Start web interface: python sleepmonitor/src/web_test_interface.py")
        return True
    else:
        print("❌ Some models failed to download.")
        print("Please check the URLs and try again.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
