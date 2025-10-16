#!/usr/bin/env python3
"""
SleepMonitor Dataset Downloader
Downloads the required datasets for training and testing
"""

import os
import sys
from pathlib import Path

def main():
    """Provide instructions for downloading datasets"""
    print("📊 SleepMonitor Dataset Downloader")
    print("=" * 40)
    
    print("📋 Required Datasets:")
    print()
    
    print("1. 🛏️  IEEE VIP Cup 2021 Dataset (Sleep Posture)")
    print("   Size: ~3.2GB")
    print("   Purpose: Training posture detection model")
    print("   Download: https://www.kaggle.com/datasets/ieee-vip-cup-2021")
    print("   Extract to: sleepmonitor/data/vipcup/")
    print()
    
    print("2. 🔊 Kaggle Snoring Dataset")
    print("   Size: ~500MB") 
    print("   Purpose: Training snore detection model")
    print("   Download: https://www.kaggle.com/datasets/snoring-dataset")
    print("   Extract to: sleepmonitor/data/snore/")
    print()
    
    print("📁 Expected Directory Structure:")
    print("sleepmonitor/data/")
    print("├── vipcup/")
    print("│   └── 4/")
    print("│       ├── train/")
    print("│       └── valid/")
    print("└── snore/")
    print("    ├── snoring/")
    print("    └── non-snoring/")
    print()
    
    print("🔄 After downloading datasets:")
    print("1. Run dataset conversion:")
    print("   cd sleepmonitor")
    print("   python src/convert_vipcup_to_yolo.py")
    print()
    print("2. Train models (optional):")
    print("   python src/snore_train.py")
    print("   cd third_party/yolov5")
    print("   python train.py --data ../data/sleep_posture/data.yaml --weights yolov5s.pt --epochs 30")
    print()
    
    print("⚠️  Note: Datasets are large and require Kaggle account.")
    print("   For testing purposes, you can use the pre-trained models")
    print("   without downloading the full datasets.")
    
    # Create data directories
    data_dirs = [
        "sleepmonitor/data",
        "sleepmonitor/data/vipcup", 
        "sleepmonitor/data/snore",
        "sleepmonitor/data/sleep_posture"
    ]
    
    print("\n📁 Creating data directories...")
    for directory in data_dirs:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"   ✅ {directory}")
    
    print("\n🎯 Quick Start (without datasets):")
    print("   python sleepmonitor/src/quick_demo.py")
    print("   python sleepmonitor/src/web_test_interface.py")

if __name__ == "__main__":
    main()
