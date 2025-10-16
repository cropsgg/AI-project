#!/usr/bin/env python3
"""
SleepMonitor Repository Initializer
Sets up the GitHub repository with proper structure and exclusions
"""

import os
import subprocess
import sys
from pathlib import Path

def run_command(cmd, description, check=True):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=check, capture_output=True, text=True)
        if result.stdout:
            print(f"   {result.stdout.strip()}")
        print(f"✅ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e.stderr}")
        return False

def init_git_repository():
    """Initialize Git repository with proper setup"""
    print("🔧 Initializing Git Repository")
    print("=" * 40)
    
    # Check if already a git repository
    if Path(".git").exists():
        print("⚠️  Git repository already exists")
        response = input("Do you want to reinitialize? (y/N): ")
        if response.lower() != 'y':
            return True
    
    # Initialize git repository
    if not run_command("git init", "Initializing Git repository"):
        return False
    
    # Add core files
    core_files = [
        ".gitignore",
        "README.md", 
        "setup.py",
        "requirements.txt",
        "download_models.py",
        "download_datasets.py",
        "GITHUB_SETUP.md"
    ]
    
    print("\n📁 Adding core files...")
    for file in core_files:
        if Path(file).exists():
            run_command(f"git add {file}", f"Adding {file}")
        else:
            print(f"⚠️  {file} not found")
    
    # Add source code (excluding large files)
    print("\n📁 Adding source code...")
    source_dirs = [
        "sleepmonitor/src/",
        "sleepmonitor/README.md",
        "sleepmonitor/TESTING_*.md",
        "sleepmonitor/REAL_DATA_SUMMARY.md"
    ]
    
    for pattern in source_dirs:
        run_command(f"git add {pattern}", f"Adding {pattern}", check=False)
    
    # Initial commit
    if not run_command("git commit -m 'Initial commit: SleepMonitor core files'", "Creating initial commit"):
        return False
    
    print("\n🎉 Git repository initialized successfully!")
    return True

def setup_git_lfs():
    """Set up Git LFS for model files (optional)"""
    print("\n🔧 Setting up Git LFS (Optional)")
    print("=" * 40)
    
    response = input("Do you want to set up Git LFS for model files? (y/N): ")
    if response.lower() != 'y':
        print("Skipping Git LFS setup")
        return True
    
    # Install Git LFS
    if not run_command("git lfs install", "Installing Git LFS"):
        return False
    
    # Track model files
    lfs_files = ["*.pt", "*.pth", "*.onnx"]
    for pattern in lfs_files:
        run_command(f"git lfs track '{pattern}'", f"Tracking {pattern}")
    
    # Add .gitattributes
    run_command("git add .gitattributes", "Adding .gitattributes")
    run_command("git commit -m 'Add Git LFS tracking for model files'", "Committing LFS setup")
    
    print("✅ Git LFS setup completed")
    return True

def create_github_repository():
    """Provide instructions for creating GitHub repository"""
    print("\n🌐 GitHub Repository Setup")
    print("=" * 40)
    
    print("📋 Next steps to create GitHub repository:")
    print()
    print("1. Go to https://github.com/new")
    print("2. Repository name: sleepmonitor")
    print("3. Description: AI-Powered Sleep Analysis System")
    print("4. Make it Public (recommended)")
    print("5. Don't initialize with README (we already have one)")
    print("6. Click 'Create repository'")
    print()
    print("7. Then run these commands:")
    print("   git remote add origin https://github.com/yourusername/sleepmonitor.git")
    print("   git branch -M main")
    print("   git push -u origin main")
    print()
    
    # Ask for GitHub username
    github_username = input("Enter your GitHub username (or press Enter to skip): ").strip()
    if github_username:
        print(f"\n🔗 Your repository URL will be:")
        print(f"   https://github.com/{github_username}/sleepmonitor")
        print()
        print("📋 Commands to run after creating repository:")
        print(f"   git remote add origin https://github.com/{github_username}/sleepmonitor.git")
        print("   git branch -M main")
        print("   git push -u origin main")

def setup_models_repository():
    """Provide instructions for models repository"""
    print("\n🤖 Models Repository Setup")
    print("=" * 40)
    
    print("📋 Create a separate repository for models:")
    print()
    print("1. Go to https://github.com/new")
    print("2. Repository name: sleepmonitor-models")
    print("3. Description: Trained models for SleepMonitor")
    print("4. Make it Public")
    print("5. Initialize with README")
    print()
    print("6. Upload model files to releases:")
    print("   - yolov5s_sleep.pt (14MB)")
    print("   - snore_cnn.pt (1MB)")
    print()
    print("7. Update download URLs in download_models.py")

def main():
    """Main setup function"""
    print("🛏️  SleepMonitor Repository Initializer")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not Path("sleepmonitor").exists():
        print("❌ Please run this script from the project root directory")
        print("   (The directory containing the 'sleepmonitor' folder)")
        return False
    
    # Initialize Git repository
    if not init_git_repository():
        return False
    
    # Setup Git LFS (optional)
    setup_git_lfs()
    
    # Provide GitHub setup instructions
    create_github_repository()
    
    # Provide models repository instructions
    setup_models_repository()
    
    print("\n🎉 Repository setup completed!")
    print("\n📖 Summary of what was done:")
    print("✅ Git repository initialized")
    print("✅ Core files added and committed")
    print("✅ Source code added (excluding large files)")
    print("✅ .gitignore configured")
    print("✅ Setup scripts created")
    print()
    print("📋 Next steps:")
    print("1. Create GitHub repository (follow instructions above)")
    print("2. Push to GitHub")
    print("3. Create models repository")
    print("4. Upload model files")
    print("5. Update download URLs")
    print("6. Test the setup")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
