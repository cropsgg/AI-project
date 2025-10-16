# GitHub Repository Setup Guide

This guide explains how to properly set up your SleepMonitor repository on GitHub while staying within file size limits.

## 🎯 Strategy Overview

Due to GitHub's 100MB file limit, we'll use a **hybrid approach**:

1. **Repository**: Contains source code, documentation, and setup scripts
2. **External Hosting**: Large files (models, datasets) hosted separately
3. **Automated Setup**: Scripts to download required files

## 📊 File Size Analysis

| Component | Size | Strategy |
|-----------|------|----------|
| Source Code | ~50MB | ✅ Include in repo |
| Models | 15MB | 🔗 External hosting |
| Datasets | 3.4GB | 🔗 External hosting |
| Third-party | 428MB | 🔗 Git submodules |

## 🚀 Step-by-Step Setup

### 1. Initialize Git Repository

```bash
cd /Users/crops/Desktop/ai_project
git init
git add .gitignore README.md setup.py requirements.txt download_*.py
git commit -m "Initial commit: SleepMonitor core files"
```

### 2. Add Source Code (Excluding Large Files)

```bash
# Add source code only
git add sleepmonitor/src/
git add sleepmonitor/README.md
git add sleepmonitor/TESTING_*.md
git add sleepmonitor/REAL_DATA_SUMMARY.md

# Commit source code
git commit -m "Add SleepMonitor source code"
```

### 3. Create GitHub Repository

```bash
# Create repository on GitHub (via web interface)
# Then add remote
git remote add origin https://github.com/yourusername/sleepmonitor.git
git branch -M main
git push -u origin main
```

### 4. Set Up External Hosting

#### Option A: GitHub Releases (Recommended for Models)

1. **Create a separate repository** for models:
   ```
   sleepmonitor-models
   ```

2. **Upload models to releases**:
   - `yolov5s_sleep.pt` (14MB)
   - `snore_cnn.pt` (1MB)

3. **Update download URLs** in `download_models.py`

#### Option B: Google Drive / Dropbox

1. Upload large files to cloud storage
2. Create public download links
3. Update download scripts with new URLs

#### Option C: Git LFS (For Essential Models Only)

```bash
# Install Git LFS
git lfs install

# Track model files
git lfs track "*.pt"
git lfs track "*.pth"

# Add and commit
git add .gitattributes
git add sleepmonitor/models/
git commit -m "Add models with Git LFS"
```

### 5. Set Up Third-Party Dependencies

```bash
# Add YOLOv5 as submodule
git submodule add https://github.com/ultralytics/yolov5.git sleepmonitor/third_party/yolov5

# Commit submodule
git add .gitmodules
git commit -m "Add YOLOv5 as submodule"
```

### 6. Create Comprehensive Documentation

The repository now includes:
- ✅ `README.md` - Main documentation
- ✅ `setup.py` - Automated setup script
- ✅ `download_models.py` - Model downloader
- ✅ `download_datasets.py` - Dataset instructions
- ✅ `.gitignore` - Proper exclusions

## 📋 Repository Structure

```
sleepmonitor/
├── .gitignore                 # Excludes large files
├── README.md                  # Main documentation
├── setup.py                   # Automated setup
├── requirements.txt           # Dependencies
├── download_models.py         # Model downloader
├── download_datasets.py       # Dataset instructions
├── GITHUB_SETUP.md           # This guide
└── sleepmonitor/
    ├── src/                   # Source code
    ├── README.md             # Project docs
    ├── TESTING_*.md          # Testing guides
    └── third_party/          # Git submodules
```

## 🔧 User Experience

### For Users (Clone and Run)

```bash
# Clone repository
git clone https://github.com/yourusername/sleepmonitor.git
cd sleepmonitor

# Run setup
python setup.py

# Download models
python download_models.py

# Run application
python sleepmonitor/src/quick_demo.py
```

### For Developers

```bash
# Clone with submodules
git clone --recursive https://github.com/yourusername/sleepmonitor.git

# Or update submodules after clone
git submodule update --init --recursive
```

## 🎯 Benefits of This Approach

### ✅ Advantages
- **GitHub Compliant**: Stays within file size limits
- **Fast Cloning**: Users only download source code initially
- **Flexible**: Can update models without changing repo
- **Professional**: Clean repository structure
- **Automated**: Setup scripts handle complexity

### ⚠️ Considerations
- **External Dependencies**: Models hosted separately
- **Setup Complexity**: Users need to run setup scripts
- **Maintenance**: Need to keep external links updated

## 🔄 Maintenance

### Updating Models
1. Upload new models to external hosting
2. Update download URLs in scripts
3. Update version numbers in releases

### Updating Datasets
1. Update dataset download instructions
2. Test setup scripts with new datasets
3. Update documentation

## 📈 Alternative Approaches

### 1. Git LFS (Limited)
- Good for: Essential models only
- Limit: 1GB free, then paid
- Best for: Small teams, essential files

### 2. Separate Repositories
- Good for: Large datasets
- Structure: `sleepmonitor-data`, `sleepmonitor-models`
- Best for: Research projects

### 3. Cloud Storage Integration
- Good for: Very large files
- Options: AWS S3, Google Cloud, Azure
- Best for: Production deployments

## 🎉 Final Checklist

- [ ] Repository created and pushed
- [ ] Models uploaded to external hosting
- [ ] Download URLs updated in scripts
- [ ] Documentation complete
- [ ] Setup script tested
- [ ] README.md comprehensive
- [ ] .gitignore properly configured
- [ ] Third-party dependencies as submodules

## 🚀 Next Steps

1. **Test the setup** on a fresh machine
2. **Create GitHub releases** for models
3. **Write comprehensive documentation**
4. **Set up CI/CD** for automated testing
5. **Create demo videos** for users

Your SleepMonitor repository is now ready for GitHub! 🎯
