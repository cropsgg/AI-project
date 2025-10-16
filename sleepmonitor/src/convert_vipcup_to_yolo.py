# src/convert_vipcup_to_yolo.py
import os, glob, shutil
from PIL import Image
from sklearn.model_selection import train_test_split
import scipy.io
import numpy as np

SRC = "data/vipcup/4"                  # point to VIP Cup root
DST = "data/sleep_posture"
CLASSES = {"supine": 0, "left": 1, "right": 2}

def ensure(p): 
    os.makedirs(p, exist_ok=True)

def write_yolo_label(label_path, w, h, cls):
    # full-frame box: x_center=0.5,y_center=0.5,width=1.0,height=1.0
    with open(label_path, "w") as f:
        f.write(f"{cls} 0.5 0.5 1.0 1.0\n")

def classify_pose_from_joints(joints):
    """
    Classify pose based on joint positions.
    joints shape: (3, 14, n_frames) where 3 = [x, y, visibility]
    Joint order: Right ankle, Right knee, Right hip, Left hip, Left knee, Left ankle,
                 Right wrist, Right elbow, Right shoulder, Left shoulder, Left elbow, Left wrist,
                 Thorax, Head top
    """
    if joints.shape[2] == 0:
        return "supine"  # Default if no frames
    
    # Find the frame with the most visible joints
    visibility_all = joints[2, :, :]  # (14, n_frames)
    visible_frames = np.any(visibility_all > 0, axis=0)
    
    if np.sum(visible_frames) == 0:
        return "supine"  # No visible joints
    
    # Use the frame with the most visible joints
    frame_visibility = np.sum(visibility_all > 0, axis=0)
    best_frame = np.argmax(frame_visibility)
    frame_joints = joints[:, :, best_frame]  # (3, 14)
    x_coords = frame_joints[0, :]  # x coordinates
    y_coords = frame_joints[1, :]  # y coordinates
    visibility = frame_joints[2, :]  # visibility flags
    
    # Only use visible joints
    visible_mask = visibility > 0
    if np.sum(visible_mask) < 3:  # Need at least 3 visible joints
        return "supine"  # Default
    
    # Get key joint indices (0-based)
    right_shoulder_idx = 8
    left_shoulder_idx = 9
    right_hip_idx = 2
    left_hip_idx = 3
    
    # Simple classification based on available joints
    # Check shoulder positions first
    if visibility[right_shoulder_idx] > 0 and visibility[left_shoulder_idx] > 0:
        shoulder_diff = x_coords[right_shoulder_idx] - x_coords[left_shoulder_idx]
        if abs(shoulder_diff) > 20:  # Significant horizontal difference
            if shoulder_diff > 0:  # Right shoulder is to the right of left shoulder
                return "left"  # Person is lying on left side
            else:  # Right shoulder is to the left of left shoulder
                return "right"  # Person is lying on right side
    
    # Check hip positions as backup
    if visibility[right_hip_idx] > 0 and visibility[left_hip_idx] > 0:
        hip_diff = x_coords[right_hip_idx] - x_coords[left_hip_idx]
        if abs(hip_diff) > 20:  # Significant horizontal difference
            if hip_diff > 0:  # Right hip is to the right of left hip
                return "left"  # Person is lying on left side
            else:  # Right hip is to the left of left hip
                return "right"  # Person is lying on right side
    
    # If we have enough visible joints, try to determine orientation from body center
    if np.sum(visible_mask) >= 4:
        # Use all visible joints to determine body orientation
        visible_x = x_coords[visible_mask]
        
        # Calculate body center and spread
        body_center_x = np.mean(visible_x)
        body_spread = np.std(visible_x)
        
        # If body is very spread out horizontally, might be side-lying
        if body_spread > 50:  # High horizontal spread
            # Check if there's a clear left-right pattern
            left_joints = [3, 9, 4, 10, 11, 5]  # Left side joints
            right_joints = [2, 8, 1, 7, 6, 0]   # Right side joints
            
            left_visible = [i for i in left_joints if i < len(visibility) and visibility[i] > 0]
            right_visible = [i for i in right_joints if i < len(visibility) and visibility[i] > 0]
            
            if len(left_visible) >= 1 and len(right_visible) >= 1:
                left_center = np.mean([x_coords[i] for i in left_visible])
                right_center = np.mean([x_coords[i] for i in right_visible])
                
                if abs(left_center - right_center) > 30:
                    if left_center > right_center:
                        return "right"  # Left side is to the right, so lying on right side
                    else:
                        return "left"   # Right side is to the right, so lying on left side
    
    # Default to supine if we can't determine orientation
    return "supine"

def collect_images():
    items = []
    
    # Process training data
    train_path = os.path.join(SRC, "train", "train")
    if os.path.exists(train_path):
        for subject_dir in sorted(os.listdir(train_path)):
            subject_path = os.path.join(train_path, subject_dir)
            if not os.path.isdir(subject_path):
                continue
                
            # Check for RGB images
            rgb_path = os.path.join(subject_path, "RGB", "uncover")
            joints_file = os.path.join(subject_path, "joints_gt_RGB.mat")
            
            if os.path.exists(rgb_path) and os.path.exists(joints_file):
                # Load joint data to classify pose
                try:
                    mat_data = scipy.io.loadmat(joints_file)
                    joints = mat_data['joints_gt']
                    pose = classify_pose_from_joints(joints)
                    
                    # Collect all images from this subject
                    for img_file in os.listdir(rgb_path):
                        if img_file.endswith(('.png', '.jpg', '.jpeg')):
                            img_path = os.path.join(rgb_path, img_file)
                            items.append((img_path, CLASSES[pose]))
                            
                except Exception as e:
                    print(f"Error processing {subject_dir}: {e}")
                    continue
    
    # Process validation data
    valid_path = os.path.join(SRC, "valid", "valid")
    if os.path.exists(valid_path):
        for subject_dir in sorted(os.listdir(valid_path)):
            subject_path = os.path.join(valid_path, subject_dir)
            if not os.path.isdir(subject_path):
                continue
                
            # Check for RGB images
            rgb_path = os.path.join(subject_path, "RGB", "uncover")
            joints_file = os.path.join(subject_path, "joints_gt_RGB.mat")
            
            if os.path.exists(rgb_path) and os.path.exists(joints_file):
                # Load joint data to classify pose
                try:
                    mat_data = scipy.io.loadmat(joints_file)
                    joints = mat_data['joints_gt']
                    pose = classify_pose_from_joints(joints)
                    
                    # Collect all images from this subject
                    for img_file in os.listdir(rgb_path):
                        if img_file.endswith(('.png', '.jpg', '.jpeg')):
                            img_path = os.path.join(rgb_path, img_file)
                            items.append((img_path, CLASSES[pose]))
                            
                except Exception as e:
                    print(f"Error processing {subject_dir}: {e}")
                    continue
    
    return items

if __name__ == "__main__":
    ensure(os.path.join(DST, "images", "train"))
    ensure(os.path.join(DST, "images", "val"))
    ensure(os.path.join(DST, "labels", "train"))
    ensure(os.path.join(DST, "labels", "val"))
    
    print("Collecting images from VIP Cup dataset...")
    items = collect_images()
    
    if not items:
        print("No images found! Check dataset path and structure.")
        exit(1)
    
    print(f"Found {len(items)} images")
    
    # Count by class
    class_counts = {}
    for _, cls in items:
        class_name = list(CLASSES.keys())[list(CLASSES.values()).index(cls)]
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    print("Class distribution:", class_counts)
    
    # Split into train/val
    train, val = train_test_split(items, test_size=0.2, random_state=42, stratify=[c for _,c in items])
    
    print(f"Train: {len(train)} images, Val: {len(val)} images")
    
    # Process training set
    for src, cls in train:
        fn = os.path.basename(src)
        dst_img = os.path.join(DST, "images", "train", fn)
        shutil.copy2(src, dst_img)
        
        # Get image size
        with Image.open(src) as im: 
            w, h = im.size
        dst_lab = os.path.join(DST, "labels", "train", os.path.splitext(fn)[0] + ".txt")
        write_yolo_label(dst_lab, w, h, cls)
    
    # Process validation set
    for src, cls in val:
        fn = os.path.basename(src)
        dst_img = os.path.join(DST, "images", "val", fn)
        shutil.copy2(src, dst_img)
        
        # Get image size
        with Image.open(src) as im: 
            w, h = im.size
        dst_lab = os.path.join(DST, "labels", "val", os.path.splitext(fn)[0] + ".txt")
        write_yolo_label(dst_lab, w, h, cls)
    
    print("DONE → YOLO dataset at", DST)