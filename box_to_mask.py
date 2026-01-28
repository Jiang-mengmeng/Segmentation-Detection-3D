import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import math

class KITTILabelProcessor:
    def __init__(self, img_width=512, img_height=256, fx=297.45, cx=251.28, fy=492.65, cy=118.01): # 721.54 * (512 / 1242) = 297.45; 609.56 * (512 / 1242) = 251.28
        self.img_width = img_width
        self.img_height = img_height
        
        # --- Calibration Parameters (Scaled for 512px width) ---
        self.fx = fx
        self.cx = cx
        self.fy = fy
        self.cy = cy

        # --- Class Average Dimensions (Height, Width, Length) in meters ---
        # Standard values derived from KITTI statistics
        self.avg_dims = {
            'Car':        (1.53, 1.63, 3.89),
            'Van':        (2.20, 1.90, 5.00),
            'Truck':      (3.00, 2.50, 6.00),
            'Pedestrian': (1.76, 0.66, 0.88),
            'Cyclist':    (1.74, 0.60, 1.76),
            'Tram':       (3.50, 2.60, 15.0),
            'Misc':       (1.50, 1.50, 2.00), # Generic guess
            'DontCare':   (0, 0, 0)
        }

        # Define class colors for visualization (BGR format)
        self.class_colors = {
            'Car': (0, 0, 255),        # Red
            'Truck': (0, 255, 255),    # Yellow
            'Cyclist': (255, 0, 0),    # Blue
            'Pedestrian': (255, 0, 255), # Magenta
            'Misc': (0, 255, 0),       # Green
            'Van': (255, 255, 0),      # Cyan
            'Tram': (128, 0, 128),     # Purple
            'DontCare': (128, 128, 128) # Gray
        }
        
        # Class indices for mask channels
        self.class_indices = {
            'Car': 0, 'Truck': 1, 'Cyclist': 2, 'Pedestrian': 3,
            'Misc': 4, 'Van': 5, 'Tram': 6, 'DontCare': 7
        }
    
    def parse_label_file(self, label_path):
        """Parse KITTI label file and extract bounding boxes"""
        objects = []
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 15:
                    continue
                
                obj_class = parts[0]
                # Extract bounding box coordinates (left, top, right, bottom)
                bbox = [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])]
                
                objects.append({
                    'class': obj_class,
                    'bbox': bbox
                })
        return objects
    
    def create_segmentation_mask(self, objects, original_img_shape):
        """Create boolean segmentation masks for each class"""
        # Initialize masks (8 classes + background)
        masks = np.zeros((8, self.img_height, self.img_width), dtype=bool)
        
        orig_h, orig_w = original_img_shape[:2]
        
        for obj in objects:
            if obj['class'] not in self.class_indices:
                continue
                
            if obj['class'] == 'DontCare':
                continue
            
            class_idx = self.class_indices[obj['class']]
            bbox = obj['bbox']
            
            # Convert bbox coordinates to new dimensions
            x1 = int(bbox[0] * self.img_width / orig_w)
            y1 = int(bbox[1] * self.img_height / orig_h)
            x2 = int(bbox[2] * self.img_width / orig_w)
            y2 = int(bbox[3] * self.img_height / orig_h)
            
            # Ensure coordinates are within bounds
            x1 = max(0, min(x1, self.img_width-1))
            x2 = max(0, min(x2, self.img_width-1))
            y1 = max(0, min(y1, self.img_height-1))
            y2 = max(0, min(y2, self.img_height-1))
            
            # Fill the bounding box area with True
            masks[class_idx, y1:y2, x1:x2] = True
        
        return masks
    
    def create_combined_mask_image(self, masks):
        """Create a single RGB image with all classes in different colors"""
        combined_mask = np.zeros((self.img_height, self.img_width, 3), dtype=np.uint8)
        
        for class_name, class_idx in self.class_indices.items():
            if class_name in self.class_colors:
                color = self.class_colors[class_name]
                # Apply color where mask is True
                mask_area = masks[class_idx]
                combined_mask[mask_area] = color
        
        return combined_mask
    
    def calculate_3d_properties(self, mask_channel, class_name):
        """
        Calculates 2D AND 3D properties.
        3D is estimated using Similarity of Triangles (Pinhole Model).
        """
        if mask_channel.dtype == bool:
            mask_uint8 = mask_channel.astype(np.uint8)
        else:
            mask_uint8 = mask_channel
            
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        objects_found = []
        
        if not contours:
            return objects_found
            
        # Get Average Real Dimensions for this class
        # Default to Car if unknown
        avg_h, avg_w, avg_l = self.avg_dims.get(class_name, (1.5, 1.6, 4.0)) 
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 10 or h < 10: continue # Filter noise
            
            # 2D Properties
            cx_px = x + w / 2.0
            cy_px = y + h / 2.0
            bottom_y_px = y + h # The bottom of the box (touches ground)

            # --- 3D ESTIMATION ---
            
            # 1. Estimate Depth (Z)
            # Formula: Z = (f_y * Real_Height) / pixel_height
            # We use height because it's invariant to rotation (unlike width)
            # We use f_y because height is vertical
            z_est = (self.fy * avg_h) / h
            
            # 2. Backproject to 3D Coordinates (X, Y)
            # X = (u - c_x) * Z / f_x
            # Y = (v - c_y) * Z / f_y
            # We use the BOTTOM CENTER for location as advised
            x_est = (cx_px - self.cx) * z_est / self.fx
            y_est = (bottom_y_px - self.cy) * z_est / self.fy 
            
            # 3. Angle (Alpha / Observation Angle)
            delta_x = cx_px - self.cx
            angle_rad = math.atan(delta_x / self.fx)
            angle_deg = math.degrees(angle_rad)
            
            objects_found.append({
                'cx_px': cx_px, 'cy_px': cy_px,
                'w_px': w, 'h_px': h,
                'angle_deg': angle_deg,
                'z_est': z_est, 'x_est': x_est, 'y_est': y_est,
                'dims_est': (avg_h, avg_w, avg_l)
            })
            
        return objects_found
    
def resize_image(image):
        """Resize image to target dimensions"""
        return cv2.resize(image, (512, 256))
    
def overlay_masks_on_image(image, combined_mask, alpha=0.5):
        """Overlay segmentation masks on original image"""
        overlay = image.copy()
        overlay = cv2.addWeighted(overlay, 1 - alpha, combined_mask, alpha, 0)
        return overlay

def process_single_example(image_path, label_path):
    """Process a single image-label pair and display results"""
    processor = KITTILabelProcessor()
    
    # Load and resize image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error loading image: {image_path}")
        return
    
    original_shape = image.shape
    image_resized = resize_image(image)
    
    # Parse labels and create masks
    objects = processor.parse_label_file(label_path)
    masks = processor.create_segmentation_mask(objects, original_shape)
    
    # Create visualization
    combined_mask = processor.create_combined_mask_image(masks)
    overlay = overlay_masks_on_image(image_resized, combined_mask)
    
    # Print object count
    class_count = {}
    for obj in objects:
        class_count[obj['class']] = class_count.get(obj['class'], 0) + 1
    
    print("Objects detected:")
    for cls, count in class_count.items():
        print(f"  {cls}: {count}")
        
    # Display results
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(cv2.cvtColor(combined_mask, cv2.COLOR_BGR2RGB))
    plt.title('Segmentation Mask')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title('Overlay')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Single example test
    image_path = r"D:/jiangmengmeng/SE/Intelligence_artificielle_embarquee/Projet/dataset/dataset/images/train/000025.png"
    label_path = r"D:/jiangmengmeng/SE/Intelligence_artificielle_embarquee/Projet/dataset/dataset/labels/train/000025.txt"

    if os.path.exists(image_path) and os.path.exists(label_path):
        process_single_example(image_path, label_path)
    else:
        print("Test files not found. Please update the paths.")
        