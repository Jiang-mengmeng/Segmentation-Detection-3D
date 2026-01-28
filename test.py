import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
import cv2
from dataset import KITTIDataset, reverse_transform
from model import ResNetUNet
from box_to_mask import KITTILabelProcessor

def main_test():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- CALIBRATION CONFIGURATION ---
    # Based on P2 from 000025.txt and resize 1242x375 -> 512x256
    # fx_orig = 721.54, cx_orig = 609.56
    # fy_orig = 721.54, cy_orig = 172.85
    
    FX_NEW = 721.54 * (512 / 1242) # ~297.45
    CX_NEW = 609.56 * (512 / 1242) # ~251.28
    FY_NEW = 721.54 * (256 / 375)  # ~492.65 (Note: Different scaling for Y!)
    CY_NEW = 172.85 * (256 / 375)  # ~118.01

    model = ResNetUNet(n_class=8).to(device)
    
    # --- Load Model Weights ---
    print("Loading saved model...")
    try:
        checkpoint = torch.load('saved_models/final_model.pth', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
    except FileNotFoundError:
        print("Error: 'saved_models/final_model.pth' not found.")
        print("Please make sure you have trained the model and the file exists.")
        return
    except KeyError:
        print("Error: 'model_state_dict' key not found in the checkpoint.")
        print("The model file might be corrupt or saved incorrectly.")
        return
        
    model.eval() # Set model to evaluation mode
    print("Model loaded successfully.")

    # --- Load Test Data ---
    trans = transforms.Compose([
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    BATCH_SIZE = 3 

    test_set = KITTIDataset(
            images_dir='D:/jiangmengmeng/SE/Intelligence_artificielle_embarquee/Projet/dataset/dataset/images/test',
            labels_dir='D:/jiangmengmeng/SE/Intelligence_artificielle_embarquee/Projet/dataset/dataset/labels/test',
            transform=trans
        )
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # --- Get a Batch and Predict ---
    try:
        inputs, masks = next(iter(test_loader))
    except StopIteration:
        print("Error: Test dataset is empty or could not be loaded.")
        return
        
    inputs = inputs.to(device)
    masks = masks.to(device) # Shape: (B, 8, H, W)

    # Run prediction
    # Use torch.no_grad() to save memory and speed up
    with torch.no_grad():
        pred = model(inputs)
        # Convert logits to probabilities (0.0 to 1.0)
        pred = F.sigmoid(pred) 
    
    # Move all data to CPU and NumPy for visualization
    pred_numpy = pred.data.cpu().numpy() # Shape: (3, 8, 256, 512)
    inputs_numpy = inputs.data.cpu()
    masks_numpy = masks.data.cpu().numpy() # Shape: (3, 8, 256, 512)

    print(f"Prediction shape: {pred_numpy.shape}")

    # --- Visualize Results ---
    
    # Initialize processor with our calculated calibration values
    # fx=297.45, cx=251.28 (Derived from P2 in 000025.txt for 512px width)
    processor = KITTILabelProcessor(img_width=512, img_height=256, fx=FX_NEW, cx=CX_NEW, fy=FY_NEW, cy=CY_NEW)
    
    # Set a threshold to convert probabilities (0.0-1.0) to a binary mask (True/False)
    threshold = 0.5
    
    # Create a 3x3 plot (Batch size x 3 columns)
    fig, axes = plt.subplots(BATCH_SIZE, 3, figsize=(15, BATCH_SIZE * 5))
    
    # --- Visualization Loop ---
    print("\n" + "="*60)
    print(f"    3D DETECTION RESULTS (Estimation)")
    print("="*60)

    for i in range(BATCH_SIZE):
        # --- Column 1: Input Image ---
        # Reverse the normalization for display
        img = reverse_transform(inputs_numpy[i])
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"Input Image {i}")
        axes[i, 0].axis('off')

        # --- Column 2: True Mask ---
        # Convert the (8, H, W) float tensor to a boolean mask
        true_mask_bool = masks_numpy[i].astype(bool)
        # Use your function to create the color mask
        true_mask_vis = processor.create_combined_mask_image(true_mask_bool)
        # Convert BGR (from OpenCV in processor) to RGB (for Matplotlib)
        axes[i, 1].imshow(cv2.cvtColor(true_mask_vis, cv2.COLOR_BGR2RGB))
        axes[i, 1].set_title(f"True Mask {i}")
        axes[i, 1].axis('off')

        # --- Column 3: Predicted Mask ---
        # Convert the (8, H, W) probability array to a boolean mask using the threshold
        pred_mask_bool = (pred_numpy[i] > threshold)
        # Use your function to create the color mask
        pred_mask_vis = processor.create_combined_mask_image(pred_mask_bool)
        # Convert BGR to RGB
        axes[i, 2].imshow(cv2.cvtColor(pred_mask_vis, cv2.COLOR_BGR2RGB))
        axes[i, 2].set_title(f"Predicted Mask {i}")
        axes[i, 2].axis('off')

        # Text Output
        print(f"\n--- Image {i} Analysis ---")
        found_any = False
        
        for class_name, class_idx in processor.class_indices.items():
            if class_name == 'DontCare': continue
            
            # Extract specific class mask
            class_mask = pred_mask_bool[class_idx]
            
            # Use NEW function for 3D calculation
            objects_list = processor.calculate_3d_properties(class_mask, class_name)
            
            if objects_list:
                found_any = True
                for j, props in enumerate(objects_list):
                    print(f"Detected {class_name} ({j+1}):")
                    print(f"  [2D] Box: {props['w_px']:.0f}x{props['h_px']:.0f} px")
                    print(f"  [3D] Loc (x,y,z): ({props['x_est']:.2f}, {props['y_est']:.2f}, {props['z_est']:.2f}) m"
                          f" | Azimuth: {props['angle_deg']:.1f}°") # the Observation Angle : the angle to the object in the bird's-eye view
                    # Note: Y ~ 1.65m indicates ground plane correctly detected
                    
        if not found_any:
            print("No objects detected.")

    plt.tight_layout()
    plt.savefig("test_prediction.png")
    print("Saved prediction visualization to 'test_prediction.png'")
    plt.show()

if __name__ == "__main__":
    main_test()