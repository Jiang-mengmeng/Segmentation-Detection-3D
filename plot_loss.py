import torch
import matplotlib.pyplot as plt
import os

# --- Configuration ---
# Change this path to the checkpoint file you want to inspect
CHECKPOINT_PATH = 'saved_models/final_model.pth' 

# You can also change this to 'saved_models_10/final_model.pth' 
# or 'saved_models_20/final_model.pth' to see their plots.

OUTPUT_PLOT_FILE = 'saved_models/loss_curve_60.png'
# ---------------------

def plot_loss_curve(checkpoint_path):
    """
    Loads a PyTorch checkpoint and plots the training and validation loss
    curves stored in the 'history' dictionary.
    """
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: File not found at {checkpoint_path}")
        return

    print(f"Loading history from: {checkpoint_path}...")
    
    # Load checkpoint. 
    # map_location='cpu' ensures it loads even if you're not on a CUDA machine.
    # weights_only=True is the new, safer default you added.
    try:
        checkpoint = torch.load(checkpoint_path)
    except Exception as e:
        print(f"Error loading file. It might be corrupt or not a weights_only file.")
        print("Try loading with weights_only=False if you trust the source.")
        print(f"Original error: {e}")
        return
    
    # Check if 'history' key exists
    if 'history' not in checkpoint:
        print(f"Error: 'history' key not found in {checkpoint_path}.")
        print("Please ensure your training.py script saves the 'history' dict.")
        return

    history = checkpoint['history']
    
    # Check for 'train_loss' and 'val_loss' keys
    if 'train_loss' not in history or 'val_loss' not in history:
        print("Error: 'history' dictionary is missing 'train_loss' or 'val_loss'.")
        return

    train_loss = history['train_loss']
    val_loss = history['val_loss']
    epochs = range(1, len(train_loss) + 1)

    print(f"Found {len(epochs)} epochs of training data.")
    print(f"Final Training Loss: {train_loss[-1]:.4f}")
    print(f"Final Validation Loss: {val_loss[-1]:.4f}")
    
    # --- Plotting ---
    plt.figure(figsize=(12, 7))
    plt.plot(epochs, train_loss, 'b-o', label='Training Loss')
    plt.plot(epochs, val_loss, 'r-o', label='Validation Loss')
    plt.title(f'Training and Validation Loss ({checkpoint_path})')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Save and show the plot
    plt.savefig(OUTPUT_PLOT_FILE)
    print(f"Plot saved to {OUTPUT_PLOT_FILE}")
    plt.show()

if __name__ == "__main__":
    plot_loss_curve(CHECKPOINT_PATH)