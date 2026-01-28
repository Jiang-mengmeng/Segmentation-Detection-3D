import torch
from torch.utils.data import Dataset, DataLoader        
from box_to_mask import KITTILabelProcessor
from torchvision import transforms
import cv2
import os
import numpy as np 
import matplotlib.pyplot as plt

class KITTIDataset(Dataset):
    def __init__(self, images_dir, labels_dir, transform=None, img_size=(512, 256)):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.img_size = img_size
        self.processor = KITTILabelProcessor(img_size[0], img_size[1])
        
        self.image_files = [f for f in os.listdir(images_dir) if f.endswith('.png')]
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_name)
        label_path = os.path.join(self.labels_dir, img_name.replace('.png', '.txt'))
        
        # Load and resize image
        image = cv2.imread(img_path)
        image = cv2.resize(image, self.img_size)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)  # HWC to CHW
            
        # Create segmentation mask
        objects = self.processor.parse_label_file(label_path)
        masks = self.processor.create_segmentation_mask(objects, (375, 1242))  # Original KITTI size
        
        # Convert masks to tensor (8 channels for 8 classes)
        mask_tensor = torch.from_numpy(masks.astype(np.float32))
        
        if self.transform:
            image = self.transform(image)

        return image, mask_tensor
       
def reverse_transform(inp):
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    inp = (inp * 255).astype(np.uint8)

    return inp

if __name__ == "__main__":
    print("Running dataset test...")
    
    trans = transforms.Compose([
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_set = KITTIDataset(
        images_dir='D:/jiangmengmeng/SE/Intelligence_artificielle_embarquee/Projet/dataset/dataset/images/train',
        labels_dir='D:/jiangmengmeng/SE/Intelligence_artificielle_embarquee/Projet/dataset/dataset/labels/train',
        transform=trans
    )
    
    test_loader = DataLoader(train_set, batch_size=4, shuffle=True, num_workers=0)

    # Get a batch of training data
    inputs, masks = next(iter(test_loader))

    print(f"Test batch shapes: {inputs.shape}, {masks.shape}")

    plt.imshow(reverse_transform(inputs[3]))
    plt.title("Dataset Test Visualization")
    plt.show()