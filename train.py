import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image

# Disable decompression bomb limits for large hackathon images
Image.MAX_IMAGE_PIXELS = None

# ==========================================
# 1. Define the Simple CNN Model
# ==========================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        
        # First Convolutional Layer
        # Input channels: 3 (RGB), Output channels: 16, Filter size: 3x3
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        
        # MaxPooling reduces spatial dimensions by half (128x128 -> 64x64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Second Convolutional Layer
        # Input channels: 16, Output channels: 32, Filter size: 3x3
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        
        # MaxPooling reduces dimensions again (64x64 -> 32x32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully Connected Layer for Binary Classification
        # 32 channels * 32 height * 32 width = 32768 flattened features
        self.fc = nn.Linear(32 * 32 * 32, 2)
        
    def forward(self, x):
        # Pass through Layer 1
        x = self.pool1(self.relu1(self.conv1(x)))
        
        # Pass through Layer 2
        x = self.pool2(self.relu2(self.conv2(x)))
        
        # Flatten before sending to the fully connected layer
        x = x.view(x.size(0), -1)
        
        # Produce output logits
        x = self.fc(x)
        return x

if __name__ == '__main__':
    # ==========================================
    # 2. Define Preprocessing Operations
    # ==========================================
    transform = transforms.Compose([
        transforms.Resize((128, 128)), # Resize to required dimensions
        transforms.ToTensor()          # Convert to PyTorch Tensor
    ])

    # ==========================================
    # 3. Load the Custom Dataset
    # ==========================================
    data_dir = r"D:\MSc AIML\hackathon_dl\data"
    
    try:
        # ImageFolder automatically labels images based on their parent folder name
        dataset = datasets.ImageFolder(root=data_dir, transform=transform)
        print(f"Loaded dataset with {len(dataset)} images.")
        print(f"Classes mapping detected: {dataset.class_to_idx}")
        
        # DataLoader handles automatic batching and shuffling
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        # ==========================================
        # 4. Initialize Model, Loss, and Optimizer
        # ==========================================
        model = SimpleCNN()
        
        # CrossEntropyLoss is standard for classification (combines LogSoftmax and NLLLoss)
        criterion = nn.CrossEntropyLoss()
        
        # Adam Optimizer for adaptive learning rate
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        # ==========================================
        # 5. Train the Model
        # ==========================================
        epochs = 30
        print(f"\nStarting training for {epochs} epochs to achieve higher accuracy...")
        
        for epoch in range(epochs):
            running_loss = 0.0
            for images, labels in dataloader:
                # 1. Reset recorded gradients
                optimizer.zero_grad()
                
                # 2. Forward Pass: compute model predictions
                outputs = model(images)
                
                # 3. Compute the Loss
                loss = criterion(outputs, labels)
                
                # 4. Backward Pass: compute gradients
                loss.backward()
                
                # 5. Update Model Weights
                optimizer.step()
                
                running_loss += loss.item()
                
            average_loss = running_loss / len(dataloader)
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {average_loss:.4f}")

        # ==========================================
        # 6. Save the trained model
        # ==========================================
        torch.save(model.state_dict(), "model.pth")
        print("\nTraining completed! Model weights have been saved as 'model.pth'")
        
    except FileNotFoundError:
        print(f"Error: Dataset directory not found at {data_dir}")
        print("Please ensure the 'data' folder exists and has subfolders for each class (e.g., 'aesthetic/' and 'non_aesthetic/').")
