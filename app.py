import streamlit as st
import torch
from torchvision import transforms
from PIL import Image

# Import the model architecture from our training script
from train import SimpleCNN

# ==========================================
# 1. Set up the Streamlit interface
# ==========================================
st.set_page_config(page_title="Image Classifier", page_icon="🖼️")
st.title("🖼️ Aesthetic Image Classifier")
st.write("Upload an image to predict whether it is aesthetic or non-aesthetic!")

# ==========================================
# 2. Upload the Image
# ==========================================
uploaded_file = st.file_uploader("Choose an image file...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read and display the uploaded image
    # We convert to "RGB" to remove any potential alpha (transparency) channels
    image = Image.open(uploaded_file).convert("RGB") 
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    st.write("Running AI model...")

    # ==========================================
    # 3. Apply the SAME preprocessing as training
    # ==========================================
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])
    
    # Preprocess the image and add a batch dimension (B, C, H, W) -> (1, 3, 128, 128)
    input_tensor = transform(image).unsqueeze(0) 

    # ==========================================
    # 4. Load the saved model
    # ==========================================
    model = SimpleCNN()
    
    try:
        # Load the trained model weights. 
        # map_location='cpu' ensures it works even if you don't have a GPU in the app environment
        model.load_state_dict(torch.load("model.pth", map_location=torch.device('cpu')))
        
        # Set the model to evaluation mode (disables dropout/batchnorm training behavior if present)
        model.eval() 
        
        # The class order matches the alphabetical folder names in 'data/'
        # Update these if your folders are named differently!
        classes = ["aesthetic", "non_aesthetic"]
        
        # ==========================================
        # 5. Make the Prediction
        # ==========================================
        with torch.no_grad(): # Disable gradients for faster & memory-efficient inference
            output = model(input_tensor)
            
            # Find the class index with the highest probability
            _, predicted_idx = torch.max(output, 1)
            prediction = classes[predicted_idx.item()]
            
        # ==========================================
        # 6. Display the prediction clearly
        # ==========================================
        st.success(f"### The Model Predicts: **{prediction.upper()}**")
        
    except FileNotFoundError:
        st.error("⚠️ Error: 'model.pth' not found. Please run `train.py` first to train and save the model.")
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
