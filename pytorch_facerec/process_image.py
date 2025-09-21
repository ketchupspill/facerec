from PIL import Image
import torch
from torchvision import transforms

# 1️⃣ Load image
img_path = "images/image1.jpg"
image = Image.open(img_path).convert("RGB")  # make sure it's 3 color channels

# 2️⃣ Define transforms (resize, convert to tensor, normalize)
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # resize to 224x224 pixels
    transforms.ToTensor(),          # convert to PyTorch tensor
    transforms.Normalize(           # normalize like a pretrained model expects
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 3️⃣ Apply transforms
img_tensor = transform(image)

# 4️⃣ Add a batch dimension (PyTorch expects [batch, channels, height, width])
img_tensor = img_tensor.unsqueeze(0)

print("Image tensor shape:", img_tensor.shape)
