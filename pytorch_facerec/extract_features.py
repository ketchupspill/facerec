import torch
from PIL import Image
from torchvision import transforms, models

# --- Step 3: Load and preprocess the image ---
img_path = "images/image1.jpg"
image = Image.open(img_path).convert("RGB")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

img_tensor = transform(image).unsqueeze(0)  # [1, 3, 224, 224]

# --- Step 4: Feed tensor to pretrained network ---
model = models.resnet18(pretrained=True)
model.eval()  # evaluation mode

with torch.no_grad():  # faster, no gradient calculation
    features = model(img_tensor)

print("Feature vector shape:", features.shape)
print("First 10 feature values:", features[0][:10])
