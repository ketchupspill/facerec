import torch
from torchvision import models, transforms
from PIL import Image
import os
import pickle  # for saving/loading known faces

# --- Image preprocessing ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# --- Pretrained network ---
model = models.resnet18(pretrained=True)
model.eval()

# --- Load or initialize known faces ---
if os.path.exists("known_faces.pkl"):
    with open("known_faces.pkl", "rb") as f:
        known_faces = pickle.load(f)
else:
    known_faces = {}  # dictionary: name -> feature vector

# --- Function to get feature vector ---
def get_feature_vector(img_path):
    image = Image.open(img_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        features = model(tensor)
    return features.squeeze(0)  # remove batch dimension

# --- Function to compare faces ---
# def recognize_face(img_path, threshold=0.6):
#     new_vec = get_feature_vector(img_path)
#     for name, vec in known_faces.items():
#         similarity = torch.nn.functional.cosine_similarity(new_vec, vec, dim=0)
#         if similarity > threshold:
#             return name
#     return None

def recognize_face(feature_vec, threshold=0.6):
    for name, vec in known_faces.items():
        similarity = torch.nn.functional.cosine_similarity(feature_vec, vec, dim=0)
        if similarity > threshold:  # high similarity required
            return name  # DO NOT update yet
    return None


# --- Example usage ---
new_image_path = "images/image1.jpg"
name = recognize_face(new_image_path)

if name:
    print(f"Recognized as {name}")
else:
    new_name = "Alice"  # prompt user for name in real app
    known_faces[new_name] = get_feature_vector(new_image_path)
    with open("known_faces.pkl", "wb") as f:
        pickle.dump(known_faces, f)
    print(f"Added new face: {new_name}")

