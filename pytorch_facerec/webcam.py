import cv2
import torch
from torchvision import models, transforms
from PIL import Image
import pickle

# --- Pretrained network and transforms ---
model = models.resnet18(pretrained=True)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# --- Load known faces ---
with open("known_faces.pkl", "rb") as f:
    known_faces = pickle.load(f)

# --- Functions ---
def get_feature_vector(pil_image):
    tensor = transform(pil_image).unsqueeze(0)
    with torch.no_grad():
        features = model(tensor)
    return features.squeeze(0)

def recognize_face(pil_image, threshold=0.6):
    new_vec = get_feature_vector(pil_image)
    for name, vec in known_faces.items():
        similarity = torch.nn.functional.cosine_similarity(new_vec, vec, dim=0)
        if similarity > threshold:
            return name
    return None

# --- Open webcam ---
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Convert frame to PIL for PyTorch
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    # Recognize face
    name = recognize_face(pil_image)
    display_name = name if name else "Unknown"
    
    
    # Display result
    cv2.putText(frame, display_name, (50,50), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,255,0), 2, cv2.LINE_AA)
    cv2.imshow("Face Recognition", frame)
    
    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
