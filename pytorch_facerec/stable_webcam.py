import cv2
import torch
from torchvision import models, transforms
from PIL import Image
import pickle
import os

# --- Pretrained network ---
model = models.resnet18(pretrained=True)
model.eval()

# --- Transforms ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# --- Load known faces ---
if os.path.exists("known_faces.pkl"):
    with open("known_faces.pkl", "rb") as f:
        known_faces = pickle.load(f)
else:
    known_faces = {}

# --- Functions ---
def get_feature_vector(pil_image):
    tensor = transform(pil_image).unsqueeze(0)
    with torch.no_grad():
        features = model(tensor)
    return features.squeeze(0)

def recognize_face(feature_vec, threshold=0.5):
    for name, vec in known_faces.items():
        similarity = torch.nn.functional.cosine_similarity(feature_vec, vec, dim=0)
        if similarity > threshold:
            # Update stored vector for stability
            alpha = 0.3
            known_faces[name] = alpha * feature_vec + (1-alpha) * vec
            return name
    return None

# --- Initialize webcam and face detector ---
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Crop the face
        face_img = frame[y:y+h, x:x+w]
        pil_face = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        
        # Average over multiple frames for stability
        features_list = [get_feature_vector(pil_face) for _ in range(3)]
        avg_features = torch.stack(features_list).mean(dim=0)

        name = recognize_face(avg_features)
        if name is None:
            # Ask for name once for new face
            # new_name = f"Person_{len(known_faces)+1}"
            # known_faces[new_name] = avg_features
            # with open("known_faces.pkl", "wb") as f:
            #     pickle.dump(known_faces, f)
            # name = new_name

            if name is None:
                new_name = f"Person_{len(known_faces)+1}"
                known_faces[new_name] = avg_features  # store new face
                with open("known_faces.pkl", "wb") as f:
                    pickle.dump(known_faces, f)
                name = new_name


        # Draw rectangle and name
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0,255,0), 2)

    cv2.imshow("Stable Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
