from fastapi import UploadFile, File, FastAPI, HTTPException
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image


class CheckCifar100(nn.Module):
  def __init__(self):
    super().__init__()

    self.first = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),


        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128 * 8 * 8, 256),
        nn.ReLU(),
        nn.Linear(256, 100)
    )
  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


app = FastAPI()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckCifar100().to(device)
model.eval()
model.load_state_dict(torch.load("cifar100.pth", map_location=device))

classes = {
    0: "beaver", 1: "dolphin", 2: "otter", 3: "seal", 4: "whale",
    5: "aquarium fish", 6: "flatfish", 7: "ray", 8: "elephant", 9: "trout",
    10: "orchids", 11: "poppies", 12: "roses", 13: "sunflowers", 14: "tulips",
    15: "bottles", 16: "bowls", 17: "cans", 18: "cups", 19: "plates",
    20: "oak", 21: "mushrooms", 22: "oranges", 23: "pears", 24: "sweet peppers",
    25: "clock", 26: "computer keyboard", 27: "lamp", 28: "telephone", 29: "television",
    30: "bed", 31: "chair", 32: "couch", 33: "table", 34: "wardrobe",
    35: "bee", 36: "beetle", 37: "butterfly", 38: "caterpillar", 39: "cockroach",
    40: "bear", 41: "leopard", 42: "lion", 43: "tiger", 44: "wolf",
    45: "bridge", 46: "castle", 47: "house", 48: "road", 49: "skyscraper",
    50: "cloud", 51: "forest", 52: "mountain", 53: "plain", 54: "sea",
    55: "camel", 56: "cattle", 57: "chimpanzee", 58: "tank", 59: "kangaroo",
    60: "fox", 61: "porcupine", 62: "possum", 63: "raccoon", 64: "shark",
    65: "crab", 66: "lobster", 67: "snail", 68: "spider", 69: "worm",
    70: "baby", 71: "boy", 72: "girl", 73: "man", 74: "woman",
    75: "crocodile", 76: "dinosaur", 77: "lizard", 78: "snake", 79: "turtle",
    80: "hamster", 81: "mouse", 82: "rabbit", 83: "shrew", 84: "squirrel",
    85: "maple", 86: "apple", 87: "palm", 88: "pine", 89: "willow",
    90: "bicycle", 91: "bus", 92: "motorcycle", 93: "pickup truck", 94: "train",
    95: "lawn-mower", 96: "rocket", 97: "streetcar", 98: "skunk", 99: "tractor"
}


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        image = await file.read()

        if not image:
            raise HTTPException(status_code=400, detail="Файл жок")

        img = Image.open(io.BytesIO(image)).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_tensor)
            pred = output.argmax(dim=1).item()

        return {"Answer": classes[pred]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)