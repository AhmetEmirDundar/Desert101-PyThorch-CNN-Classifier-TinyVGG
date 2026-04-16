from model_builder import  Desert101Model
import torch
from pathlib import Path
import torchvision
from torchvision import transforms

ModelSavePath = 'models/DesertClassifier.pth'

loaded_model = Desert101Model(
    input_shape=3,
    hidden_unit=64,
    output_shape=4
)

loaded_model.load_state_dict(torch.load(ModelSavePath))

data_path = Path('data')
single_img_path = data_path / 'desert101/sample_img.jpg'

single_img = torchvision.io.read_image(str(single_img_path)).type(torch.float32) /255.0

single_img_transform = transforms.Compose([
    transforms.Resize(size=(64,64))
])
single_img = single_img_transform(single_img)

single_img = single_img.unsqueeze(dim=0)

loaded_model.eval()
with torch.inference_mode():
    logits = loaded_model(single_img)
    probs = torch.softmax(logits, dim=1)
    pred_idx = probs.argmax(dim=1).item()

print("Predicted class:", pred_idx)