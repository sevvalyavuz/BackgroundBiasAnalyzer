import torch
import torch.nn.functional as F


def _predict(image, model, preprocess, categories, device):
    tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.inference_mode():
        output = model(tensor)
        probabilities = F.softmax(output, dim=1)[0]

    scores, indices = torch.topk(probabilities, 3)

    results = [
        {
            "class": categories[index.item()],
            "confidence": score.item(),
        }
        for index, score in zip(indices, scores)
    ]

    all_scores = {
        categories[i]: probabilities[i].item()
        for i in range(len(categories))
    }

    return results, all_scores


def predict_resnet(image, model, preprocess, categories, device):
    return _predict(image, model, preprocess, categories, device)


def predict_vit(image, model, preprocess, categories, device):
    return _predict(image, model, preprocess, categories, device)
