import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def make_gradcam_overlay(image, class_index, model, preprocess, device):
    """
    ResNet-50 layer4 son katmanındaki aktivasyon ve gradyanları
    kullanarak Grad-CAM üretir.
    """
    rgb_image = image.convert("RGB")
    tensor = preprocess(rgb_image).unsqueeze(0).to(device)

    activations = {}
    gradients = {}
    target_layer = model.layer4[-1]

    def forward_hook(module, inputs, output):
        activations["value"] = output

        def save_gradient(gradient):
            gradients["value"] = gradient

        output.register_hook(save_gradient)

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            output = model(tensor)
            score = output[0, class_index]
            score.backward()

        activation = activations["value"].detach()
        gradient = gradients["value"].detach()

        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=rgb_image.size[::-1],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0].cpu().numpy()
        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        red = np.clip(1.5 * cam, 0, 1)
        green = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1)
        blue = np.clip(1.5 - 4 * cam, 0, 1)

        heatmap_array = np.stack([red, green, blue], axis=-1)
        heatmap_array = (heatmap_array * 255).astype(np.uint8)
        heatmap_image = Image.fromarray(heatmap_array)

        overlay = Image.blend(rgb_image, heatmap_image, alpha=0.40)
        return heatmap_image, overlay

    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
