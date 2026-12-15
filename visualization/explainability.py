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



import math


def make_attention_rollout_overlay(image, model, preprocess, device):
    """
    ViT-B/16 Transformer katmanlarındaki attention ağırlıklarını
    kullanarak Attention Rollout haritası oluşturur.
    """

    rgb_image = image.convert("RGB")
    tensor = preprocess(rgb_image).unsqueeze(0).to(device)

    attention_maps = []
    original_forwards = []

    # ViT'nin Transformer encoder katmanları
    attention_modules = [
        block.self_attention
        for block in model.encoder.layers
    ]

    try:
        # Attention ağırlıklarını elde etmek için
        # need_weights=False değerini geçici olarak değiştiriyoruz.
        for attention_module in attention_modules:

            original_forward = attention_module.forward
            original_forwards.append(
                (attention_module, original_forward)
            )

            def forward_with_weights(
                *args,
                _original=original_forward,
                **kwargs
            ):
                kwargs["need_weights"] = True
                kwargs["average_attn_weights"] = False

                output, weights = _original(*args, **kwargs)

                attention_maps.append(weights.detach())

                return output, weights

            attention_module.forward = forward_with_weights

        # Tahmin sırasında gradyan hesaplamaya gerek yok.
        with torch.no_grad():
            model(tensor)

        # Katmanlardaki attention matrislerini birleştir.
        num_tokens = attention_maps[0].shape[-1]

        rollout = torch.eye(
            num_tokens,
            device=device
        ).unsqueeze(0)

        for attention in attention_maps:
            attention = attention.mean(dim=1)

            identity = torch.eye(
                num_tokens,
                device=device
            ).unsqueeze(0)

            attention = attention + identity

            attention = attention / attention.sum(
                dim=-1,
                keepdim=True
            )

            rollout = torch.bmm(attention, rollout)

        # CLS token'ın görüntü patch'lerine dikkatini al.
        mask = rollout[0, 0, 1:]

        # Patch sayısından kare görüntü boyutunu hesapla.
        grid_size = int(math.sqrt(mask.numel()))

        if grid_size * grid_size != mask.numel():
            raise ValueError("ViT patch sayısı kare bir ızgara oluşturmuyor.")

        mask = mask.reshape(1, 1, grid_size, grid_size)

        # Dikkat haritasını orijinal görüntü boyutuna getir.
        mask = F.interpolate(
            mask,
            size=(rgb_image.height, rgb_image.width),
            mode="bilinear",
            align_corners=False,
        )

        mask = mask[0, 0].cpu().numpy()

        mask_min = mask.min()
        mask_max = mask.max()

        if mask_max > mask_min:
            mask = (mask - mask_min) / (mask_max - mask_min)
        else:
            mask = np.zeros_like(mask)

        # Renkli heatmap oluştur.
        red = np.clip(1.5 * mask, 0, 1)
        green = np.clip(1.5 - np.abs(4 * mask - 3), 0, 1)
        blue = np.clip(1.5 - 4 * mask, 0, 1)

        heatmap_array = np.stack(
            [red, green, blue],
            axis=-1
        )

        heatmap_array = (heatmap_array * 255).astype(np.uint8)

        heatmap_image = Image.fromarray(heatmap_array)

        overlay = Image.blend(
            rgb_image,
            heatmap_image,
            alpha=0.40
        )

        return heatmap_image, overlay

    finally:
        # Modelin orijinal attention fonksiyonlarını geri yükle.
        for attention_module, original_forward in original_forwards:
            attention_module.forward = original_forward

