
from pathlib import Path

import pandas as pd
from PIL import Image
from rembg import remove

from processing.background import create_background, calculate_mask_diagnostics


def _make_dataset_result_row(
    image_path,
    image_id,
    true_label,
    background_name,
    original_results,
    original_scores,
    altered_results,
    altered_scores,
    true_category,
    mask_diagnostics,
):
    original_top = original_results[0]["class"]
    altered_top = altered_results[0]["class"]

    original_true_confidence = original_scores[true_category]
    altered_true_confidence = altered_scores[true_category]

    original_top_confidence = original_scores[original_top]
    altered_original_top_confidence = altered_scores[original_top]

    return {
        "Görsel ID": image_id,
        "Görsel": Path(image_path).name,
        "Gerçek sınıf": true_label,
        "Arka plan": background_name,
        **mask_diagnostics,

        "Orijinal tahmin": original_top,
        "Yeni tahmin": altered_top,

        "Orijinal tahmin doğru mu?": original_top == true_category,
        "Yeni tahmin doğru mu?": altered_top == true_category,

        "Tahmin değişti mi?": original_top != altered_top,

        "Orijinal güven (%)": round(
            original_top_confidence * 100, 2
        ),

        "Yeni güven (%)": round(
            altered_results[0]["confidence"] * 100, 2
        ),

        "Gerçek sınıfın orijinal güveni (%)": round(
            original_true_confidence * 100, 2
        ),

        "Gerçek sınıfın yeni güveni (%)": round(
            altered_true_confidence * 100, 2
        ),

        "Gerçek sınıf güven düşüşü (yüzde puan)": round(
            (original_true_confidence - altered_true_confidence) * 100,
            2,
        ),

        "Orijinal tahmin güven düşüşü (yüzde puan)": round(
            (original_top_confidence - altered_original_top_confidence)
            * 100,
            2,
        ),
    }


def run_dataset_experiment(
    samples,
    background_colors,
    resnet_model,
    resnet_preprocess,
    resnet_categories,
    vit_model,
    vit_preprocess,
    vit_categories,
    device,
    rembg_session,
    samples_per_class=None,
    progress_callback=None,
):
    resnet_rows = []
    vit_rows = []
    skipped_rows = []

    total = len(samples)

    for index, sample in enumerate(samples):

        image_path = sample["image_path"]
        true_label = sample["label"]
        imagenet_index = sample["imagenet_index"]
        image_id = sample["image_id"]

        try:
            with Image.open(image_path) as opened_image:
                image = opened_image.convert("RGB")

            # Gerçek etiketin ImageNet kategori karşılığı
            resnet_true_category = resnet_categories[imagenet_index]
            vit_true_category = vit_categories[imagenet_index]

            # Orijinal görüntü tahminleri
            from models.predictor import predict_resnet, predict_vit

            resnet_original_results, resnet_original_scores = (
                predict_resnet(
                    image,
                    resnet_model,
                    resnet_preprocess,
                    resnet_categories,
                    device,
                )
            )

            vit_original_results, vit_original_scores = predict_vit(
                image,
                vit_model,
                vit_preprocess,
                vit_categories,
                device,
            )

            # Arka planı kaldır
            cutout = remove(
                image,
                session=rembg_session,
            ).convert("RGBA")
            mask_diagnostics = calculate_mask_diagnostics(cutout)

            # Her görselin sonuçlarını önce geçici listelerde tut.
            image_resnet_rows = []
            image_vit_rows = []

            for background_name, color in background_colors.items():

                test_background = create_background(cutout, color)

                # ResNet tahmini
                resnet_results, resnet_scores = predict_resnet(
                    test_background,
                    resnet_model,
                    resnet_preprocess,
                    resnet_categories,
                    device,
                )

                image_resnet_rows.append(
                    _make_dataset_result_row(
                        image_path,
                        image_id,
                        true_label,
                        background_name,
                        resnet_original_results,
                        resnet_original_scores,
                        resnet_results,
                        resnet_scores,
                        resnet_true_category,
                        mask_diagnostics,
                    )
                )

                # ViT tahmini
                vit_results, vit_scores = predict_vit(
                    test_background,
                    vit_model,
                    vit_preprocess,
                    vit_categories,
                    device,
                )

                image_vit_rows.append(
                    _make_dataset_result_row(
                        image_path,
                        image_id,
                        true_label,
                        background_name,
                        vit_original_results,
                        vit_original_scores,
                        vit_results,
                        vit_scores,
                        vit_true_category,
                        mask_diagnostics,
                    )
                )

            # Altı arka planın tamamı başarılıysa sonuçları kaydet.
            resnet_rows.extend(image_resnet_rows)
            vit_rows.extend(image_vit_rows)

        except Exception as error:
            skipped_rows.append({
                "Görsel ID": image_id,
                "Görsel": Path(image_path).name,
                "Gerçek sınıf": true_label,
                "Hata": str(error),
            })

        if progress_callback:
            progress_callback(
                (index + 1) / total,
                f"Görsel işleniyor: {index + 1}/{total}",
            )

    resnet_df = pd.DataFrame(resnet_rows)
    vit_df = pd.DataFrame(vit_rows)
    skipped_df = pd.DataFrame(skipped_rows)

    return resnet_df, vit_df, skipped_df
