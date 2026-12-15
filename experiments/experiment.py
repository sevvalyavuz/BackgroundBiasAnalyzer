import pandas as pd
from PIL import Image


def _make_result_row(
    background_name,
    results,
    scores,
    original_label,
    original_confidence,
):
    new_top = results[0]["class"]
    new_confidence = results[0]["confidence"]
    original_class_score = scores[original_label]

    return {
        "Arka plan": background_name,
        "En yüksek tahmin": new_top,
        "En yüksek puan (%)": round(new_confidence * 100, 2),
        "Orijinal sınıf": original_label,
        "Orijinal sınıf puanı (%)": round(
            original_class_score * 100, 2
        ),
        "Orijinal sınıf puan değişimi (yüzde puan)": round(
            (original_class_score - original_confidence) * 100, 2
        ),
        "Tahmin değişti mi?": (
            "Hayır" if new_top == original_label else "Evet"
        ),
    }


def run_background_experiment(
    cutout,
    background_colors,
    original_label,
    original_confidence,
    vit_original_label,
    vit_original_confidence,
    resnet_predict_fn,
    vit_predict_fn,
    progress_callback=None,
):
    resnet_rows = []
    vit_rows = []
    total = len(background_colors)

    for index, (name, color) in enumerate(background_colors.items()):
        if progress_callback:
            progress_callback(
                index / total,
                f"Test ediliyor: {name} ({index + 1}/{total})",
            )

        test_background = Image.new("RGB", cutout.size, color)
        test_background.paste(
            cutout,
            mask=cutout.getchannel("A"),
        )

        resnet_results, resnet_scores = resnet_predict_fn(test_background)
        vit_results, vit_scores = vit_predict_fn(test_background)

        resnet_rows.append(
            _make_result_row(
                name,
                resnet_results,
                resnet_scores,
                original_label,
                original_confidence,
            )
        )
        vit_rows.append(
            _make_result_row(
                name,
                vit_results,
                vit_scores,
                vit_original_label,
                vit_original_confidence,
            )
        )

    if progress_callback:
        progress_callback(1.0, "Bütün arka plan testleri tamamlandı!")

    return pd.DataFrame(resnet_rows), pd.DataFrame(vit_rows)
