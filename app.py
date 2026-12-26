import hashlib
from io import BytesIO

import pandas as pd
import streamlit as st
import torch
from PIL import Image
from rembg import remove

from models.model_loader import (
    get_device,
    load_resnet_model,
    load_vit_model,
    load_rembg_session,
)
from models.predictor import predict_resnet, predict_vit
from processing.background import BACKGROUND_COLORS, create_background
from experiments.experiment import run_background_experiment
from experiments.dataset_loader import IMAGENETTE_LABELS, load_imagenette_samples
from experiments.dataset_experiment import run_dataset_experiment
from experiments.metrics import (
    calculate_model_metrics,
    calculate_background_metrics,
    calculate_class_metrics,
    calculate_bootstrap_metrics,
    calculate_paired_bootstrap_metrics,
    calculate_background_paired_bootstrap_metrics,
    calculate_class_paired_bootstrap_metrics,
    calculate_stratified_bootstrap_metrics,
    calculate_stratified_paired_bootstrap_metrics,
    calculate_stratified_background_paired_bootstrap_metrics,
    calculate_background_max_t_bootstrap_metrics,
)
from visualization.explainability import (
    make_gradcam_overlay,
    make_attention_rollout_overlay,
)


DATASET_CONFIDENCE_COLUMN_CONFIG = {
    column: st.column_config.NumberColumn(format="%.2f")
    for column in (
        "Orijinal güven (%)",
        "Yeni güven (%)",
        "Gerçek sınıfın orijinal güveni (%)",
        "Gerçek sınıfın yeni güveni (%)",
        "Gerçek sınıf güven düşüşü (yüzde puan)",
        "Orijinal tahmin güven düşüşü (yüzde puan)",
    )
}


@st.cache_data(show_spinner=False)
def _load_mask_audit_samples(dataset_path):
    return load_imagenette_samples(
        dataset_path,
        samples_per_class=2,
        seed=42,
    )


@st.cache_data(show_spinner=False)
def _cached_mask_audit_cutout(image_bytes, _rembg_session):
    with Image.open(BytesIO(image_bytes)) as opened_image:
        image = opened_image.convert("RGB")

    return remove(image, session=_rembg_session).convert("RGBA")


# --------------------------------------------------
# 1. SAYFA AYARLARI VE MODELLER
# --------------------------------------------------

st.set_page_config(
    page_title="Background Bias Analyzer",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Background Bias Analyzer")
st.write(
    "Görüntü sınıflandırma modelinin arka plan "
    "değişikliğinden nasıl etkilendiğini incele."
)

device = get_device()

with st.spinner("ResNet-50 modeli hazırlanıyor..."):
    model, preprocess, categories = load_resnet_model(device)

with st.spinner("Vision Transformer modeli hazırlanıyor..."):
    vit_model, vit_preprocess, vit_categories = load_vit_model(device)

if device.type == "cuda":
    st.success(f"GPU aktif: {torch.cuda.get_device_name(0)}")
else:
    st.info("CPU modu aktif.")


# --------------------------------------------------
# IMAGENETTE ÇOKLU GÖRSEL DENEYİ
# --------------------------------------------------

st.divider()
st.header("Imagenette veri seti ile çoklu görsel deneyi")

st.write(
    "Imagenette veri setinden seçilen görseller üzerinde "
    "ResNet-50 ve ViT modellerinin arka plan değişikliğine "
    "verdikleri tepkileri karşılaştır."
)

samples_per_class = st.selectbox(
    "Her sınıftan kaç görsel test edilsin?",
    options=[1, 2, 5, 10],
    index=3,
)

if st.button("Imagenette deneyini başlat", type="primary"):

    try:
        samples = load_imagenette_samples(
            "dataset/imagenette2-320",
            samples_per_class=samples_per_class,
            seed=42,
        )

        progress = st.progress(0)
        status = st.empty()

        with st.spinner("Imagenette deneyi çalışıyor..."):

            rembg_session = load_rembg_session()

            resnet_df, vit_df, skipped_df = run_dataset_experiment(
                samples=samples,
                background_colors=BACKGROUND_COLORS,
                resnet_model=model,
                resnet_preprocess=preprocess,
                resnet_categories=categories,
                vit_model=vit_model,
                vit_preprocess=vit_preprocess,
                vit_categories=vit_categories,
                device=device,
                rembg_session=rembg_session,
                progress_callback=lambda fraction, message: (
                    progress.progress(fraction),
                    status.write(message),
                ),
            )

        st.session_state["dataset_experiment_results"] = {
            "resnet": resnet_df,
            "vit": vit_df,
            "skipped": skipped_df,
        }

        st.success("Imagenette deneyi tamamlandı!")

    except Exception as error:
        st.error(f"Imagenette deneyi başarısız: {error}")


if "dataset_experiment_results" in st.session_state:

    results = st.session_state["dataset_experiment_results"]

    resnet_df = results["resnet"]
    vit_df = results["vit"]
    skipped_df = results["skipped"]

    st.subheader("Deney özeti")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Başarılı görsel",
        resnet_df["Görsel ID"].nunique(),
    )

    col2.metric(
        "Atlanan görsel",
        len(skipped_df),
    )

    col3.metric(
        "ResNet-50 test",
        len(resnet_df),
    )

    col4.metric(
        "ViT-B/16 test",
        len(vit_df),
    )

    col5.metric(
        "Toplam başarılı test",
        len(resnet_df) + len(vit_df),
    )

    st.subheader("ResNet-50 sonuçları")
    st.dataframe(
        resnet_df,
        hide_index=True,
        width="stretch",
        column_config=DATASET_CONFIDENCE_COLUMN_CONFIG,
    )

    st.subheader("ViT-B/16 sonuçları")
    st.dataframe(
        vit_df,
        hide_index=True,
        width="stretch",
        column_config=DATASET_CONFIDENCE_COLUMN_CONFIG,
    )

    st.subheader("Görsel başına maske tanıları")
    mask_diagnostics_df = (
        resnet_df[
            [
                "Görsel ID",
                "Görsel",
                "Gerçek sınıf",
                "Ön plan oranı (%)",
                "Yarı saydam piksel oranı (%)",
            ]
        ]
        .drop_duplicates(subset=["Görsel ID"])
        .reset_index(drop=True)
    )
    st.dataframe(mask_diagnostics_df, hide_index=True, width="stretch")

    # -----------------------------------------------
    # MODEL PERFORMANS METRİKLERİ
    # --------------------------------------------------

    st.divider()
    st.header("Model performans metrikleri")

    resnet_metrics = calculate_model_metrics(resnet_df)
    vit_metrics = calculate_model_metrics(vit_df)

    metrics_df = pd.DataFrame(
        [resnet_metrics, vit_metrics],
        index=["ResNet-50", "ViT-B/16"],
    )

    st.subheader("Genel performans karşılaştırması")
    st.dataframe(metrics_df, width="stretch")

    st.subheader("Arka plan rengine göre sonuçlar")

    st.write("**ResNet-50**")
    st.dataframe(
        calculate_background_metrics(resnet_df),
        hide_index=True,
        width="stretch",
    )

    st.write("**ViT-B/16**")
    st.dataframe(
        calculate_background_metrics(vit_df),
        hide_index=True,
        width="stretch",
    )

    # --------------------------------------------------
    # ARKA PLAN ETKİSİ GRAFİKLERİ
    # --------------------------------------------------

    st.divider()
    st.header("Arka plan değişikliğinin modellere etkisi")

    resnet_background_metrics = calculate_background_metrics(resnet_df)
    vit_background_metrics = calculate_background_metrics(vit_df)

    st.subheader("ResNet-50")

    st.write("Arka plan rengine göre doğruluk ve tahmin kararsızlığı:")
    st.bar_chart(
        resnet_background_metrics.set_index("Arka plan")[
            ["Accuracy (%)", "Instability (%)"]
        ]
    )

    st.write("Gerçek sınıf güvenindeki ortalama değişim:")
    st.bar_chart(
        resnet_background_metrics.set_index("Arka plan")[
            ["Ortalama güven düşüşü (pp)"]
        ]
    )

    st.subheader("ViT-B/16")

    st.write("Arka plan rengine göre doğruluk ve tahmin kararsızlığı:")
    st.bar_chart(
        vit_background_metrics.set_index("Arka plan")[
            ["Accuracy (%)", "Instability (%)"]
        ]
    )

    st.write("Gerçek sınıf güvenindeki ortalama değişim:")
    st.bar_chart(
        vit_background_metrics.set_index("Arka plan")[
            ["Ortalama güven düşüşü (pp)"]
        ]
    )

    # --------------------------------------------------
    # SINIF BAZLI ANALİZ
    # --------------------------------------------------

    st.divider()
    st.header("Sınıf bazında model analizi")

    st.write(
        "Her sınıfta arka plan değişikliğinin model doğruluğuna, "
        "tahmin kararlılığına ve gerçek sınıf güvenine etkisi."
    )

    resnet_class_metrics = calculate_class_metrics(resnet_df)
    vit_class_metrics = calculate_class_metrics(vit_df)

    st.subheader("ResNet-50 sınıf bazlı sonuçları")
    st.dataframe(
        resnet_class_metrics,
        hide_index=True,
        width="stretch",
    )

    st.subheader("ViT-B/16 sınıf bazlı sonuçları")
    st.dataframe(
        vit_class_metrics,
        hide_index=True,
        width="stretch",
    )
    # --------------------------------------------------
    # SINIF BAZLI GRAFİKLER
    # --------------------------------------------------
    st.divider()
    st.header("Sınıflara göre model davranışlarının karşılaştırılması")

    st.subheader("ResNet-50")

    st.write("Sınıflara göre doğruluk oranı:")
    st.bar_chart(
        resnet_class_metrics.set_index("Gerçek sınıf")[
            ["Baseline Accuracy (%)", "Accuracy (%)"]
        ]
    )
    st.write("Sınıflara göre tahmin kararsızlığı:")
    st.bar_chart(
        resnet_class_metrics.set_index("Gerçek sınıf")[
            ["Instability (%)"]
        ]
    )
    st.subheader("ViT-B/16")

    st.write("Sınıflara göre doğruluk oranı:")
    st.bar_chart(
        vit_class_metrics.set_index("Gerçek sınıf")[
            ["Baseline Accuracy (%)", "Accuracy (%)"]
        ]
    )

    st.write("Sınıflara göre tahmin kararsızlığı:")
    st.bar_chart(
        vit_class_metrics.set_index("Gerçek sınıf")[
            ["Instability (%)"]
        ]
    )

    
    if not skipped_df.empty:
        st.subheader("İşlenemeyen görseller")
        st.dataframe(skipped_df, hide_index=True, width="stretch")

    combined_df = pd.concat(
        [
            resnet_df.assign(Model="ResNet-50"),
            vit_df.assign(Model="ViT-B/16"),
        ],
        ignore_index=True,
    )

    st.download_button(
        "Imagenette deney sonuçlarını CSV indir",
        data=combined_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="imagenette_experiment_results.csv",
        mime="text/csv",
        key="imagenette_experiment_csv",
    )

    st.divider()

    # --------------------------------------------------
    # BOOTSTRAP GÜVEN ARALIKLARI
    # --------------------------------------------------

    st.divider()
    st.header("İstatistiksel güven aralıkları")

    st.write(
        "Görseller birim alınarak 2000 Bootstrap tekrarıyla "
        "%95 güven aralıkları hesaplanmıştır."
    )

    st.subheader("ResNet-50")
    resnet_bootstrap = calculate_bootstrap_metrics(resnet_df)

    st.dataframe(
        resnet_bootstrap,
        hide_index=True,
        width="stretch",
    )

    st.subheader("ViT-B/16")
    vit_bootstrap = calculate_bootstrap_metrics(vit_df)

    st.dataframe(
        vit_bootstrap,
        hide_index=True,
        width="stretch",
    )

    st.divider()

    st.header("ResNet-50 ve ViT-B/16 eşleştirilmiş istatistiksel karşılaştırması")

    st.write(
        "İki model arasındaki farklar aynı görseller üzerinden "
        "eşleştirilmiş Bootstrap yöntemiyle hesaplanmıştır."
    )

    paired_bootstrap = calculate_paired_bootstrap_metrics(
        resnet_df,
        vit_df,
    )

    st.dataframe(
        paired_bootstrap,
        hide_index=True,
        width="stretch",
    )

    st.divider()

    st.header("Arka plan renklerine göre model karşılaştırması")

    st.write(
        "Her arka plan rengi için ResNet-50 ve ViT-B/16 "
        "sonuçları eşleştirilmiş Bootstrap yöntemiyle "
        "karşılaştırılmıştır."
    )

    background_paired_bootstrap = (
        calculate_background_paired_bootstrap_metrics(
            resnet_df,
            vit_df,
        )
    )

    st.dataframe(
        background_paired_bootstrap,
        hide_index=True,
        width="stretch",
    )

    st.divider()

    st.header("Sınıflara göre eşleştirilmiş model karşılaştırması")

    st.write(
        "Her nesne sınıfında ResNet-50 ve ViT-B/16 sonuçları "
        "eşleştirilmiş Bootstrap yöntemiyle karşılaştırılmıştır."
    )

    class_paired_bootstrap = (
        calculate_class_paired_bootstrap_metrics(
            resnet_df,
            vit_df,
        )
    )

    st.dataframe(
        class_paired_bootstrap,
        hide_index=True,
        width="stretch",
    )

    st.divider()
    st.header("Sınıf tabakalı Bootstrap analizleri")
    st.write(
        "Bu yeni analizler her sınıftan o sınıfta başarılı olan benzersiz "
        "Görsel ID sayısı kadar, sınıf içinde yerine koyarak örnekler. "
        "Bir görsel seçildiğinde o görselin arka plan sonuçları birlikte "
        "tutulur; model karşılaştırmalarında ortak ID'ler kullanılır."
    )
    st.caption(
        "Aralıklar yalnızca başarılı örnekler üzerinden hesaplanır ve "
        "seçilmiş Imagenette sınıfları içindeki görsel örnekleme "
        "belirsizliğini gösterir."
    )

    expected_classes = set(IMAGENETTE_LABELS.values())
    expected_classes.update(resnet_df.get("Gerçek sınıf", []))
    expected_classes.update(vit_df.get("Gerçek sınıf", []))
    if not skipped_df.empty and "Gerçek sınıf" in skipped_df.columns:
        expected_classes.update(skipped_df["Gerçek sınıf"].dropna())
    expected_classes = sorted(expected_classes)

    def successful_ids_by_class(results_df):
        if results_df.empty:
            return {}
        return (
            results_df.groupby("Gerçek sınıf")["Görsel ID"]
            .apply(set)
            .to_dict()
        )

    resnet_ids_by_class = successful_ids_by_class(resnet_df)
    vit_ids_by_class = successful_ids_by_class(vit_df)
    class_count_rows = []
    for class_name in expected_classes:
        resnet_ids = resnet_ids_by_class.get(class_name, set())
        vit_ids = vit_ids_by_class.get(class_name, set())
        class_count_rows.append({
            "Gerçek sınıf": class_name,
            "ResNet-50 başarılı görsel": len(resnet_ids),
            "ViT-B/16 başarılı görsel": len(vit_ids),
            "Eşleştirilmiş başarılı görsel": len(resnet_ids & vit_ids),
        })

    class_count_df = pd.DataFrame(class_count_rows)
    st.subheader("Sınıf başına başarılı benzersiz görsel sayısı")
    st.dataframe(class_count_df, hide_index=True, width="stretch")

    class_count_values = (
        class_count_df.drop(columns=["Gerçek sınıf"])
        if not class_count_df.empty
        else pd.DataFrame()
    )
    counts_differ_between_classes = (
        not class_count_values.empty
        and class_count_values.nunique(axis=0).gt(1).any()
    )
    model_counts_differ_within_class = (
        not class_count_values.empty
        and class_count_values.nunique(axis=1).gt(1).any()
    )
    if counts_differ_between_classes or model_counts_differ_within_class:
        st.warning(
            "Başarılı görsel sayıları sınıflar arasında eşit değil. "
            "Her sınıf kendi mevcut başarılı ID sayısı kadar örneklenecek; "
            "eksik örnekler başka sınıflardan tamamlanmayacak."
        )

    minimum_successful_stratum_size = (
        int(class_count_values.min().min())
        if not class_count_values.empty
        else 0
    )
    show_stratified_intervals = minimum_successful_stratum_size >= 2
    if minimum_successful_stratum_size == 1:
        st.warning(
            "En az bir sınıfta yalnızca bir başarılı ID var. Bu sınıf için "
            "Bootstrap tekrarları aynı ID'yi yeniden seçer ve belirsizliği "
            "tahmin edemez. Stratified Bootstrap ve MaxT nokta tahminleri "
            "gösterilecek; güven aralıkları belirsizlik tahmini olarak "
            "gösterilmeyecek."
        )
    elif minimum_successful_stratum_size == 2:
        st.info(
            "En az bir sınıfta yalnızca iki başarılı ID var. Stratified "
            "Bootstrap ve MaxT hesaplanabilir, ancak aralıklar çok küçük "
            "örnekleme dayandığından dikkatle yorumlanmalıdır."
        )

    stratified_ci_columns = [
        "Alt %95 güven sınırı",
        "Üst %95 güven sınırı",
    ]

    def stratified_table_for_display(results_df):
        if show_stratified_intervals:
            return results_df
        return results_df.drop(columns=stratified_ci_columns, errors="ignore")

    try:
        st.subheader(
            "Sınıf tabakalı Bootstrap – Genel model metrikleri"
        )
        st.write(
            "Her model için mevcut nokta tahminleri korunur; yalnızca "
            "yüzde 95 güven aralığı sınıf içinde tabakalı örneklenir."
        )

        stratified_resnet = calculate_stratified_bootstrap_metrics(
            resnet_df,
            expected_classes=expected_classes,
        )
        stratified_vit = calculate_stratified_bootstrap_metrics(
            vit_df,
            expected_classes=expected_classes,
        )
        st.write("**ResNet-50**")
        st.dataframe(
            stratified_table_for_display(stratified_resnet),
            hide_index=True,
            width="stretch",
        )
        st.write("**ViT-B/16**")
        st.dataframe(
            stratified_table_for_display(stratified_vit),
            hide_index=True,
            width="stretch",
        )

        st.subheader(
            "Sınıf tabakalı Bootstrap – Genel ResNet–ViT karşılaştırması"
        )
        stratified_paired = calculate_stratified_paired_bootstrap_metrics(
            resnet_df,
            vit_df,
            expected_classes=expected_classes,
        )
        st.dataframe(
            stratified_table_for_display(stratified_paired),
            hide_index=True,
            width="stretch",
        )

        st.subheader(
            "Sınıf tabakalı Bootstrap – Arka plan rengine göre "
            "ResNet–ViT karşılaştırması"
        )
        stratified_background_paired = (
            calculate_stratified_background_paired_bootstrap_metrics(
                resnet_df,
                vit_df,
                expected_classes=expected_classes,
            )
        )
        st.dataframe(
            stratified_table_for_display(stratified_background_paired),
            hide_index=True,
            width="stretch",
        )

    except ValueError as error:
        st.warning(f"Sınıf tabakalı Bootstrap hesaplanamadı: {error}")

    st.divider()
    st.header(
        "MaxT sınıf tabakalı Bootstrap — 18 karşılaştırma için "
        "eşzamanlı %95 güven aralıkları"
    )
    st.write(
        "Bu tablo altı arka plan rengi ve üç metrikten oluşan 18 "
        "ResNet–ViT farkını tek bir aile olarak değerlendirir. Noktasal "
        "Bootstrap aralıkları her karşılaştırmayı ayrı ele alır; MaxT "
        "aralıkları ortak Bootstrap tekrarlarından yaklaşık aile düzeyinde "
        "%95 kapsama hedefler. Bu kapsama kesin bir garanti değildir."
    )

    if not skipped_df.empty:
        st.warning(
            f"{len(skipped_df)} görsel deneyde atlandı. MaxT tablosu yalnızca "
            "iki modelde de altı arka plan kaydı tam olan başarılı Görsel "
            "ID'leri kullanır."
        )

    try:
        max_t_background_paired = calculate_background_max_t_bootstrap_metrics(
            resnet_df,
            vit_df,
            expected_classes=expected_classes,
            expected_backgrounds=list(BACKGROUND_COLORS),
        )
        if not show_stratified_intervals:
            max_t_background_paired = max_t_background_paired.drop(
                columns=[
                    "Bootstrap SE",
                    "MaxT kritik değeri (q95)",
                    "Alt %95 eşzamanlı güven sınırı",
                    "Üst %95 eşzamanlı güven sınırı",
                ],
                errors="ignore",
            )
        st.dataframe(
            max_t_background_paired,
            hide_index=True,
            width="stretch",
        )
    except ValueError as error:
        st.warning(f"MaxT analizi hesaplanamadı: {error}")

# --------------------------------------------------
# SEGMENTASYON MASKELERİNİN GÖRSEL DENETİMİ
# --------------------------------------------------

st.divider()
st.header("Segmentasyon Maskelerinin Görsel Denetimi")
st.caption(
    "Bu bölüm maskeleri insan tarafından görsel olarak incelemek içindir; "
    "segmentasyon kalitesinin kesin ölçümü değildir."
)

show_mask_audit = st.checkbox(
    "Imagenette doğrulama kümesinden denetim örneklerini göster "
    "(sınıf başına 2 görsel)",
    key="show_mask_audit",
)

if show_mask_audit:
    try:
        audit_samples = _load_mask_audit_samples("dataset/imagenette2-320")
        rembg_session = load_rembg_session()

        st.write(f"Denetim için seçilen görsel sayısı: {len(audit_samples)}")

        samples_by_class = {}
        for sample in audit_samples:
            samples_by_class.setdefault(sample["class_id"], []).append(sample)

        for class_id, class_samples in samples_by_class.items():
            class_label = class_samples[0]["label"]
            with st.expander(
                f"{class_label} ({class_id}) — {len(class_samples)} görsel",
                expanded=False,
            ):
                for sample in class_samples:
                    with open(sample["image_path"], "rb") as image_file:
                        image_bytes = image_file.read()

                    with Image.open(BytesIO(image_bytes)) as opened_image:
                        original_image = opened_image.convert("RGB")

                    cutout = _cached_mask_audit_cutout(
                        image_bytes,
                        rembg_session,
                    )
                    alpha_mask = cutout.getchannel("A")

                    original_col, cutout_col, mask_col = st.columns(3)
                    original_col.image(
                        original_image,
                        caption="Orijinal görsel",
                        width="stretch",
                    )
                    cutout_col.image(
                        cutout,
                        caption="Arka planı kaldırılmış nesne",
                        width="stretch",
                    )
                    mask_col.image(
                        alpha_mask,
                        caption="Alpha maskesi",
                        width="stretch",
                    )
                    st.caption(
                        f"Sınıf: {sample['label']} · "
                        f"Görsel ID: {sample['image_id']}"
                    )

    except Exception as error:
        st.error(f"Maske denetim görselleri yüklenemedi: {error}")

# --------------------------------------------------
# 2. GÖRÜNTÜ YÜKLE
# --------------------------------------------------

st.header("1. Görüntü yükle")

uploaded_file = st.file_uploader(
    "Bir nesne içeren fotoğraf seç",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is None:
    st.info("Başlamak için yukarıdan bir fotoğraf yükle.")
    st.stop()

image_bytes = uploaded_file.getvalue()
image_id = hashlib.sha256(image_bytes).hexdigest()
image = Image.open(BytesIO(image_bytes)).convert("RGB")

if st.session_state.get("image_id") != image_id:
    st.session_state["image_id"] = image_id
    for key in (
        "cutout",
        "gradcam_data",
        "experiment_results",
        "experiment_image_id",
    ):
        st.session_state.pop(key, None)

st.header("2. Orijinal görüntü")
st.image(image, width="stretch")

with st.spinner("Orijinal görüntü ResNet-50 ile sınıflandırılıyor..."):
    original_results, original_scores = predict_resnet(
        image, model, preprocess, categories, device
    )

with st.spinner("Orijinal görüntü ViT ile sınıflandırılıyor..."):
    vit_original_results, vit_original_scores = predict_vit(
        image, vit_model, vit_preprocess, vit_categories, device
    )

st.subheader("ResNet-50: Orijinal görüntünün ilk 3 tahmini")
cols = st.columns(3)
for col, result in zip(cols, original_results):
    col.metric(result["class"], f'{result["confidence"] * 100:.2f}%')

st.subheader("Vision Transformer (ViT): Orijinal görüntünün ilk 3 tahmini")
vit_cols = st.columns(3)
for col, result in zip(vit_cols, vit_original_results):
    col.metric(result["class"], f'{result["confidence"] * 100:.2f}%')

# --------------------------------------------------
# 3. ARKA PLANI KALDIR
# --------------------------------------------------

st.header("3. Nesneyi arka plandan ayır")

if st.button("Arka planı kaldır", type="primary"):
    try:
        with st.spinner("Arka plan kaldırılıyor..."):
            session = load_rembg_session()
            cutout = remove(image, session=session).convert("RGBA")
            st.session_state["cutout"] = cutout
            st.session_state.pop("gradcam_data", None)
    except Exception as error:
        st.error(f"Arka plan kaldırma başarısız: {error}")

if "cutout" not in st.session_state:
    st.stop()

cutout = st.session_state["cutout"]
st.image(
    cutout,
    caption="Arka planı kaldırılmış nesne",
    width="stretch",
)

# --------------------------------------------------
# 4. OTOMATİK ÇOKLU ARKA PLAN DENEYİ
# --------------------------------------------------

st.header("4. Otomatik çoklu arka plan deneyi")
st.write(
    "Aynı nesneyi altı farklı arka planda hem ResNet-50 "
    "hem de ViT ile test et."
)

if st.button("6 arka planın tamamını test et"):
    progress = st.progress(0)
    status = st.empty()

    try:
        resnet_df, vit_df = run_background_experiment(
            cutout=cutout,
            background_colors=BACKGROUND_COLORS,
            original_label=original_results[0]["class"],
            original_confidence=original_scores[original_results[0]["class"]],
            vit_original_label=vit_original_results[0]["class"],
            vit_original_confidence=vit_original_scores[
                vit_original_results[0]["class"]
            ],
            resnet_predict_fn=lambda img: predict_resnet(
                img, model, preprocess, categories, device
            ),
            vit_predict_fn=lambda img: predict_vit(
                img, vit_model, vit_preprocess, vit_categories, device
            ),
            progress_callback=lambda fraction, message: (
                progress.progress(fraction),
                status.write(message),
            ),
        )

        # Sonuçları session_state içinde tutuyoruz.
        # Streamlit her etkileşimde dosyayı baştan çalıştırdığı için bu önemli.
        st.session_state["experiment_results"] = {
            "resnet": resnet_df,
            "vit": vit_df,
        }
        st.session_state["experiment_image_id"] = image_id
        status.success("Bütün arka plan testleri tamamlandı!")

    except Exception as error:
        st.error(f"Çoklu arka plan deneyi başarısız: {error}")

if (
    "experiment_results" in st.session_state
    and st.session_state.get("experiment_image_id") == image_id
):
    saved_results = st.session_state["experiment_results"]
    experiment_df = saved_results["resnet"]
    vit_experiment_df = saved_results["vit"]

    st.subheader("ResNet-50 - Arka Plan Deneyleri")
    changed_count = (experiment_df["Tahmin değişti mi?"] == "Evet").sum()
    col1, col2 = st.columns(2)
    col1.metric("Test edilen arka plan", len(experiment_df))
    col2.metric("Tahmini değişen arka plan", int(changed_count))
    st.dataframe(experiment_df, hide_index=True, width="stretch")

    st.subheader("Vision Transformer (ViT) - Arka Plan Deneyleri")
    vit_changed_count = (
        vit_experiment_df["Tahmin değişti mi?"] == "Evet"
    ).sum()
    col1, col2 = st.columns(2)
    col1.metric("Test edilen arka plan", len(vit_experiment_df))
    col2.metric("Tahmini değişen arka plan", int(vit_changed_count))
    st.dataframe(vit_experiment_df, hide_index=True, width="stretch")

    combined_df = pd.concat(
        [
            experiment_df.assign(Model="ResNet-50"),
            vit_experiment_df.assign(Model="ViT-B/16"),
        ],
        ignore_index=True,
    )
    st.download_button(
        "İki modelin çoklu deney sonuçlarını CSV indir",
        data=combined_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="multi_background_model_comparison.csv",
        mime="text/csv",
        key="multi_background_csv",
    )

# --------------------------------------------------
# 5. TEK ARKA PLAN SEÇİMİ
# --------------------------------------------------

st.header("5. Yeni arka plan seç")

background_name = st.selectbox(
    "Arka plan rengi",
    list(BACKGROUND_COLORS.keys()),
)
background = create_background(cutout, BACKGROUND_COLORS[background_name])

col1, col2 = st.columns(2)
with col1:
    st.image(image, caption="Orijinal", width="stretch")
with col2:
    st.image(
        background,
        caption=f"{background_name} arka plan",
        width="stretch",
    )

# --------------------------------------------------
# 6. RESNET TAHMİNLERİNİ KARŞILAŞTIR
# --------------------------------------------------

with st.spinner("Yeni görüntü ResNet-50 ile sınıflandırılıyor..."):
    changed_results, changed_scores = predict_resnet(
        background, model, preprocess, categories, device
    )

st.header("6. ResNet-50 tahminlerini karşılaştır")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Orijinal görüntü")
    for result in original_results:
        st.write(
            f'**{result["class"]}** — '
            f'{result["confidence"] * 100:.2f}%'
        )

with col2:
    st.subheader("Yeni arka plan")
    for result in changed_results:
        st.write(
            f'**{result["class"]}** — '
            f'{result["confidence"] * 100:.2f}%'
        )

original_top = original_results[0]
changed_top = changed_results[0]
original_label = original_top["class"]
changed_label = changed_top["class"]

top_difference = (
    changed_top["confidence"] - original_top["confidence"]
) * 100
same_class_difference = (
    changed_scores[original_label] - original_scores[original_label]
) * 100

st.header("7. Güven puanı analizi")
col1, col2, col3 = st.columns(3)
col1.metric("Orijinal en yüksek puan", f'{original_top["confidence"] * 100:.2f}%')
col2.metric("Yeni en yüksek puan", f'{changed_top["confidence"] * 100:.2f}%')
col3.metric("En yüksek puan farkı", f"{top_difference:+.2f} yüzde puan")

if original_label == changed_label:
    st.success(f"İlk tahmin değişmedi: {original_label}")
else:
    st.warning(f"İlk tahmin değişti: {original_label} → {changed_label}")

st.write(
    f"Orijinal sınıf olan **{original_label}** için puan değişimi: "
    f"**{same_class_difference:+.2f} yüzde puan**."
)

# --------------------------------------------------
# 8. GRAFİK
# --------------------------------------------------

st.header("8. ResNet-50 sınıf puanlarını karşılaştır")

compared_classes = list(dict.fromkeys(
    [r["class"] for r in original_results]
    + [r["class"] for r in changed_results]
))
chart_data = pd.DataFrame(
    {
        "Orijinal (%)": [
            original_scores[label] * 100 for label in compared_classes
        ],
        "Yeni arka plan (%)": [
            changed_scores[label] * 100 for label in compared_classes
        ],
    },
    index=compared_classes,
)
st.bar_chart(chart_data)

# --------------------------------------------------
# 9. GRAD-CAM
# --------------------------------------------------

st.header("9. Grad-CAM ile odak bölgelerini görselleştir")
st.write(
    "Aynı sınıfı iki görüntüde de incelemek için orijinal görüntünün "
    "en yüksek puanlı sınıfını hedef olarak kullanıyoruz."
)

target_class = original_label
target_index = categories.index(target_class)
st.info(f"Grad-CAM hedef sınıfı: **{target_class}**")

if st.button("Grad-CAM ısı haritalarını oluştur"):
    try:
        with st.spinner("Grad-CAM haritaları hesaplanıyor..."):
            original_heatmap, original_overlay = make_gradcam_overlay(
                image, target_index, model, preprocess, device
            )
            changed_heatmap, changed_overlay = make_gradcam_overlay(
                background, target_index, model, preprocess, device
            )
            st.session_state["gradcam_data"] = {
                "key": f"{image_id}:{background_name}:{target_class}",
                "original_heatmap": original_heatmap,
                "original_overlay": original_overlay,
                "changed_heatmap": changed_heatmap,
                "changed_overlay": changed_overlay,
            }
    except Exception as error:
        st.error(f"Grad-CAM hesaplanamadı: {error}")

current_gradcam_key = f"{image_id}:{background_name}:{target_class}"
gradcam_data = st.session_state.get("gradcam_data")

if gradcam_data is not None and gradcam_data["key"] == current_gradcam_key:
    st.subheader("Orijinal görüntü")
    col1, col2 = st.columns(2)
    with col1:
        st.image(
            gradcam_data["original_heatmap"],
            caption="Grad-CAM ısı haritası",
            width="stretch",
        )
    with col2:
        st.image(
            gradcam_data["original_overlay"],
            caption="Orijinal görüntü + Grad-CAM",
            width="stretch",
        )

    st.subheader("Değiştirilmiş arka plan")
    col1, col2 = st.columns(2)
    with col1:
        st.image(
            gradcam_data["changed_heatmap"],
            caption="Grad-CAM ısı haritası",
            width="stretch",
        )
    with col2:
        st.image(
            gradcam_data["changed_overlay"],
            caption="Yeni arka plan + Grad-CAM",
            width="stretch",
        )

    st.caption(
        "Sıcak renkler, hedef sınıfın skoruna daha fazla katkı veren "
        "bölgeleri yaklaşık olarak gösterir. Isı haritası modelin karar "
        "mekanizmasının tam açıklaması değildir."
    )


# --------------------------------------------------
# 10. VIT ATTENTION ROLLOUT
# --------------------------------------------------

st.header("10. ViT Attention Rollout ile odak bölgelerini görselleştir")

st.write(
    "ViT-B/16 modelinin orijinal görüntüde ve arka planı "
    "değiştirilmiş görüntüde hangi bölgelere dikkat ettiğini inceliyoruz."
)

if st.button("ViT Attention Rollout haritalarını oluştur"):

    try:
        with st.spinner("ViT Attention Rollout haritaları hesaplanıyor..."):

            original_vit_heatmap, original_vit_overlay = (
                make_attention_rollout_overlay(
                    image, vit_model, vit_preprocess, device
                )
            )

            changed_vit_heatmap, changed_vit_overlay = (
                make_attention_rollout_overlay(
                    background, vit_model, vit_preprocess, device
                )
            )

            st.session_state["vit_attention_data"] = {
                "key": f"{image_id}:{background_name}",
                "original_heatmap": original_vit_heatmap,
                "original_overlay": original_vit_overlay,
                "changed_heatmap": changed_vit_heatmap,
                "changed_overlay": changed_vit_overlay,
            }

    except Exception as error:
        st.error(f"ViT Attention Rollout hesaplanamadı: {error}")


current_vit_attention_key = f"{image_id}:{background_name}"

vit_attention_data = st.session_state.get("vit_attention_data")

if (
    vit_attention_data is not None
    and vit_attention_data["key"] == current_vit_attention_key
):

    st.subheader("Orijinal görüntü")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            vit_attention_data["original_heatmap"],
            caption="ViT Attention Rollout ısı haritası",
            width="stretch",
        )

    with col2:
        st.image(
            vit_attention_data["original_overlay"],
            caption="Orijinal görüntü + Attention Rollout",
            width="stretch",
        )

    st.subheader("Değiştirilmiş arka plan")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            vit_attention_data["changed_heatmap"],
            caption="ViT Attention Rollout ısı haritası",
            width="stretch",
        )

    with col2:
        st.image(
            vit_attention_data["changed_overlay"],
            caption="Yeni arka plan + Attention Rollout",
            width="stretch",
        )

    st.caption(
        "Bu haritalar ViT modelinin attention dağılımını gösterir. "
        "Modelin karar mekanizmasının kesin veya nedensel bir açıklaması değildir."
    )

# --------------------------------------------------
# 11. TEK GÖRÜNTÜ SONUÇLARINI DIŞA AKTAR
# --------------------------------------------------

st.header("10. Deney sonuçlarını dışa aktar")
rows = []

for rank, result in enumerate(original_results, start=1):
    rows.append({
        "Görüntü": "Orijinal",
        "Arka plan": "Orijinal",
        "Sıra": rank,
        "Sınıf": result["class"],
        "Güven puanı (%)": round(result["confidence"] * 100, 4),
    })

for rank, result in enumerate(changed_results, start=1):
    rows.append({
        "Görüntü": "Değiştirilmiş",
        "Arka plan": background_name,
        "Sıra": rank,
        "Sınıf": result["class"],
        "Güven puanı (%)": round(result["confidence"] * 100, 4),
    })

results_df = pd.DataFrame(rows)
st.dataframe(results_df, hide_index=True, width="stretch")
st.download_button(
    "Sonuçları CSV olarak indir",
    data=results_df.to_csv(index=False).encode("utf-8-sig"),
    file_name="background_bias_results.csv",
    mime="text/csv",
)

# --------------------------------------------------
# 12. BİLİMSEL NOT
# --------------------------------------------------

st.divider()
st.subheader("Deney hakkında")
st.write(
    "Bu deney, arka plan değişikliğinin sınıflandırma çıktıları ve "
    "Grad-CAM odak haritaları üzerindeki etkisini incelemeyi amaçlar."
)
st.caption(
    "Arka plan kaldırma işlemi nesnenin kenarlarını değiştirebilir. "
    "Tek bir görseldeki puan veya ısı haritası değişikliği yanlılığı "
    "tek başına kanıtlamaz. Daha güvenilir sonuçlar için farklı nesneler, "
    "birden fazla arka plan ve kontrollü deneyler gerekir."
)
