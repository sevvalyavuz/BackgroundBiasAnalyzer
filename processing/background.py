from PIL import Image

BACKGROUND_COLORS = {
    "Beyaz": (255, 255, 255),
    "Siyah": (0, 0, 0),
    "Yeşil": (0, 180, 0),
    "Mavi": (40, 100, 220),
    "Kırmızı": (220, 30, 30),
    "Gri": (150, 150, 150),
}


def calculate_mask_diagnostics(cutout):
    alpha_histogram = cutout.getchannel("A").histogram()
    total_pixels = cutout.width * cutout.height

    foreground_pixels = sum(alpha_histogram[129:])
    semi_transparent_pixels = sum(alpha_histogram[1:255])

    return {
        "Ön plan oranı (%)": round(
            foreground_pixels / total_pixels * 100, 4
        ),
        "Yarı saydam piksel oranı (%)": round(
            semi_transparent_pixels / total_pixels * 100, 4
        ),
    }


def create_background(cutout, color):
    background = Image.new("RGB", cutout.size, color)
    background.paste(cutout, mask=cutout.getchannel("A"))
    return background
