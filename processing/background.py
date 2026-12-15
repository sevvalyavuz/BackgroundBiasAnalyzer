from PIL import Image

BACKGROUND_COLORS = {
    "Beyaz": (255, 255, 255),
    "Siyah": (0, 0, 0),
    "Yeşil": (0, 180, 0),
    "Mavi": (40, 100, 220),
    "Kırmızı": (220, 30, 30),
    "Gri": (150, 150, 150),
}


def create_background(cutout, color):
    background = Image.new("RGB", cutout.size, color)
    background.paste(cutout, mask=cutout.getchannel("A"))
    return background
