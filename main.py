from pathlib import Path
import cv2
import numpy as np
import sys
import os
import shutil

from PIL import Image

# If right-clicked inside a folder, Windows passes that directory path as sys.argv[1]
if len(sys.argv) > 1:
    target_directory = sys.argv[1]
else:
    target_directory = os.getcwd()

# Change the script's working directory to the target folder
os.chdir(target_directory)

print(f"Running script inside: {os.getcwd()}")

OUTPUT4K = Path("Textures4K")
OUTPUT4K.mkdir(exist_ok=True)

OUTPUT2K = Path("Textures")
OUTPUT2K.mkdir(exist_ok=True)

SUFFIXES = {
    "A": "_EmMask.tif",
    "B": "_AO.tif",
    "C": "_MGC.tif",
    "D": "_MGC.tif",
    "E": "_A.tif",
    "F": "_N.tif",
}

# Поиск файлов
try:
    files = {}

    for key, suffix in SUFFIXES.items():
        if key == 'D':
            files[key] = OUTPUT4K / files["C"]
            continue
        matches = list(Path().glob(f"*{suffix}"))

        if len(matches) != 1:
            raise RuntimeError(f"Не найден файл {suffix}")

        files[key] = matches[0]

    # ----------------------------
    # Чтение исходников
    # ----------------------------

    A = cv2.imread(str(files["A"]), cv2.IMREAD_UNCHANGED)
    B = cv2.imread(str(files["B"]), cv2.IMREAD_UNCHANGED)
    C = cv2.imread(str(files["C"]), cv2.IMREAD_UNCHANGED)

    # ----------------------------
    # Levels (Output White = 32)
    # ----------------------------

    B_levels = (B.astype(np.float32) * (32.0 / 255.0)).clip(0, 255).astype(np.uint8)

    # ----------------------------
    # Blend Screen
    # ----------------------------

    screen = (
        255
        - ((255 - A).astype(np.float32)
        * (255 - B_levels).astype(np.float32) / 255.0)
    ).clip(0, 255).astype(np.uint8)

    # ----------------------------
    # Добавление Alpha канала
    # ----------------------------

    channels = list(cv2.split(C))
    channels.append(screen)
    D = cv2.merge(channels)

    print(D.shape)
    cv2.imwrite(str(files["D"]), D)

    # Копирование файлов в папку 4K
    shutil.copy(str(files["E"]), str(OUTPUT4K / files["E"]))
    shutil.copy(str(files["F"]), str(OUTPUT4K / files["F"]))


    # Уменьшение изображений

    def load_8bit_tiff_as_float(path):
        """Load an 8-bit TIFF, return float32 array in [0,1], shape (H,W,C)."""
        img = Image.open(path)
        arr = np.asarray(img).astype(np.float32) / 255.0
        if arr.ndim == 2:
            arr = arr[..., None]
        return arr
    
    
    def save_float_as_8bit_tiff(arr, path):
        """Clip, round-to-nearest, quantize to uint8, save lossless TIFF."""
        arr = np.clip(arr, 0.0, 1.0)
        arr8 = np.round(arr * 255.0).astype(np.uint8)
        if arr8.shape[-1] == 1:
            arr8 = arr8[..., 0]
        Image.fromarray(arr8).save(path, compression="tiff_lzw")
    
    
    # ---------- color space ----------
    
    def srgb_to_linear(img):
        img = np.clip(img, 0.0, 1.0)
        return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
    
    
    def linear_to_srgb(img):
        img = np.clip(img, 0.0, 1.0)
        return np.where(img <= 0.0031308, img * 12.92, 1.055 * (img ** (1.0 / 2.4)) - 0.055)
    
    
    # ---------- filtering ----------
    
    def resize_area(arr, target_size):
        """target_size = (width, height). Handles (H,W,1) without squeezing away the channel dim."""
        out = cv2.resize(arr, target_size, interpolation=cv2.INTER_AREA)
        if out.ndim == 2:
            out = out[..., None]
        return out
    
    
    def unsharp_mask(arr, amount=0.25, radius=1.0, threshold=0.0):
        blurred = cv2.GaussianBlur(arr, (0, 0), radius)
        sharpened = arr + (arr - blurred) * amount
        if threshold > 0:
            low_contrast_mask = np.abs(arr - blurred) < threshold
            sharpened = np.where(low_contrast_mask, arr, sharpened)
        return np.clip(sharpened, 0.0, 1.0)
    
    
    # ---------- per-map-type pipelines ----------
    
    def process_albedo(path_in, path_out, target_size=(2048, 2048), sharpen_amount=0.25):
        arr = load_8bit_tiff_as_float(path_in)
        has_alpha = arr.shape[-1] == 4
        rgb = arr[..., :3]
        alpha = arr[..., 3:4] if has_alpha else None
    
        linear = srgb_to_linear(rgb)
        linear_small = resize_area(linear, target_size)
        srgb_small = linear_to_srgb(linear_small)
    
        if sharpen_amount > 0:
            srgb_small = unsharp_mask(srgb_small, amount=sharpen_amount, radius=1.0)
    
        if has_alpha:
            alpha_small = resize_area(alpha, target_size)  # alpha is linear coverage, no gamma
            out = np.concatenate([srgb_small, alpha_small], axis=-1)
        else:
            out = srgb_small
    
        save_float_as_8bit_tiff(out, path_out)
    
    
    def process_normal(path_in, path_out, target_size=(2048, 2048)):
        enc = load_8bit_tiff_as_float(path_in)[..., :3]  # already linear-encoded, no gamma
        enc_small = resize_area(enc, target_size)
    
        vec = enc_small * 2.0 - 1.0
        length = np.linalg.norm(vec, axis=-1, keepdims=True)
        length = np.maximum(length, 1e-6)
        vec_normalized = vec / length
    
        enc_out = vec_normalized * 0.5 + 0.5
        save_float_as_8bit_tiff(enc_out, path_out)
    
    
    def process_orm(path_in, path_out, target_size=(2048, 2048)):
        img = cv2.imread(path_in, cv2.IMREAD_UNCHANGED)
        resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
        cv2.imwrite( path_out, resized, [cv2.IMWRITE_TIFF_COMPRESSION, 1])

    process_albedo(str(files["E"]), str(OUTPUT2K / files["E"]), target_size=(2048, 2048), sharpen_amount=0.25)
    process_normal(str(files["F"]), str(OUTPUT2K / files["F"]), target_size=(2048, 2048))
    process_orm(str(files["D"]), str(OUTPUT2K / files["D"].name), target_size=(2048, 2048))

    print("Готово.")
except Exception as e:
    print(f"Ошибка: {e}")
    input("Нажмите Enter для выхода...")