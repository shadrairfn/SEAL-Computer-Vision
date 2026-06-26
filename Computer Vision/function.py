import cv2
import numpy as np
import os
import google.generativeai as genai
import json
from PIL import Image
import re
import matplotlib.pyplot as plt
from dotenv import load_dotenv
load_dotenv() 

def ensure_directories():
    folders = [
        '../masking',
        '../masking/mask',
        '../inpaint',
        '../augmented_data',
        '../result'
    ]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)

ensure_directories()

def display_result_ocr(path, results):
    img = cv2.imread(path)

    if img is None:
        print("Gambar tidak ditemukan! Cek kembali path/lokasi gambar.")
    else:
        for bbox, text, confidence in results:
            if confidence < 0.55:
                continue
            
            pts = np.array(bbox, np.int32)
            pts = pts.reshape((-1, 1, 2))
            
            cv2.fillPoly(img, [pts], (0, 0, 0))
            
            top_left = tuple(pts[0][0])
            
            cv2.putText(img, text, (top_left[0], top_left[1] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0, (0, 255, 0), 5)

        h, w = img.shape[:2]
        display_w = 1280
        display_h = int(h * (display_w / w))
        
        resized_img = cv2.resize(img, (display_w, display_h))
        cv2.imwrite(f'../masking/detection_{path.split("/")[-1]}', img)

        plt.figure(figsize=(14, 8))
        plt.imshow(cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB))
        plt.title("Hasil Ekstraksi EasyOCR")
        plt.axis('off')
        plt.tight_layout()
        plt.show()

def masking_damaged_area(path):
    damaged_img = cv2.imread(filename=path)

    height, width = damaged_img.shape[0], damaged_img.shape[1]

    for i in range(height):
        for j in range(width):
            if damaged_img[i, j].sum() > 0:
                damaged_img[i, j] = 0
            else:
                damaged_img[i, j] = [255, 255, 255]

    mask = damaged_img
    return cv2.imwrite(f'../masking/mask/mask_{path.split("/")[-1]}', mask)

def inpainting_image(img_path, mask_path):
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    kernel = np.ones((5,5), np.uint8)
    mask_dilated = cv2.dilate(mask, kernel, iterations=3) 

    dst = cv2.inpaint(img, mask_dilated, 20, cv2.INPAINT_TELEA) 
    
    refined = cv2.fastNlMeansDenoisingColored(dst, None, 10, 10, 7, 21)

    smooth_patch = cv2.GaussianBlur(refined, (251, 251), 0)
    ultra_smooth = cv2.bilateralFilter(smooth_patch, 25, 150, 150)

    soft_mask = cv2.GaussianBlur(mask_dilated, (61, 61), 0) 
    soft_mask_3ch = cv2.cvtColor(soft_mask, cv2.COLOR_GRAY2BGR) / 255.0
    
    final = (ultra_smooth * soft_mask_3ch + dst * (1 - soft_mask_3ch)).astype(np.uint8)
    
    cv2.imwrite(f'../inpaint/inpaint_{img_path.split("/")[-1]}', final)

def generate_augmented_data(path, results):
    genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))

    image_slide = Image.open(path)

    easyocr_data = f"""
    {results}
    """

    MULTIMODAL_PROMPT = f"""
    Anda adalah AI Multimodal Data Engineer spesialis UI/UX Reverse Engineering.
    Saya memberikan Anda DUA input: 
    1. Sebuah gambar slide presentasi.
    2. Data teks mentah hasil ekstraksi EasyOCR dari gambar tersebut.

    TUGAS ANDA:
    Cocokkan teks di dalam data EasyOCR dengan elemen visual di dalam gambar. Berdasarkan "penampilan" teks tersebut di gambar (warna, ukuran, posisi), buatkan struktur JSON Array murni yang meng-augmentasi data EasyOCR dengan atribut styling CSS.

    OUTPUT FORMAT (JSON SCHEMA YANG DIWAJIBKAN):
    [
    {{
        "bbox": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]],
        "text": "Teks asli",
        "color": "Kode HEX warna teks sesuai gambar",
        "weight": "bold" atau "normal" sesuai gambar,
        "font_size": "Estimasi ukuran font dalam px (misal: '36px', '22px', '18px')",
        "confidence": Float
    }}
    ]

    ATURAN KETAT:
    1. OUTPUT HARUS MURNI JSON ARRAY TANPA TAMBAHAN APAPUN, Tanpa awalan atau akhiran markdown ```json dan tanpa penjelasan apa pun.
    2. Nilai `bbox` dan `confidence` HARUS disalin persis dari data EasyOCR input.
    3. GUNAKAN MATA ANDA (ANALISIS VISUAL):
    - Jika teks di gambar terlihat BESAR di BAGIAN ATAS, itu adalah Judul Utama.
    - Jika teks di gambar berwarna PUTIH di dalam kotak BIRU TUA, itu adalah Header Kartu.
    - Jika teks di gambar berwarna HITAM/ABU-ABU GELAP di area putih, itu adalah Body Text.
    - Jika teks terlihat buram, kecil, atau bagian dari grafik di background, beri styling pudar (misal warna #cbd5e1) karena itu adalah noise.

    DATA EASYOCR:
    {easyocr_data}
    """
    model = genai.GenerativeModel(
        model_name='gemini-robotics-er-1.6-preview',
        generation_config={"response_mime_type": "application/json"}
    )

    print("Mengirim gambar dan prompt ke Gemini...")

    response = model.generate_content([image_slide, MULTIMODAL_PROMPT])

    try:
        augmented_data_json = json.loads(response.text)
        
        with open(f'../augmented_data/augmented_data_{path.split("/")[-1]}.json', 'w', encoding='utf-8') as f:
            json.dump(augmented_data_json, f, indent=4)
            
        print("BERHASIL! Data JSON berhasil di-generate dan disimpan ke 'augmented_data.json'")
        
    except json.JSONDecodeError:
        print("Gagal mem-parsing JSON. Mencoba untuk re-ask:")
        symbols = ["[", "{", "]", "}"]
        
        EXCEPTION_PROMPT = f"""
        Anda adalah AI JSON Validator & Auto-Corrector.
        Teks di bawah ini seharusnya berupa format JSON murni, namun gagal di-parsing oleh sistem karena mengandung kesalahan sintaks (misalnya ada blok markdown ```json, kalimat percakapan tambahan, trailing comma, atau kutipan yang hilang).

        TUGAS ANDA:
        1. Temukan struktur data inti di dalam teks tersebut.
        2. Perbaiki semua kesalahan sintaksnya.
        3. Keluarkan HANYA JSON murni (Array atau Object) yang 100% valid dan siap di-parse.

        ATURAN KETAT:
        - JANGAN gunakan blok markdown (seperti ```json ... ```).
        - JANGAN tambahkan kalimat pembuka, penutup, atau penjelasan apa pun. Output Anda harus langsung diawali dengan tanda {symbols[0]} atau {symbols[1]} dan diakhiri dengan {symbols[2]} atau {symbols[3]}.

        [TEKS YANG GAGAL DI-PARSING]:
        {response.text}
        """

        response = model.generate_content([image_slide, EXCEPTION_PROMPT])
        augmented_data_json = json.loads(response.text)
        
        with open(f'../augmented_data/augmented_data_{path.split("/")[-1]}.json', 'w', encoding='utf-8') as f:
            json.dump(augmented_data_json, f, indent=4)
            
        print("BERHASIL! Data JSON berhasil di-generate dan disimpan ke 'augmented_data.json'")

def generate_html(path_image, path_inpainted, augmented_data):
    ORIGINAL_WIDTH = 5734.0
    ORIGINAL_HEIGHT = 3200.0

    HTML_CANVAS_WIDTH = 1280.0
    HTML_CANVAS_HEIGHT = 714.0

    scale_x = HTML_CANVAS_WIDTH / ORIGINAL_WIDTH
    scale_y = HTML_CANVAS_HEIGHT / ORIGINAL_HEIGHT

    html_template = f"""<!DOCTYPE html>
    <html lang="id">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Extracted Layout HTML</title>
        <style>
            body {{
                margin: 0;
                padding: 40px;
                display: flex;
                justify-content: center;
                align-items: center;
                background-color: #1e293b;
                min-height: 100vh;
                font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            }}
            .slide-container {{
                position: relative;
                width: {int(HTML_CANVAS_WIDTH)}px;
                height: {int(HTML_CANVAS_HEIGHT)}px;
                background-image: url({path_inpainted}); 
                background-size: cover;
                background-color: white;
                box-shadow: 0 20px 50px rgba(0,0,0,0.5);
                overflow: hidden;
            }}
            .text-element {{
                position: absolute;
                display: flex;
                align-items: center;
                justify-content: center;
                white-space: nowrap;
                cursor: text;
                box-sizing: border-box;
                line-height: 1.2;
                border: 1px solid transparent;
                transition: all 0.2s ease;
                border-radius: 4px;
            }}
            .text-element:hover, .text-element:focus {{
                border: 1px dashed #3b82f6;
                background-color: rgba(255, 255, 255, 0.6);
                outline: none;
            }}
        </style>
    </head>
    <body>
        <div class="slide-container">
    """

    for item in augmented_data:
        if item['confidence'] < 0.55:
            continue
        x_coords = [pt[0] for pt in item["bbox"]]
        y_coords = [pt[1] for pt in item["bbox"]]
        
        xmin, xmax = min(x_coords), max(x_coords)
        ymin, ymax = min(y_coords), max(y_coords)
        
        left = xmin * scale_x
        top = ymin * scale_y
        width = (xmax - xmin) * scale_x
        height = (ymax - ymin) * scale_y
        
        html_template += f"""
            <div class="text-element" contenteditable="true" spellcheck="false" 
                data-confidence="{item['confidence']}"
                style="left: {left:.2f}px; top: {top:.2f}px; width: {width:.2f}px; height: {height:.2f}px; 
                        color: {item['color']}; font-weight: {item['weight']}; font-size: {item['font_size']};">
                {item['text']}
            </div>"""

    html_template += """
        </div>
    </body>
    </html>
    """

    with open(f"../result/index_{path_image.split('/')[-1]}.html", "w", encoding="utf-8") as file:
        file.write(html_template)

    print("File 'index.html' beserta confidence score berhasil dibuat! Silakan buka di browser.")