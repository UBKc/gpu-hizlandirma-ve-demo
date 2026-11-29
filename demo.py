import argparse

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

atik = YOLO("model/atik_yolov8n_cls.pt")
beyin = YOLO("model/beyin_yolo11n.pt")
catlak = YOLO("model/catlak_yolo11n_seg.pt")


# gradio rgb veriyor, ultralytics numpy dizisini bgr bekliyor, o yuzden ceviriyorum
def bgr(img):
    return np.ascontiguousarray(img[:, :, ::-1])


def atik_tahmin(img):
    if img is None:
        return None
    r = atik.predict(bgr(img), verbose=False)[0]
    return {r.names[i]: float(p) for i, p in enumerate(r.probs.data.tolist())}


def beyin_tahmin(img, esik):
    if img is None:
        return None, ""
    r = beyin.predict(bgr(img), conf=esik, verbose=False)[0]
    return r.plot()[:, :, ::-1], "%d tumor bolgesi bulundu (tani araci degildir)" % len(r.boxes)


def catlak_tahmin(img, esik):
    if img is None:
        return None, ""
    r = catlak.predict(bgr(img), conf=esik, retina_masks=True, verbose=False)[0]
    h, w = img.shape[:2]
    maske = np.zeros((h, w), np.uint8)
    if r.masks is not None:
        for m in r.masks.data.cpu().numpy():
            maske |= (cv2.resize(m, (w, h)) > 0.5).astype(np.uint8)
    cikti = img.copy()
    cikti[maske > 0] = (0.5 * cikti[maske > 0] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    return cikti, "catlak alani: %%%.2f" % (100.0 * maske.sum() / (h * w))


with gr.Blocks(title="UBKc modelleri") as arayuz:
    gr.Markdown("## Modellerim\nAtik siniflandirma, MR'da beyin tumoru tespiti ve catlak segmentasyonu.")
    with gr.Tab("Atik"):
        with gr.Row():
            a_giris = gr.Image(type="numpy", label="goruntu")
            a_cikti = gr.Label(num_top_classes=3, label="sonuc")
        gr.Button("Siniflandir", elem_id="atik_btn").click(atik_tahmin, a_giris, a_cikti)
    with gr.Tab("Beyin tumoru"):
        with gr.Row():
            b_giris = gr.Image(type="numpy", label="MR goruntusu")
            b_cikti = gr.Image(label="tespit")
        b_esik = gr.Slider(0.05, 0.9, 0.25, step=0.05, label="guven esigi")
        b_yazi = gr.Textbox(label="ozet")
        gr.Button("Tespit et", elem_id="beyin_btn").click(beyin_tahmin, [b_giris, b_esik], [b_cikti, b_yazi])
    with gr.Tab("Catlak"):
        with gr.Row():
            c_giris = gr.Image(type="numpy", label="yuzey goruntusu")
            c_cikti = gr.Image(label="catlak maskesi")
        c_esik = gr.Slider(0.05, 0.9, 0.25, step=0.05, label="guven esigi")
        c_yazi = gr.Textbox(label="ozet")
        gr.Button("Bul", elem_id="catlak_btn").click(catlak_tahmin, [c_giris, c_esik], [c_cikti, c_yazi])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    arayuz.launch(server_port=a.port)
