import argparse
import json
import shutil
import statistics
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

MODELLER = {"beyin": ("model/beyin_yolo11n.pt", "detect"), "catlak": ("model/catlak_yolo11n_seg.pt", "segment")}


def veri_yaml(ad):
    # yaml'daki goreli yolu ultralytics kendi klasorune gore cozuyor, ben yaml'in yanina gore cozuyorum
    dosya = Path(ad + ".yaml").resolve()
    metin = dosya.read_text(encoding="utf-8")
    kok = Path(metin.split("path:")[1].split("\n")[0].strip())
    if not kok.is_absolute():
        kok = (dosya.parent / kok).resolve()
        dosya = dosya.with_name("_" + dosya.name)
        dosya.write_text("path: " + kok.as_posix() + "\n" + metin.split("\n", 1)[1], encoding="utf-8")
    return str(dosya), kok


def hazirla(yol, yontem):
    yol = Path(yol)
    if yontem in ("pt32", "pt16"):
        return yol
    if yontem == "onnx":
        o = yol.with_suffix(".onnx")
        return o if o.exists() else Path(YOLO(str(yol)).export(format="onnx", imgsz=640, simplify=True))
    # fp32 motor icin ayri isimli kopya aciyorum, yoksa fp16 motorun ustune yaziyor
    kaynak = yol if yontem == "trt16" else yol.with_name(yol.stem + "_fp32.pt")
    if kaynak != yol:
        shutil.copy2(yol, kaynak)
    motor = kaynak.with_suffix(".engine")
    if not motor.exists():
        motor = Path(YOLO(str(kaynak)).export(format="engine", imgsz=640, half=yontem == "trt16", device=0))
    return motor


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ad")
    p.add_argument("yontem", choices=["pt32", "pt16", "onnx", "trt16", "trt32"])
    a = p.parse_args()

    yol, gorev = MODELLER[a.ad]
    half = a.yontem in ("pt16", "trt16")
    model_yolu = hazirla(yol, a.yontem)
    veri, kok = veri_yaml(a.ad)

    r = YOLO(str(model_yolu), task=gorev).val(data=veri, split="test", imgsz=640, batch=1, device=0, half=half,
                                             plots=False, verbose=False)
    m = r.seg if gorev == "segment" else r.box

    # hiz icin ayni goruntuyu once isitip sonra 200 kez calistiriyorum, ortancayi aliyorum
    klasor = kok / "images" / "test"
    img = cv2.imread(str(sorted(klasor.glob("*.jpg"))[0]))
    model = YOLO(str(model_yolu), task=gorev)
    for _ in range(30):
        model.predict(img, imgsz=640, device=0, half=half, verbose=False)
    sure = []
    for _ in range(200):
        sure.append(model.predict(img, imgsz=640, device=0, half=half, verbose=False)[0].speed["inference"])
    saglayici = None
    try:
        saglayici = model.predictor.model.session.get_providers()
    except Exception:
        pass

    sonuc = {"map50": round(float(m.map50), 4), "map50_95": round(float(m.map), 4),
             "cikarim_ortanca_ms": round(statistics.median(sure), 2),
             "cikarim_p90_ms": round(sorted(sure)[int(0.9 * len(sure))], 2),
             "boyut_mb": round(model_yolu.stat().st_size / 2 ** 20, 2), "onnx_saglayici": saglayici,
             "cihaz": torch.cuda.get_device_name(0)}
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/hiz_%s_%s.json" % (a.ad, a.yontem)).write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    print(json.dumps(sonuc), flush=True)
