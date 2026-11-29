import json
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    Path("sonuclar").mkdir(exist_ok=True)
    hepsi = {}
    for ad in ["beyin", "catlak"]:
        hepsi[ad] = {}
        for yontem in ["pt32", "pt16", "onnx", "trt16", "trt32"]:
            dosya = Path("sonuclar/hiz_%s_%s.json" % (ad, yontem))
            if not dosya.exists():
                # her olcum ayri surecte, tensorrt cokerse digerleri etkilenmesin
                try:
                    kod = subprocess.call([sys.executable, "tek_olcum.py", ad, yontem], timeout=1800)
                except subprocess.TimeoutExpired:
                    kod = "zaman asimi"
                if not dosya.exists():
                    hepsi[ad][yontem] = {"hata": "surec bitmedi, cikis kodu %s" % kod}
                    print(ad, yontem, "basarisiz", kod, flush=True)
                    continue
            hepsi[ad][yontem] = json.loads(dosya.read_text())
            print(ad, yontem, hepsi[ad][yontem], flush=True)
    Path("sonuclar/gpu_hiz.json").write_text(json.dumps(hepsi, indent=2), encoding="utf-8")
