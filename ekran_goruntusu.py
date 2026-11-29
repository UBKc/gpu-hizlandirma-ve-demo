import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ADRES = "http://127.0.0.1:7861"
SEKMELER = [("Atik", "atik"), ("Beyin tumoru", "beyin"), ("Catlak", "catlak")]

if __name__ == "__main__":
    surec = subprocess.Popen([sys.executable, "demo.py", "--port", "7861"])
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(ADRES, timeout=2)
                break
            except Exception:
                time.sleep(1)
        Path("sonuclar").mkdir(exist_ok=True)
        with sync_playwright() as p:
            tarayici = p.chromium.launch()
            sayfa = tarayici.new_page(viewport={"width": 1280, "height": 900})
            sayfa.goto(ADRES)
            sayfa.wait_for_timeout(2000)
            for sekme, ad in SEKMELER:
                sayfa.get_by_role("tab", name=sekme).click()
                panel = sayfa.locator("[role=tabpanel]:visible")
                panel.locator("input[type=file]").first.set_input_files("ornekler/%s.jpg" % ad)
                sayfa.wait_for_timeout(1500)
                sayfa.locator("#%s_btn" % ad).click()
                # sonucun gelmesini bekliyorum
                sayfa.wait_for_timeout(6000)
                sayfa.screenshot(path="sonuclar/demo_%s.png" % ad, full_page=True)
                print("kaydedildi", ad, flush=True)
            tarayici.close()
    finally:
        surec.terminate()
