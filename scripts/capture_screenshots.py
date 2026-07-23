"""Toma las 6 capturas del prototipo con Playwright."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import requests
from playwright.sync_api import sync_playwright


SCREENSHOTS_DIR = ROOT / "docs" / "screenshots"
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "http://127.0.0.1:5000"
VIEWPORT = {"width": 1280, "height": 900}


def wait_for_flask(timeout: int = 60) -> bool:
    for i in range(timeout):
        try:
            r = requests.get(BASE_URL + "/", timeout=2)
            if r.status_code == 200:
                return True
        except requests.exceptions.RequestException:
            pass
        time.sleep(1)
        if i % 5 == 0 and i > 0:
            print(f"  ...esperando Flask ({i}s)")
    return False


def start_flask() -> subprocess.Popen:
    env = os.environ.copy()
    env["FLASK_ENV"] = "production"
    env["FLASK_DEBUG"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"

    wrapper = ROOT / "scripts" / "_run_for_capture.py"
    wrapper.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\n"
        "\n"
        "from app import create_app\n"
        "app = create_app()\n"
        "app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)\n",
        encoding="utf-8",
    )

    print("[flask] Arrancando servidor...")
    proc = subprocess.Popen(
        [sys.executable, str(wrapper)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=str(ROOT),
        env=env,
    )
    return proc


def capture_all():
    print("[playwright] Iniciando Chromium headless...")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport=VIEWPORT, device_scale_factor=1.5)
        page = ctx.new_page()

        captures = [
            ("01-home.png",          "/",              "Página principal",              500),
            ("02-image-result.png",  "/imagen/",       "Formulario de imagen",          500),
            ("03-map.png",           "/mapa/",         "Mapa de baches",               2500),
            ("04-video.png",         "/video/",        "Procesamiento de video",        500),
            ("05-live.png",          "/camara/vivo",   "Cámara en vivo",                500),
            ("06-dashboard.png",     "/dashboard/",    "Dashboard",                    2000),
        ]

        for filename, path, desc, extra_ms in captures:
            url = BASE_URL + path
            print(f"  - {desc} ({url})")
            # 'load' es más permisivo que 'networkidle' (necesario con Vue + charts)
            page.goto(url, wait_until="load", timeout=30000)
            page.wait_for_timeout(extra_ms)
            # Scroll al final para disparar IntersectionObserver, y luego arriba
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(900)
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(400)
            out_path = SCREENSHOTS_DIR / filename
            page.screenshot(path=str(out_path), full_page=True)
            print(f"    guardado: {out_path.name} ({out_path.stat().st_size//1024} KB)")

        browser.close()


def main() -> int:
    flask_proc = start_flask()
    try:
        if not wait_for_flask(timeout=90):
            print("[error] Flask no respondió en 90s. Cancelando.")
            return 1
        print("[flask] Listo.")
        capture_all()
    finally:
        print("[flask] Deteniendo servidor...")
        flask_proc.terminate()
        try:
            flask_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            flask_proc.kill()
        wrapper = ROOT / "scripts" / "_run_for_capture.py"
        if wrapper.exists():
            wrapper.unlink()

    print("\nCapturas guardadas en docs/screenshots/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
