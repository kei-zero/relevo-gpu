"""Lado Modal de Relevo: entrena un LoRA con kohya en una L4 de 24 GB.

Lo lanza `relevo` con `modal run modal_app.py --spec <json>`. El volumen `relevo` guarda los
modelos base (se bajan una vez de Hugging Face) y los trabajos (/trabajos/<id>/dataset y /salida).
"""
import json, subprocess
from pathlib import Path

import modal

SD_COMMIT = "8f4ee8fc343b047965cd8976fca65c3a35b7593a"  # el mismo que fija relevo.py (SD_COMMIT)
app = modal.App("relevo")
vol = modal.Volume.from_name("relevo", create_if_missing=True, version=2)
imagen = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1")
    # numpy<2 al final: opencv 4.8 de kohya truena con numpy 2 y los requirements lo vuelven a subir
    .run_commands(f"git clone -q https://github.com/kohya-ss/sd-scripts /sd && cd /sd && git checkout -q {SD_COMMIT}"
                  " && pip install -r requirements.txt && pip install 'numpy<2'")
)


@app.function(image=imagen, gpu="L4", volumes={"/vol": vol}, timeout=12 * 3600)
def lora(spec: dict):
    base = Path("/vol/modelos") / spec["base"]
    if not base.exists():
        if not spec.get("url"):
            raise RuntimeError(f"{spec['base']} no está en el volumen ni tiene URL")
        base.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sfL", "-o", f"{base}.part", spec["url"]], check=True)
        Path(f"{base}.part").rename(base)
        vol.commit()
    t = Path("/vol/trabajos") / spec["id"]
    args = [a.replace("{BASE}", str(base)).replace("{DATASET}", str(t / "dataset")).replace("{SALIDA}", str(t / "salida"))
            for a in spec["args"]]
    try:
        subprocess.run(["python", *args], cwd="/sd", check=True)
    finally:
        vol.commit()  # guardar lo que haya salido aunque falle a medias


@app.local_entrypoint()
def main(spec: str):
    lora.remote(json.loads(Path(spec).read_text()))
