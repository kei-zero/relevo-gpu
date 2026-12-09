"""Lado Modal de Relevo para tandas de ComfyUI en una L4 de 24 GB.

Uso: modal run modal_comfy.py --script ~/ia/x/tanda.sh [--archivos ~/ia/generar.py,~/ia/referencias] [--horas 1]

El contenedor imita tus rutas (el mismo HOME, ComfyUI en ~/ia/ComfyUI, 127.0.0.1:8188), así que la misma tanda que corre
en tu gráfica corre aquí sin cambios. El script y los archivos deben vivir bajo ~/ia (o RELEVO_IA); lo que la tanda escriba
en ~/ia/salidas vuelve a tu ~/ia/salidas. Checkpoints y adaptadores se bajan de Hugging Face al volumen una sola vez; los LoRA
de ~/ia/ComfyUI/models/loras que la tanda nombra se suben desde casa. El gasto se anota en la base de Relevo.
"""
import datetime, os, subprocess, sys, time, urllib.request
from pathlib import Path

import modal

COMFY = "4ff9e8438fef74e5953a852e9ce22b738f0c837a"  # pon el commit de tu ComfyUI local para que salga igual
IPA = "a0f451a5113cf9becb0847b92884cb10cbdec0ef"  # cubiq/ComfyUI_IPAdapter_plus
HF = "https://huggingface.co"
MODELOS = {  # ruta bajo ComfyUI/models -> URL
    "checkpoints/Illustrious-XL-v2.0.safetensors": f"{HF}/OnomaAIResearch/Illustrious-XL-v2.0/resolve/main/Illustrious-XL-v2.0.safetensors",
    "checkpoints/sd_xl_base_1.0.safetensors": f"{HF}/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors",
    "ipadapter/noobIPAMARK1_mark1.safetensors": f"{HF}/subby2006/noob-ipa/resolve/main/noobIPAMARK1_mark1.safetensors",
    "ipadapter/ip-adapter-plus_sdxl_vit-h.safetensors": f"{HF}/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors",
    "clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors": f"{HF}/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors",
    "diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors": f"{HF}/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors",
    "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors": f"{HF}/Comfy-Org/HunyuanVideo_1.5_repackaged/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
    "vae/qwen_image_vae.safetensors": f"{HF}/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors",
    "loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors": f"{HF}/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
    "clip_vision/CLIP-ViT-bigG-14-laion2B-39B-b160k.safetensors": f"{HF}/h94/IP-Adapter/resolve/main/sdxl_models/image_encoder/model.safetensors",
}
TARIFA = 0.000206 * 3600  # L4 en USD/h, igual que relevo.py
C0 = "/opt/ComfyUI"  # en la imagen; al correr se mueve a <tu carpeta ia>/ComfyUI
app = modal.App("relevo-comfy")
vol = modal.Volume.from_name("relevo", create_if_missing=True, version=2)
imagen = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "jq", "imagemagick", "fonts-dejavu", "libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", "torchaudio")
    .run_commands(
        f"git clone -q https://github.com/comfyanonymous/ComfyUI {C0} && cd {C0} && git checkout -q {COMFY}"
        " && pip install -r requirements.txt",
        f"git clone -q https://github.com/cubiq/ComfyUI_IPAdapter_plus {C0}/custom_nodes/ComfyUI_IPAdapter_plus"
        f" && cd {C0}/custom_nodes/ComfyUI_IPAdapter_plus && git checkout -q {IPA}",
        # las tandas suelen llamar al python del venv de ComfyUI
        f"mkdir -p {C0}/.venv/bin && ln -s $(which python) {C0}/.venv/bin/python",
    )
)


@app.function(image=imagen, gpu="L4", volumes={"/vol": vol}, timeout=8 * 3600)
def tanda(tid: str, script: str, ia: str, home: str):
    IA = Path(ia)  # las rutas de quien lanza, no las del contenedor
    C = IA / "ComfyUI"
    IA.mkdir(parents=True, exist_ok=True)
    subprocess.run(["mv", C0, str(C)], check=True)
    M = Path("/vol/comfy/models")
    for rel, url in MODELOS.items():
        f = M / rel
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["curl", "-sfL", "-o", f"{f}.part", url], check=True)
            Path(f"{f}.part").rename(f)
            vol.commit()
    for f in M.glob("*/*"):  # modelos del volumen a la vista de ComfyUI
        d = C / "models" / f.parent.name / f.name
        d.parent.mkdir(parents=True, exist_ok=True)
        if not d.exists():
            d.symlink_to(f)
    t = Path("/vol/trabajos") / tid
    subprocess.run(["cp", "-a", f"{t}/ia/.", str(IA)], check=True)
    # el volumen no guarda el permiso de ejecución
    subprocess.run(f"find {IA} -path {C} -prune -o \\( -name '*.sh' -o -name '*.py' \\) -exec chmod +x {{}} +", shell=True, check=True)
    (t / "salidas").mkdir(exist_ok=True)
    (IA / "salidas").symlink_to(t / "salidas")
    comfy = subprocess.Popen(["python", "main.py", "--listen", "127.0.0.1", "--port", "8188"], cwd=C)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen("http://127.0.0.1:8188/", timeout=2)
                break
            except OSError:
                time.sleep(2)
        else:
            raise RuntimeError("ComfyUI no arrancó")
        subprocess.run(["bash", script], cwd=IA, check=True, env={**os.environ, "HOME": home})
    finally:
        comfy.terminate()
        vol.commit()  # guardar lo que haya salido aunque falle a medias


def anotar(tid, script, inicio, estado):
    """Deja el gasto en la base de Relevo para que su presupuesto de Modal lo cuente."""
    fin = datetime.datetime.now()
    sys.path.insert(0, str(Path(__file__).parent))
    from relevo import db  # crea la base si es la primera vez
    c = db()
    c.execute("insert or replace into trabajos(id,nombre,destino,estado,creado,inicio,fin,horas_est,costo,spec) values(?,?,?,?,?,?,?,?,?,?)",
              (tid, f"comfy:{Path(script).name}", "modal", estado, inicio.isoformat(timespec="seconds"),
               inicio.isoformat(timespec="seconds"), fin.isoformat(timespec="seconds"), 0,
               (fin - inicio).total_seconds() / 3600 * TARIFA, script))
    c.commit()


@app.local_entrypoint()
def main(script: str, archivos: str = "", id: str = ""):
    casa = Path(os.environ.get("RELEVO_IA", Path.home() / "ia")).expanduser()
    tid = id or time.strftime("comfy-%m%d%H%M%S")
    rutas = [Path(os.path.expanduser(a)).absolute() for a in [script, *filter(None, archivos.split(","))]]
    try:
        ya = {e.path.split("/")[-1] for e in vol.listdir("/comfy/models/loras")}
    except Exception:
        ya = set()
    with vol.batch_upload(force=True) as b:
        for p in rutas:
            rel = p.relative_to(casa)  # fuera de ~/ia no se sube nada
            (b.put_directory if p.is_dir() else b.put_file)(str(p), f"/trabajos/{tid}/ia/{rel}")
        texto = "".join(q.read_text(errors="ignore") for p in rutas for q in ([p] if p.is_file() else p.rglob("*.sh"))
                        if q.suffix in (".sh", ".py"))
        for f in (casa / "ComfyUI/models/loras").glob("*.safetensors"):
            if f.name not in ya and f.stem in texto:  # solo los LoRA que la tanda nombra
                b.put_file(str(f.resolve()), f"/comfy/models/loras/{f.name}")
    inicio, estado = datetime.datetime.now(), "falló"
    try:
        tanda.remote(tid, str(rutas[0]), str(casa), str(Path.home()))
        estado = "hecho"
    finally:
        anotar(tid, str(rutas[0]), inicio, estado)
        tmp = casa / "salidas/.modal" / tid
        tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(["modal", "volume", "get", "relevo", f"/trabajos/{tid}/salidas", str(tmp)])
        subprocess.run(f"cp -a {tmp}/salidas/. {casa}/salidas/ && rm -rf {tmp}", shell=True)
    subprocess.run(["modal", "volume", "rm", "-r", "relevo", f"/trabajos/{tid}"])
