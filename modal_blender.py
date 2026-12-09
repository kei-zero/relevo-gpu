"""Lado Modal de Relevo para renders de Blender (Cycles) en una L4 de 24 GB.

Uso: modal run modal_blender.py --script ~/render/tanda.sh --archivos ~/render/escena --salida ~/render/salida
     modal run modal_blender.py --script 'blender -b -P ~/x/a.py -- --todo' ...   (si --script no es un archivo, se corre como comando)

El contenedor imita tu máquina: Blender (RELEVO_BLENDER) en el PATH, el mismo HOME, y lo de --script/--archivos se sube con la misma ruta
(deben vivir bajo ~). Los scripts piden OPTIX y el contenedor lo da; antes de la tanda se imprime qué dispositivos ve Cycles.
Lo que la tanda escriba en --salida vuelve a la misma ruta local (también si falla a medias). El gasto queda en relevo.db.
"""
import datetime, os, subprocess, sys, time
from pathlib import Path

import modal

BLENDER = os.environ.get("RELEVO_BLENDER", "5.3.0")  # pon la de tu máquina (blender --version)
TARIFA = 0.000206 * 3600  # L4 en USD/h, igual que relevo.py
app = modal.App("relevo-blender")
vol = modal.Volume.from_name("relevo", create_if_missing=True, version=2)
imagen = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "xz-utils", "libgl1", "libegl1", "libxi6", "libxrender1", "libxxf86vm1", "libxfixes3",
                 "libxkbcommon0", "libsm6", "libx11-6", "libxext6")
    .run_commands(f"mkdir /opt/blender && curl -sfL https://download.blender.org/release/Blender{BLENDER[:3]}/blender-{BLENDER}-linux-x64.tar.xz"
                  " | tar xJ -C /opt/blender --strip-components=1 && ln -s /opt/blender/blender /usr/local/bin/blender")
)
PROBE = ("import bpy; p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = 'OPTIX'; p.get_devices(); "
         "print('CYCLES DISPOSITIVOS:', [(d.name, d.type) for d in p.devices])")


@app.function(image=imagen, gpu="L4", volumes={"/vol": vol}, timeout=8 * 3600)
def tanda(tid: str, script: str, salida: str, home: str):
    HOME = Path(home)  # el HOME de quien lanza, no el del contenedor (/root)
    HOME.mkdir(parents=True, exist_ok=True)
    t = Path("/vol/trabajos") / tid
    subprocess.run(["cp", "-a", f"{t}/home/.", str(HOME)], check=True)
    # el volumen no guarda el permiso de ejecución
    subprocess.run(f"find {HOME} \\( -name '*.sh' -o -name '*.py' \\) -exec chmod +x {{}} +", shell=True, check=True)
    (t / "salida").mkdir(exist_ok=True)
    Path(salida).parent.mkdir(parents=True, exist_ok=True)
    Path(salida).symlink_to(t / "salida")
    env = {**os.environ, "HOME": str(HOME)}
    subprocess.run(["nvidia-smi", "-L"])
    subprocess.run(["blender", "-b", "--python-expr", PROBE], env=env)
    try:
        subprocess.run(["bash", script] if Path(script).is_file() else ["bash", "-c", script], check=True, cwd=HOME, env=env)
    finally:
        vol.commit()  # guardar lo que haya salido aunque falle a medias


def anotar(tid, script, inicio, estado):
    """Deja el gasto en la base de Relevo para que su presupuesto de Modal lo cuente."""
    fin = datetime.datetime.now()
    sys.path.insert(0, str(Path(__file__).parent))
    from relevo import db  # crea la base si es la primera vez
    c = db()
    c.execute("insert or replace into trabajos(id,nombre,destino,estado,creado,inicio,fin,horas_est,costo,spec) values(?,?,?,?,?,?,?,?,?,?)",
              (tid, f"blender:{script[:60]}", "modal", estado, inicio.isoformat(timespec="seconds"),
               inicio.isoformat(timespec="seconds"), fin.isoformat(timespec="seconds"), 0,
               (fin - inicio).total_seconds() / 3600 * TARIFA, script))
    c.commit()


@app.local_entrypoint()
def main(script: str, salida: str, archivos: str = "", id: str = ""):
    casa = Path.home()
    tid = id or time.strftime("blender-%m%d%H%M%S")
    s = Path(os.path.expanduser(script)).absolute()
    es_archivo = s.is_file()
    rutas = [Path(os.path.expanduser(a)).absolute() for a in [*([script] if es_archivo else []), *filter(None, archivos.split(","))]]
    out = Path(os.path.expanduser(salida)).absolute()
    out.relative_to(casa)  # fuera de ~ no se sube ni se baja nada
    # el comando también puede nombrar rutas con ~: en el contenedor HOME es el mismo que aquí
    with vol.batch_upload(force=True) as b:
        for p in rutas:
            (b.put_directory if p.is_dir() else b.put_file)(str(p), f"/trabajos/{tid}/home/{p.relative_to(casa)}")
    inicio, estado = datetime.datetime.now(), "falló"
    try:
        tanda.remote(tid, str(s) if es_archivo else script, str(out), str(casa))
        estado = "hecho"
    finally:
        anotar(tid, script, inicio, estado)
        tmp = casa / ".cache/relevo-blender" / tid
        tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(["modal", "volume", "get", "relevo", f"/trabajos/{tid}/salida", str(tmp)])
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(f"cp -a {tmp}/salida/. {out}/ && rm -rf {tmp}", shell=True)
    subprocess.run(["modal", "volume", "rm", "-r", "relevo", f"/trabajos/{tid}"])
