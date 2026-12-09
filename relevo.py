#!/usr/bin/env python3
"""Relevo: manda trabajos de GPU a donde haya gráfica libre.

Orden: la gráfica local (cola `gpu` de pueue) si está libre; si no, Modal (L4 24 GB, crédito
mensual); si no, Kaggle (2×T4, solo trabajos marcados --sfw); si nada, a la cola local.
Cada trabajo corre como tarea de pueue (`relevo _correr <id>`): local en el grupo `gpu`,
nube en el grupo `relevo`, así `pueue log` sirve para todo.
"""
import argparse, datetime, json, os, re, shutil, sqlite3, subprocess, sys, tempfile, time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
DB = Path(os.environ.get("RELEVO_DB", Path.home() / ".local/share/relevo/relevo.db"))
# Carpeta de trabajo local: ComfyUI/, sd-scripts/ (kohya, con su .venv), entrenar/salida/ y salidas/
IA = Path(os.environ.get("RELEVO_IA", Path.home() / "ia")).expanduser()
SD_LOCAL = IA / "sd-scripts"
SD_REPO, SD_COMMIT = "https://github.com/kohya-ss/sd-scripts", "8f4ee8fc343b047965cd8976fca65c3a35b7593a"
CHECKPOINTS = IA / "ComfyUI/models/checkpoints"
SALIDA = IA / "entrenar/salida"
# Modelos base que la nube baja sola (sin subirlos desde casa). Mismo sha256 que el local.
BASES = {
    "Illustrious-XL-v2.0.safetensors":
        "https://huggingface.co/OnomaAIResearch/Illustrious-XL-v2.0/resolve/main/Illustrious-XL-v2.0.safetensors",
    "sd_xl_base_1.0.safetensors": "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors",  # base no anime
}
TARIFA_MODAL = 0.000206 * 3600  # L4 en USD/h, modal.com/pricing (2026-12-02)
PRESUPUESTO_MODAL = float(os.environ.get("RELEVO_PRESUPUESTO", "30"))  # USD al mes, el crédito gratis
VOLUMEN = "relevo"
ESPERA_KAGGLE, INTENTOS_KAGGLE = 4 * 60, 6  # s en cola por intento, e intentos antes de pasar a la cola local


class SinMaquina(Exception):
    """La nube aceptó el trabajo pero no le dio máquina."""


# ---------- decidir ----------

def elegir(gpu_libre, modal_listo, gasto_mes, horas, kaggle_listo, kaggle_horas, sfw):
    if gpu_libre:
        return "local"
    if modal_listo and gasto_mes + horas * TARIFA_MODAL <= PRESUPUESTO_MODAL:
        return "modal"
    if sfw and kaggle_listo and kaggle_horas >= horas:  # Kaggle banea cuentas por NSFW
        return "kaggle"
    return "local"


def gpu_libre(estado=None):
    """Libre = grupo `gpu` sin pausar y sin tareas vivas."""
    if estado is None:
        estado = json.loads(subprocess.run(["pueue", "status", "--json"], capture_output=True, text=True, check=True).stdout)
    if estado["groups"].get("gpu", {}).get("status") != "Running":
        return False
    for t in estado["tasks"].values():
        st = t["status"] if isinstance(t["status"], str) else next(iter(t["status"]))
        if t["group"] == "gpu" and st in ("Running", "Queued", "Paused", "Locked"):
            return False
    return True


def modal_listo():
    return bool(shutil.which("modal")) and (Path.home().joinpath(".modal.toml").exists() or "MODAL_TOKEN_ID" in os.environ)


def kaggle_listo():
    k = Path.home() / ".kaggle"
    # `kaggle auth login` (CLI 2.x) o el kaggle.json clásico dejan algo en ~/.kaggle
    return bool(shutil.which("kaggle")) and ((k.is_dir() and any(k.iterdir()))
                                              or "KAGGLE_API_TOKEN" in os.environ or "KAGGLE_KEY" in os.environ)


def kaggle_horas():
    """Horas de GPU que quedan esta semana según `kaggle quota`; 0 si no se puede leer."""
    if not kaggle_listo():
        return 0.0
    r = subprocess.run(["kaggle", "quota", "--format", "json"], capture_output=True, text=True)
    return horas_de_cuota(r.stdout) if r.returncode == 0 else 0.0


def horas_de_cuota(texto):
    # shortcut: formato de `kaggle quota` sin ver en vivo; se toma el primer "remaining" de GPU.
    try:
        d = json.loads(texto)
    except ValueError:
        return 0.0
    filas = d if isinstance(d, list) else d.get("quotas", [d])
    for f in filas:
        if "gpu" in json.dumps(f).lower():
            for k, v in f.items():
                if "remain" in k.lower():
                    m = re.search(r"[\d.]+", str(v))
                    return float(m.group()) if m else 0.0
    return 0.0


# ---------- la receta de LoRA ----------

def args_lora(nombre, pasos, destino, extra=()):
    """Argumentos de sdxl_train_network.py con {BASE} {DATASET} {SALIDA} por rellenar en cada destino."""
    a = ["sdxl_train_network.py",
         "--pretrained_model_name_or_path", "{BASE}", "--train_data_dir", "{DATASET}", "--caption_extension", ".txt",
         "--resolution", "1024,1024", "--enable_bucket", "--min_bucket_reso", "512", "--max_bucket_reso", "1536", "--bucket_no_upscale",
         "--output_dir", "{SALIDA}", "--output_name", nombre, "--save_model_as", "safetensors",
         "--network_module", "networks.lora", "--network_dim", "32", "--network_alpha", "16", "--network_train_unet_only",
         "--optimizer_type", "Adafactor", "--optimizer_args", "scale_parameter=False", "relative_step=False", "warmup_init=False",
         "--learning_rate", "1e-4", "--unet_lr", "1e-4", "--lr_scheduler", "cosine", "--lr_warmup_steps", "50",
         "--train_batch_size", "1", "--max_train_steps", str(pasos), "--save_every_n_steps", "500",
         "--save_precision", "fp16", "--sdpa", "--gradient_checkpointing",
         "--cache_latents", "--cache_latents_to_disk", "--cache_text_encoder_outputs", "--no_half_vae",
         "--min_snr_gamma", "5", "--noise_offset", "0.05", "--seed", "42",
         "--max_data_loader_n_workers", "1", "--persistent_data_loader_workers", "--logging_dir", "{SALIDA}/logs"]
    if destino == "kaggle":
        a += ["--mixed_precision", "fp16"]  # la T4 no tiene bf16
    else:
        a += ["--mixed_precision", "bf16", "--full_bf16"]
    if destino == "local":
        a += ["--fp8_base", "--save_state", "--save_last_n_steps_state", "500"]  # 8 GB no alcanzan sin fp8
    return a + list(extra)


def rellenar(args, base, dataset, salida):
    return [x.replace("{BASE}", str(base)).replace("{DATASET}", str(dataset)).replace("{SALIDA}", str(salida)) for x in args]


# ---------- registro ----------

def db():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.execute("""create table if not exists trabajos(id text primary key, nombre text, destino text, estado text,
                 creado text, inicio text, fin text, horas_est real, costo real, spec text)""")
    return c


def gasto_modal_mes(c):
    mes = datetime.date.today().strftime("%Y-%m")
    fila = c.execute("select coalesce(sum(case when costo is not null then costo else horas_est*? end),0) from trabajos "
                     "where destino='modal' and creado like ?",(TARIFA_MODAL, mes + "%")).fetchone()
    return fila[0]


def ahora():
    return datetime.datetime.now().isoformat(timespec="seconds")


# ---------- comandos ----------

def lora(o):
    dataset = Path(o.dataset).expanduser().resolve()
    if not dataset.is_dir():
        sys.exit(f"no existe el dataset {dataset}")
    if o.base not in BASES and not (CHECKPOINTS / o.base).exists():
        sys.exit(f"modelo base desconocido: {o.base}")
    c = db()
    if o.destino == "auto":
        libre = gpu_libre()
        destino = elegir(libre, modal_listo(), gasto_modal_mes(c), o.horas, kaggle_listo(),
                         kaggle_horas() if (o.sfw and not libre) else 0.0, o.sfw)
    else:
        destino = o.destino
    if destino == "kaggle" and not o.sfw:
        sys.exit("a Kaggle solo van trabajos marcados --sfw (banean cuentas por NSFW)")
    tid = re.sub(r"[^a-z0-9-]", "-", o.nombre.lower()) + "-" + time.strftime("%m%d%H%M%S")
    spec = {"tipo": "lora", "nombre": o.nombre, "dataset": str(dataset), "base": o.base,
            "pasos": o.pasos, "extra": o.extra,
            "args": args_lora(o.nombre, o.pasos, destino, o.extra), "salida": str(Path(o.salida).expanduser())}
    print(f"{tid} -> {destino}")
    if o.ver:
        print(json.dumps(spec, indent=1, ensure_ascii=False))
        return
    c.execute("insert into trabajos values(?,?,?,?,?,?,?,?,?,?)",
              (tid, o.nombre, destino, "en cola", ahora(), None, None, o.horas, None, json.dumps(spec)))
    c.commit()
    grupo = "gpu" if destino == "local" else "relevo"
    if grupo == "relevo":
        subprocess.run(["pueue", "group", "add", "relevo", "-p", "4"], capture_output=True)
    subprocess.run(["pueue", "add", "-g", grupo, "-l", f"relevo {tid}: lora {o.nombre} en {destino}", "--",
                    sys.executable, str(AQUI / "relevo.py"), "_correr", tid], check=True)


def correr(o):
    c = db()
    tid = o.id
    _, nombre, destino, *_, spec = c.execute("select * from trabajos where id=?", (tid,)).fetchone()
    spec = json.loads(spec)
    c.execute("update trabajos set estado='corriendo', inicio=? where id=?", (ahora(), tid)); c.commit()
    t0 = time.time()
    try:
        {"local": correr_local, "modal": correr_modal, "kaggle": correr_kaggle}[destino](tid, spec)
        # kohya sale con 0 aunque no haya entrenado ("No data found"): sin archivo no cuenta como hecho
        if destino != "local" and not list((Path(spec["salida"]) / tid).rglob("*.safetensors")):
            raise RuntimeError("terminó sin producir ningún .safetensors; revisa el log")
        estado = "hecho"
    except SinMaquina as e:  # no se queda colgado: pasa a la cola local
        print(f"{e}; se pasa a la cola local", file=sys.stderr)
        spec["args"] = args_lora(spec["nombre"], spec["pasos"], "local", spec["extra"])
        c.execute("update trabajos set destino='local', estado='en cola', spec=? where id=?", (json.dumps(spec), tid)); c.commit()
        subprocess.run(["pueue", "add", "-g", "gpu", "-l", f"relevo {tid}: lora {nombre} en local (Kaggle no dio máquina)", "--",
                        sys.executable, str(AQUI / "relevo.py"), "_correr", tid], check=True)
        return
    except Exception as e:
        estado = f"falló: {e}"[:200]
        print(estado, file=sys.stderr)
    horas = (time.time() - t0) / 3600
    c.execute("update trabajos set estado=?, fin=?, costo=? where id=?",
              (estado, ahora(), horas * TARIFA_MODAL if destino == "modal" else 0, tid)); c.commit()
    print(f"{tid}: {estado} en {horas:.2f} h; salida en {spec['salida']}")
    if estado != "hecho":
        sys.exit(1)


def sh(*cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run([str(x) for x in cmd], check=True, **kw)


def correr_local(tid, spec):
    # soltar la memoria de ComfyUI si no está trabajando (para que el entrenamiento tenga toda la VRAM)
    subprocess.run("[ \"$(curl -s 127.0.0.1:8188/queue | jq '.queue_running+.queue_pending|length' 2>/dev/null || echo 1)\" = 0 ] && "
                   "curl -s -X POST 127.0.0.1:8188/free -H 'Content-Type: application/json' -d '{\"unload_models\":true,\"free_memory\":true}'",
                   shell=True, capture_output=True)
    base = CHECKPOINTS / spec["base"]
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    sh(SD_LOCAL / ".venv/bin/python", *rellenar(spec["args"], base, spec["dataset"], spec["salida"]), cwd=SD_LOCAL, env=env)


def correr_modal(tid, spec):
    remoto = f"/trabajos/{tid}"
    subprocess.run(["modal", "volume", "create", VOLUMEN, "--version=2"], capture_output=True)  # ya existe: no pasa nada
    sh("modal", "volume", "put", VOLUMEN, spec["dataset"], remoto + "/dataset")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({**spec, "id": tid, "url": BASES.get(spec["base"]), "sd_repo": SD_REPO, "sd_commit": SD_COMMIT}, f)
    dest = Path(spec["salida"]) / tid
    dest.mkdir(parents=True, exist_ok=True)  # `modal volume get` exige que el destino exista y deja ahí `salida/`

    def bajar():
        r = subprocess.run(["modal", "volume", "get", "--force", VOLUMEN, remoto + "/salida", str(dest)])
        for x in (dest / "salida").glob("*"):
            shutil.move(str(x), str(dest / x.name))
        if (dest / "salida").is_dir():
            (dest / "salida").rmdir()
        return r.returncode == 0

    try:
        sh("modal", "run", AQUI / "modal_app.py", "--spec", f.name)
    except Exception:
        bajar()  # lo que haya alcanzado a salir; el trabajo queda en el volumen para revisarlo
        raise
    finally:
        Path(f.name).unlink()
    if not bajar():
        raise RuntimeError(f"entrenó pero no se pudo bajar; sigue en el volumen {VOLUMEN}:{remoto}/salida")
    sh("modal", "volume", "rm", "-r", VOLUMEN, remoto)  # solo se borra de la nube si ya está en casa


def kaggle_usuario():
    k = Path.home() / ".kaggle/kaggle.json"
    if k.exists():
        return json.loads(k.read_text())["username"]
    if "KAGGLE_USERNAME" in os.environ:
        return os.environ["KAGGLE_USERNAME"]
    out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True).stdout
    m = re.search(r"username:\s*(\S+)", out)
    if not m:
        raise RuntimeError("no encuentro el usuario de Kaggle")
    return m.group(1)


KAGGLE_RUN = r'''
import glob, json, os, subprocess
S = json.loads(%r)
T = "/tmp/relevo"  # /kaggle/tmp no existe; /kaggle/working se sube entero como salida
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
tar = glob.glob("/kaggle/input/**/dataset.relevo", recursive=True)[0]
sh(f"mkdir -p {T}/dataset && tar xf {tar} -C {T}/dataset && find {T}/dataset -maxdepth 1")
# mismo entorno que en Modal (Python 3.12, torch 2.5.1): el Python 3.13 de Kaggle no tiene ruedas para lo que fija kohya
sh(f"pip install -q uv && uv venv -q --python 3.12 {T}/venv && git clone -q {S['sd_repo']} {T}/sd && cd {T}/sd && git checkout -q {S['sd_commit']}"
   f" && uv pip install -q --python {T}/venv/bin/python torch==2.5.1 torchvision==0.20.1 -r requirements.txt 'numpy<2'")
sh(f"curl -sfL -o {T}/base.safetensors {S['url']}")
args = [a.replace("{BASE}", f"{T}/base.safetensors").replace("{DATASET}", f"{T}/dataset")
         .replace("{SALIDA}", "/kaggle/working/salida") for a in S["args"]]
subprocess.run([f"{T}/venv/bin/python", *args], cwd=f"{T}/sd", check=True)
'''


def kaggle_correr(tid, tar, run_py, salida):
    """Corre `run_py` en un kernel de Kaggle con GPU. `tar` llega al kernel como /kaggle/input/**/dataset.relevo (un tar con
    extensión propia: Kaggle desempaca los zip). Lo que el kernel deje en /kaggle/working/salida queda en `salida`."""
    u = kaggle_usuario()
    dslug = ("relevo-d-" + tid)[:50]  # el dataset: con el mismo nombre que el kernel, Kaggle responde 409
    with tempfile.TemporaryDirectory() as tmp:
        ds, kn = Path(tmp, "ds"), Path(tmp, "kn")
        ds.mkdir()
        shutil.copy(tar, ds / "dataset.relevo")
        (ds / "dataset-metadata.json").write_text(json.dumps({"title": dslug, "id": f"{u}/{dslug}", "licenses": [{"name": "other"}]}))
        sh("kaggle", "datasets", "create", "-p", ds)  # privado por defecto
        for _ in range(60):  # Kaggle procesa el dataset antes de poder montarlo
            r = subprocess.run(["kaggle", "datasets", "status", f"{u}/{dslug}"], capture_output=True, text=True)
            if "ready" in r.stdout.lower():
                break
            time.sleep(10)
        kn.mkdir()
        (kn / "run.py").write_text(run_py)
        # Kaggle da máquina en ~1 min o deja el kernel en "Queued" sin fin (visto el 2026-12-03, ~1 de cada 4 arranca):
        # se reintenta con otro kernel en vez de esperar. Borrar el atorado libera su lugar (solo hay 2 sesiones de GPU).
        for intento in range(1, INTENTOS_KAGGLE + 1):
            slug = f"{('relevo-' + tid)[:46]}-{intento}"
            (kn / "kernel-metadata.json").write_text(json.dumps({
                "id": f"{u}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
                "is_private": True, "enable_gpu": True, "enable_internet": True,  # sin machine_shape: pedirlo lo deja en cola
                "dataset_sources": [f"{u}/{dslug}"], "competition_sources": [], "kernel_sources": [], "model_sources": []}))
            sh("kaggle", "kernels", "push", "-p", kn)
            t0 = time.time()
            while True:
                time.sleep(20)
                r = subprocess.run(["kaggle", "kernels", "status", f"{u}/{slug}"], capture_output=True, text=True).stdout.lower()
                if "queued" not in r or time.time() - t0 > ESPERA_KAGGLE:
                    break
            if "queued" not in r:
                break
            print(f"intento {intento}: sin máquina en {ESPERA_KAGGLE // 60} min", flush=True)
            subprocess.run(["kaggle", "kernels", "delete", f"{u}/{slug}", "-y"], capture_output=True)
        else:
            subprocess.run(["kaggle", "datasets", "delete", f"{u}/{dslug}", "-y"], capture_output=True)
            raise SinMaquina(f"Kaggle no dio máquina en {INTENTOS_KAGGLE} intentos")
    t0 = time.time()
    while not ("complete" in r or "error" in r or "cancel" in r) and time.time() - t0 < 14 * 3600:  # la sesión dura 12 h
        time.sleep(30)
        r = subprocess.run(["kaggle", "kernels", "status", f"{u}/{slug}"], capture_output=True, text=True).stdout.lower()
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", f"{u}/{slug}", "-p", str(salida)])
    for x in (salida / "salida").glob("*"):  # igual que en Modal: los archivos directo en salida/<id>/
        shutil.move(str(x), str(salida / x.name))
    if (salida / "salida").is_dir():
        (salida / "salida").rmdir()
    subprocess.run(["kaggle", "datasets", "delete", f"{u}/{dslug}", "-y"], capture_output=True)
    subprocess.run(["kaggle", "kernels", "delete", f"{u}/{slug}", "-y"], capture_output=True)  # el log ya está en casa
    if "complete" not in r:
        raise RuntimeError(f"el kernel terminó así: {r.strip()} (log en {salida})")


def correr_kaggle(tid, spec):
    if spec["base"] not in BASES:
        raise RuntimeError("Kaggle necesita un modelo base con URL en BASES")
    s = {**spec, "url": BASES[spec["base"]], "sd_repo": SD_REPO, "sd_commit": SD_COMMIT}
    with tempfile.TemporaryDirectory() as tmp:
        tar = shutil.make_archive(str(Path(tmp, "d")), "tar", spec["dataset"])
        kaggle_correr(tid, tar, KAGGLE_RUN % json.dumps(s), Path(spec["salida"]) / tid)


# ---------- renders de Blender (Cycles): la misma receta de modal_blender.py, en Modal o en Kaggle ----------

BLENDER = os.environ.get("RELEVO_BLENDER", "5.3.0")  # pon la de tu máquina (blender --version)
KAGGLE_BLENDER = r'''
import glob, json, os, subprocess
S = json.loads(%r)
def sh(c, **k): print("+", c, flush=True); subprocess.run(c, shell=True, check=True, **k)
tar = glob.glob("/kaggle/input/**/dataset.relevo", recursive=True)[0]
sh(f"mkdir -p {S['home']} /opt/blender /kaggle/working/salida && tar xf {tar} -C {S['home']}")
sh("apt-get install -y -q libxi6 libxrender1 libxxf86vm1 libxfixes3 libxkbcommon0 libsm6 libegl1 >/dev/null")
sh(f"curl -sfL https://download.blender.org/release/Blender{S['v'][:3]}/blender-{S['v']}-linux-x64.tar.xz | tar xJ -C /opt/blender --strip-components=1")
env = {**os.environ, "HOME": S["home"], "PATH": "/opt/blender:" + os.environ["PATH"]}
sh("nvidia-smi -L; blender -b --python-expr \"import bpy; p = bpy.context.preferences.addons['cycles'].preferences; "
   "p.compute_device_type = 'OPTIX'; p.get_devices(); print('CYCLES DISPOSITIVOS:', [(d.name, d.type) for d in p.devices])\"", env=env)
try:
    sh(f"mkdir -p {S['salida']} && cd {S['home']} && {S['cmd']}", env=env)
finally:  # Kaggle no sigue enlaces simbólicos: lo escrito en la salida se copia a /kaggle/working/salida, también si falla a medias
    sh(f"cp -a {S['salida']}/. /kaggle/working/salida/", env=env)
'''


def blender_kaggle(tid, cmd, rutas, salida):
    with tempfile.TemporaryDirectory() as tmp:
        casa = Path.home()
        tar = Path(tmp, "d.tar")
        subprocess.run(["tar", "-C", str(casa), "-cf", str(tar), *[str(Path(p).relative_to(casa)) for p in rutas]], check=True)
        kaggle_correr(tid, tar, KAGGLE_BLENDER % json.dumps({"v": BLENDER, "cmd": cmd, "salida": str(salida), "home": str(casa)}), Path(tmp, "out"))
        for lg in Path(tmp, "out").glob("*.log"):  # el log de Kaggle no va a la carpeta de salida
            shutil.move(str(lg), DB.parent / f"{tid}.log")
        salida.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-a", f"{tmp}/out/.", str(salida)], check=True)


def blender(o):
    casa = Path.home()
    script = Path(o.script).expanduser().absolute()
    es_archivo = script.is_file()
    rutas = [p for p in [script if es_archivo else None, *[Path(a).expanduser().absolute() for a in o.archivos.split(",") if a]] if p]
    salida = Path(o.salida).expanduser().absolute()
    salida.relative_to(casa)  # lo que va y viene tiene que vivir bajo ~ (la nube usa tu misma ruta de HOME)
    c = db()
    horas = o.horas
    destino = o.destino
    if destino == "auto":  # Modal primero (rápido, centavos); Kaggle (gratis, con cola) solo si no alcanza el crédito y es --sfw
        destino = elegir(False, modal_listo(), gasto_modal_mes(c), horas, kaggle_listo(), kaggle_horas() if o.sfw else 0.0, o.sfw)
        if destino == "local":
            sys.exit("ni Modal ni Kaggle disponibles: corre el script a mano por la cola gpu de pueue")
    if destino == "kaggle" and not o.sfw:
        sys.exit("a Kaggle solo van trabajos marcados --sfw (banean cuentas por NSFW)")
    tid = re.sub(r"[^a-z0-9-]", "-", o.nombre.lower()) + "-" + time.strftime("%m%d%H%M%S")
    print(f"{tid} -> {destino}")
    cmd = f"bash {script}" if es_archivo else o.script
    if o.ver:
        return
    if destino == "modal":  # modal_blender.py anota su propio gasto en la base
        sh("modal", "run", AQUI / "modal_blender.py", "--script", o.script, "--archivos", o.archivos, "--salida", salida, "--id", tid)
        return
    c.execute("insert into trabajos values(?,?,?,?,?,?,?,?,?,?)", (tid, f"blender:{o.nombre}", "kaggle", "corriendo", ahora(), ahora(), None, horas, 0, cmd))
    c.commit()
    try:
        blender_kaggle(tid, cmd, rutas, salida)
        estado = "hecho"
    except Exception as e:
        estado = f"falló: {e}"[:200]
        print(estado, file=sys.stderr)
    c.execute("update trabajos set estado=?, fin=? where id=?", (estado, ahora(), tid)); c.commit()
    if estado != "hecho":
        sys.exit(1)


def estado(o):
    c = db()
    for fila in c.execute("select id, destino, estado, inicio, fin, costo from trabajos order by creado desc limit ?", (o.n,)):
        print(" | ".join("" if x is None else (f"{x:.2f} USD" if isinstance(x, float) else str(x)) for x in fila))
    print(f"Modal este mes: {gasto_modal_mes(c):.2f} de {PRESUPUESTO_MODAL:.0f} USD"
          + ("" if modal_listo() else " (Modal sin conectar: falta `modal setup`)"))
    print(f"Kaggle: {kaggle_horas():.1f} h de GPU esta semana" if kaggle_listo() else "Kaggle sin conectar: falta el token")
    print("Gráfica local:", "libre" if gpu_libre() else "ocupada o en pausa")


def main(argv=None):
    p = argparse.ArgumentParser(prog="relevo", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("lora", help="entrenar un LoRA SDXL con kohya")
    l.add_argument("--nombre", required=True)
    l.add_argument("--dataset", required=True, help="carpeta tipo kohya (subcarpetas N_concepto con .txt)")
    l.add_argument("--base", default="Illustrious-XL-v2.0.safetensors")
    l.add_argument("--pasos", type=int, default=3000)
    l.add_argument("--horas", type=float, default=2.5, help="estimado, para decidir si alcanza el crédito")
    l.add_argument("--destino", choices=["auto", "local", "modal", "kaggle"], default="auto")
    l.add_argument("--sfw", action="store_true", help="el dataset no tiene desnudos: puede ir a Kaggle")
    l.add_argument("--salida", default=str(SALIDA))
    l.add_argument("--ver", action="store_true", help="solo decir a dónde iría, sin lanzarlo")
    l.add_argument("extra", nargs="*", help="argumentos extra para kohya, después de --")
    l.set_defaults(f=lora)
    b = sub.add_parser("blender", help="un render de Blender (Cycles) en Modal o Kaggle; usa `pueue add -g relevo -- relevo blender ...` para encolarlo")
    b.add_argument("--nombre", required=True)
    b.add_argument("--script", required=True, help="un .sh bajo ~ o un comando (blender -b -P ~/x.py -- ...)")
    b.add_argument("--archivos", default="", help="rutas bajo ~ separadas por coma (carpetas enteras valen)")
    b.add_argument("--salida", required=True, help="carpeta bajo ~: lo que se escriba ahí vuelve a la misma ruta")
    b.add_argument("--destino", choices=["auto", "modal", "kaggle"], default="auto")
    b.add_argument("--sfw", action="store_true", help="sin desnudos: puede ir a Kaggle")
    b.add_argument("--horas", type=float, default=0.25, help="estimado, para decidir si alcanza el crédito")
    b.add_argument("--ver", action="store_true")
    b.set_defaults(f=blender)
    r = sub.add_parser("_correr"); r.add_argument("id"); r.set_defaults(f=correr)
    e = sub.add_parser("estado", help="trabajos, crédito de Modal, cuota de Kaggle"); e.add_argument("-n", type=int, default=15)
    e.set_defaults(f=estado)
    o = p.parse_args(argv)
    o.f(o)


if __name__ == "__main__":
    main()
