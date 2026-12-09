import json, os, subprocess, sys, tempfile
from pathlib import Path

os.environ["RELEVO_DB"] = tempfile.mktemp(suffix=".db")
import relevo as r


def test_elegir():
    assert r.elegir(True, True, 0, 2, True, 30, True) == "local"
    assert r.elegir(False, True, 0, 2, True, 30, False) == "modal"
    assert r.elegir(False, True, 29, 2, True, 30, True) == "kaggle"   # sin crédito de Modal
    assert r.elegir(False, True, 29, 2, True, 30, False) == "local"   # NSFW nunca a Kaggle
    assert r.elegir(False, False, 0, 2, True, 1, True) == "local"     # a Kaggle no le alcanza la cuota


def test_gpu_libre():
    t = lambda g, st: {"group": g, "status": st}
    corriendo = {"groups": {"gpu": {"status": "Running"}}, "tasks": {"1": t("gpu", {"Running": {}})}}
    hecho = {"groups": {"gpu": {"status": "Running"}}, "tasks": {"1": t("gpu", {"Done": {}}), "2": t("default", {"Running": {}})}}
    pausa = {"groups": {"gpu": {"status": "Paused"}}, "tasks": {}}
    assert not r.gpu_libre(corriendo) and r.gpu_libre(hecho) and not r.gpu_libre(pausa)
    assert not r.gpu_libre({"groups": {"gpu": {"status": "Running"}}, "tasks": {"1": t("gpu", "Queued")}})


def test_receta():
    loc, kag, mod = (r.args_lora("x", 100, d) for d in ("local", "kaggle", "modal"))
    assert "--fp8_base" in loc and "--fp8_base" not in mod
    assert "bf16" not in " ".join(kag) and "--full_bf16" in mod
    a = r.rellenar(mod, "/b.st", "/d", "/s")
    assert a[a.index("--pretrained_model_name_or_path") + 1] == "/b.st" and "/s/logs" in a


def test_cuota():
    assert r.horas_de_cuota(json.dumps([{"type": "GPU", "remaining": "27.5 hours"}])) == 27.5
    assert r.horas_de_cuota("no es json") == 0.0


def test_ver_no_encola():
    with tempfile.TemporaryDirectory() as d:
        out = subprocess.run([sys.executable, "relevo.py", "lora", "--nombre", "Prueba", "--dataset", d, "--destino", "modal", "--ver"],
                             capture_output=True, text=True, cwd=Path(__file__).parent, check=True).stdout
        assert out.startswith("prueba-") and "-> modal" in out


def test_kaggle_sin_maquina_pasa_a_local(monkeypatch):
    c = r.db()
    spec = {"tipo": "lora", "nombre": "x", "pasos": 5, "extra": [], "dataset": "/d", "base": "b", "args": [], "salida": "/s"}
    c.execute("insert into trabajos values('t1','x','kaggle','en cola','2026-12-03',null,null,1,null,?)", (json.dumps(spec),)); c.commit()
    def sin(tid, spec): raise r.SinMaquina("no dio máquina")
    monkeypatch.setattr(r, "correr_kaggle", sin)
    cmds = []
    monkeypatch.setattr(r.subprocess, "run", lambda cmd, **k: cmds.append(cmd))
    r.correr(type("O", (), {"id": "t1"}))
    destino, estado, s = r.db().execute("select destino, estado, spec from trabajos where id='t1'").fetchone()
    assert (destino, estado) == ("local", "en cola") and "--fp8_base" in json.loads(s)["args"]
    assert cmds[0][:4] == ["pueue", "add", "-g", "gpu"]


def test_blender_ver_y_kaggle_pide_sfw():
    casa = Path.home()
    base = [sys.executable, "relevo.py", "blender", "--nombre", "Prueba", "--script", "echo hola", "--salida", str(casa / "x-salida")]
    out = subprocess.run(base + ["--destino", "modal", "--ver"], capture_output=True, text=True, cwd=Path(__file__).parent, check=True).stdout
    assert out.startswith("prueba-") and "-> modal" in out
    assert subprocess.run(base + ["--destino", "kaggle"], capture_output=True, text=True, cwd=Path(__file__).parent).returncode != 0
    assert subprocess.run(base[:-1] + ["/tmp/fuera", "--destino", "modal", "--ver"], capture_output=True, cwd=Path(__file__).parent).returncode != 0  # fuera de ~
