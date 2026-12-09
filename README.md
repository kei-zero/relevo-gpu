# Relevo

Manda trabajos de GPU a donde haya gráfica libre: tu tarjeta local (cola `gpu` de pueue) si está
libre; si no, Modal (L4 de 24 GB, dentro de un presupuesto mensual); si no, Kaggle (2×T4 gratis, solo con `--sfw`).

Sirve para entrenar LoRAs SDXL con kohya, correr tandas de ComfyUI y renderizar con Blender (Cycles).
En la nube se usan tus mismas rutas (`$HOME` incluido), así el script que corre en tu máquina corre allá sin tocarlo
y la salida vuelve a la misma carpeta.

## Instalar

Hace falta Linux o macOS, Python 3.10+, [uv](https://docs.astral.sh/uv/) y [pueue](https://github.com/Nukesor/pueue) (con `pueued` corriendo).

```sh
git clone https://github.com/kei-nyxseth/relevo-gpu ~/relevo && ln -s ~/relevo/relevo.py ~/.local/bin/relevo
uv tool install modal && modal setup                      # cuenta en modal.com (pide tarjeta; trae crédito gratis al mes)
uv tool install kaggle --with six && kaggle auth login    # opcional: cuenta en kaggle.com con teléfono verificado
pueue group add gpu                                       # solo si tienes gráfica local; un trabajo a la vez
relevo estado                                             # debe mostrar Modal y Kaggle conectados
```

Las llaves quedan donde las dejan `modal` y `kaggle` (`~/.modal.toml`, `~/.kaggle/`); Relevo no guarda ninguna.

Prueba de punta a punta (un cuadro del cubo de Blender, centavos en Modal):

```sh
relevo blender --nombre cubo --script ~/relevo/ejemplos/cubo.sh --archivos ~/relevo/ejemplos/cubo.py --salida ~/relevo-prueba --sfw
```

## Ajustes

| Variable | Por defecto | Qué es |
|---|---|---|
| `RELEVO_PRESUPUESTO` | `30` | USD al mes que puede gastar en Modal; al llegar, deja de mandar ahí |
| `RELEVO_IA` | `~/ia` | carpeta de trabajo local: `ComfyUI/`, `sd-scripts/` (kohya con su `.venv`), `entrenar/salida/`, `salidas/` |
| `RELEVO_BLENDER` | `5.3.0` | versión de Blender que se instala en la nube; pon la de tu máquina |
| `RELEVO_DB` | `~/.local/share/relevo/relevo.db` | registro de trabajos y gasto |

Lo demás se edita en el código: los modelos base que la nube baja de Hugging Face (`BASES` en `relevo.py`, `MODELOS` en
`modal_comfy.py`), los commits fijados de kohya y ComfyUI (pon los de tu instalación para que salga igual) y la gráfica de Modal (`gpu="L4"`).

El gasto de Modal lo calcula Relevo (duración × tarifa de la L4), porque la API de facturación de Modal es solo de planes Team.

## LoRA

```sh
relevo lora --nombre mi-lora --dataset ~/ia/entrenar/dataset          # decide solo
relevo lora --nombre mi-lora --dataset ~/ia/entrenar/dataset --ver    # solo dice a dónde iría
relevo lora ... --destino modal -- --network_dim 64                   # forzar destino y pasar flags a kohya
relevo estado                                                         # trabajos, crédito de Modal, cuota de Kaggle
pueue log <id>                                                        # el log de cualquier trabajo
```

- Cada trabajo es una tarea de pueue que corre `relevo _correr <id>`: en el grupo `gpu` si es local,
  en el grupo `relevo` (lo crea solo) si va a la nube. La salida llega a `~/ia/entrenar/salida/<id>/` (local: a `salida/`).
- El dataset es una carpeta tipo kohya (subcarpetas `N_concepto` con imágenes y `.txt`).
- La receta está en `args_lora`; en la nube quita `--fp8_base` y el estado, y en Kaggle entrena en fp16 (la T4 no tiene bf16).
- Local usa `~/ia/sd-scripts` y el checkpoint de `~/ia/ComfyUI/models/checkpoints`. Sin gráfica local no crees el grupo `gpu`:
  todo irá a la nube.
- Kaggle prohíbe NSFW y banea cuentas: sin `--sfw` nunca se manda ahí.
- Kaggle da máquina en ~1 min o deja el kernel en cola sin fin: Relevo espera 4 min, lo borra y reintenta (6 veces);
  si ninguno arranca, pasa el trabajo a la cola local.

## Tandas de ComfyUI en Modal

```sh
modal run modal_comfy.py --script ~/ia/tandas/prueba.sh --archivos ~/ia/generar.py,~/ia/referencias
```

- El contenedor imita tu máquina: ComfyUI en `~/ia/ComfyUI`, `127.0.0.1:8188`, el mismo `HOME` y `magick` 7.
  La tanda que corre en tu gráfica corre ahí sin cambios.
- El script y lo de `--archivos` deben vivir bajo `~/ia` y se suben con su ruta. Lo que la tanda escriba en
  `~/ia/salidas` regresa a tu `~/ia/salidas`, también si falla a medias.
- Los modelos de la tabla `MODELOS` se bajan de Hugging Face al volumen `relevo` una vez.
  De `~/ia/ComfyUI/models/loras` solo se suben los LoRA cuyo nombre aparece en los scripts de la tanda.
- Nodos extra: `ComfyUI_IPAdapter_plus`, fijado por commit. Otro nodo se agrega en la imagen.
- El gasto queda en `relevo.db` como destino `modal`, así que cuenta para el presupuesto del mes.
- No pasa por `relevo` ni por pueue: se corre directo y siempre va a Modal.
- Lanzar varias a la vez puede dar "App create rate limit exceeded"; se relanza a mano.

## Renders de Blender (Cycles) en Modal o Kaggle

```sh
relevo blender --nombre escena --script ~/render/tanda.sh --archivos ~/render/escena --salida ~/render/salida [--sfw]
relevo blender --nombre uno --script 'blender -b ~/render/a.blend -f 1' --archivos ~/render/a.blend --salida ~/render/salida
pueue add -g relevo -l "mi render" -- relevo blender ...     # para encolarlo; sin pueue corre en primer plano
modal run modal_blender.py --script <tanda.sh o comando> --archivos <rutas> --salida <carpeta>   # directo a Modal, sin `relevo`
```

- `--destino auto` (por defecto): Modal si hay presupuesto; si no y es `--sfw`, Kaggle; si no, avisa.
  Kaggle es gratis (30 h/semana) pero con cola impredecible; Modal son centavos y arranca en segundos.
- `--script` es un `.sh` o un comando. Lo que va en `--script`, `--archivos` y `--salida` debe vivir bajo `~`: se sube con su
  ruta y el contenedor tiene tu mismo `HOME` y Blender en el PATH. Lo que se escriba en `--salida` regresa a la misma ruta.
- Antes de la tanda se imprime `CYCLES DISPOSITIVOS` (L4: CUDA y OPTIX; T4 en Kaggle) para comprobar que renderiza en GPU.
- Para muchos cuadros: un solo proceso de Blender por tanda y `use_persistent_data` (en una prueba bajó de 1.0 a 0.38 s por cuadro).
  El denoiser de OptiX no arranca en Modal: usa OpenImageDenoise.

## Pruebas

```sh
uv run --with pytest pytest -q
```
