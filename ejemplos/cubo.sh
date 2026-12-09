#!/bin/sh
# Prueba de punta a punta: un cuadro del cubo. Salida: ~/relevo-prueba/cubo.png
set -e
blender -b -P "$(dirname "$0")/cubo.py" -- "$HOME/relevo-prueba/cubo.png"
