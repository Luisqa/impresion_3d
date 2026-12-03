# Foto3D Tapete — Reconstrucción 3D desde fotos sobre tapete en centímetros

Aplicación web local para convertir varias fotografías de un objeto colocado sobre un tapete dividido en centímetros (tapete de corte) en un modelo 3D sólido, cerrado (*watertight*) y escalado directamente en **milímetros**, listo para descargar en los formatos más comunes de impresión 3D (**3MF**, **STL binario**, **STL ASCII**, **OBJ** y **PLY**).

## Cómo iniciar la aplicación

```bash
cd /Users/imac/impresion_3d
/Users/imac/impresion_3d/.venv/bin/python run.py
```

Se abrirá automáticamente en tu navegador en `http://127.0.0.1:8000`.

## Consejos para fotografiar el objeto y obtener máxima precisión

1. **Referencia fija en el tapete**: Elige un rectángulo conocido de la cuadrícula (por ejemplo `14 × 14 cm` o `20 × 20 cm`) alrededor del objeto.
2. **Mismo orden de esquinas en cada foto**: Al calibrar cada vista, coloca las 4 esquinas siempre sobre los **mismos 4 cruces** del tapete en este orden:
   - **1 (F-Izq)**: Esquina frontal izquierda
   - **2 (F-Der)**: Esquina frontal derecha
   - **3 (T-Der)**: Esquina trasera derecha
   - **4 (T-Izq)**: Esquina trasera izquierda
   *(Activa "Auto-ajuste a cruce 1 cm" para que los puntos encajen exactamente en la intersección de las líneas).*
3. **Número de vistas**: Toma entre **8 y 24 fotos** rodeando el objeto (por ejemplo cada 15°–30°) con buena iluminación uniforme y sin sombras duras.
4. **Silueta limpia**: Si alguna sombra o reflejo queda marcado como parte del objeto, usa `+ Pincel objeto` o `- Pincel fondo` para corregirlo al instante.
5. **Descarga para imprimir**:
   - **`.3MF`** *(Recomendado)*: Incluye unidades exactas en milímetros para Bambu Studio, PrusaSlicer, OrcaSlicer y Cura.
   - **`.STL` (Binario / ASCII)**: Formato universal de impresión 3D (1 unidad = 1 mm).
   - **`.OBJ` / `.PLY`**: Para edición adicional en Blender o software CAD.

## Ejecutar pruebas automáticas

```bash
cd /Users/imac/impresion_3d
/Users/imac/impresion_3d/.venv/bin/python -m unittest discover -s tests -v
```
