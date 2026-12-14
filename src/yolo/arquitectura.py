import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--salida", default="outputs/yolo_det/arquitectura.txt")
    return p.parse_args()

# calcula el stride efectivo de cada capa con una pasada de prueba
def _strides_por_capa(nn_model, imgsz):
    strides = {}
    hooks = []

    def registrar(idx):
        def hook(_mod, _inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(t, torch.Tensor) and t.ndim == 4 and t.shape[-1] > 0:
                strides[idx] = str(int(round(imgsz / float(t.shape[-1]))))
        return hook

    for idx, mod in enumerate(nn_model.model):
        hooks.append(mod.register_forward_hook(registrar(idx)))

    nn_model.eval()
    device = next(nn_model.parameters()).device
    with torch.no_grad():
        nn_model(torch.zeros((1, 3, imgsz, imgsz), device=device))

    for h in hooks:
        h.remove()
    return strides

# inspecciona arquitectura separando backbone, neck y cabeza segun model.yaml
def inspeccionar_arquitectura(weights="yolo11n.pt", imgsz=640, salida="outputs/yolo_det/arquitectura.txt"):
    yolo = YOLO(weights)
    nn_model = yolo.model
    yaml_cfg = nn_model.yaml or {}
    n_backbone = len(yaml_cfg.get("backbone", []))
    total_capas = len(nn_model.model)
    strides = _strides_por_capa(nn_model, imgsz)

    filas = []
    totales = {"backbone": 0, "neck": 0, "cabeza": 0}
    for idx, mod in enumerate(nn_model.model):
        tipo = type(mod).__name__
        if idx < n_backbone:
            seccion = "backbone"
        elif idx == total_capas - 1 or tipo == "Detect":
            seccion = "cabeza"
        else:
            seccion = "neck"

        n_params = sum(p.numel() for p in mod.parameters())
        totales[seccion] += n_params
        if hasattr(mod, "stride") and isinstance(mod.stride, torch.Tensor):
            st = ",".join(str(int(s)) for s in mod.stride.tolist())
        else:
            st = strides.get(idx, "na")
        filas.append((idx, seccion, tipo, n_params, st))

    total_params = sum(totales.values())
    lineas = [
        f"modelo={weights} imgsz={imgsz} capas={total_capas} parametros_totales={total_params}",
        f"backbone_params={totales['backbone']} neck_params={totales['neck']} cabeza_params={totales['cabeza']}",
        "indice,seccion,tipo,parametros,stride",
    ]
    for idx, seccion, tipo, n_params, st in filas:
        lineas.append(f"{idx},{seccion},{tipo},{n_params},{st}")

    texto = "\n".join(lineas) + "\n"
    if salida:
        out_path = Path(salida)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(texto, encoding="utf-8")
    return texto, filas, totales

def main():
    args = parsear_args()
    texto, _, _ = inspeccionar_arquitectura(args.weights, imgsz=args.imgsz, salida=args.salida)
    print(texto.strip())
    print(f"guardado: {Path(args.salida).as_posix()}")

if __name__ == "__main__":
    main()
