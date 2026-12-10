import argparse
import csv
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.metricas import lprr
from ocr.datos import ALTO, ANCHO, DatasetPlacas, colacionar
from ocr.modelo import CRNN, decodificar

def fijar_semilla(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/plates/plates.csv")
    p.add_argument("--salida", default="outputs/ocr")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--overfit", type=int, default=0)
    p.add_argument("--usar_auto", action="store_true")
    p.add_argument("--prob_auto", type=float, default=0.7)
    p.add_argument("--umbral_dos_filas", type=float, default=None)
    p.add_argument("--canales", type=int, default=1, choices=[1, 3])
    return p.parse_args()

# evalua perdida CTC y LPRR en un dataloader
def evaluar_loader(modelo, loader, criterio, device):
    modelo.eval()
    perdida_total = 0.0
    pasos = 0
    preds_all = []
    reales_all = []
    with torch.no_grad():
        for imgs, objetivos, long_obj, textos, _, _ in loader:
            imgs = imgs.to(device)
            objetivos = objetivos.to(device)
            logits = modelo(imgs)
            log_probs = F.log_softmax(logits.float(), dim=2)
            long_in = torch.full((imgs.size(0),), log_probs.size(0), dtype=torch.long, device=device)
            loss = criterio(log_probs, objetivos, long_in, long_obj.to(device))
            perdida_total += float(loss.item())
            pasos += 1
            preds_all.extend(decodificar(logits))
            reales_all.extend(textos)
    return perdida_total / max(pasos, 1), lprr(preds_all, reales_all)

# entrena CRNN y guarda checkpoint con configuracion e historial csv
def entrenar_ocr(args):
    fijar_semilla(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} canales={args.canales} usar_auto={args.usar_auto} umbral_dos_filas={args.umbral_dos_filas} seed={args.seed}")

    criterio = nn.CTCLoss(blank=0, zero_infinity=True)

    if args.overfit > 0:
        ds = DatasetPlacas(
            args.csv,
            split="train",
            aumentar=False,
            limite=args.overfit,
            seed=args.seed,
            canales=args.canales,
            umbral_dos_filas=args.umbral_dos_filas,
        )
        loader = DataLoader(ds, batch_size=min(args.batch, len(ds)), shuffle=True, num_workers=args.workers, collate_fn=colacionar)
        eval_loader = DataLoader(ds, batch_size=min(args.batch, len(ds)), shuffle=False, num_workers=args.workers, collate_fn=colacionar)
        modelo = CRNN(dropout=0.0, canales=args.canales, umbral_dos_filas=args.umbral_dos_filas).to(device)
        optim = torch.optim.Adam(modelo.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="min", factor=0.5, patience=20, min_lr=1e-5)
        inicio = time.perf_counter()
        mejor = 0.0
        for ep in range(1, args.epochs + 1):
            modelo.train()
            for imgs, objetivos, long_obj, _, _, _ in loader:
                imgs = imgs.to(device)
                objetivos = objetivos.to(device)
                optim.zero_grad()
                logits = modelo(imgs)
                log_probs = F.log_softmax(logits.float(), dim=2)
                long_in = torch.full((imgs.size(0),), log_probs.size(0), dtype=torch.long, device=device)
                loss = criterio(log_probs, objetivos, long_in, long_obj.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
                optim.step()
            ev_loss, ev_lprr = evaluar_loader(modelo, eval_loader, criterio, device)
            sched.step(ev_loss)
            if ev_lprr > mejor:
                mejor = ev_lprr
            if ep == 1 or ep % 20 == 0 or ev_lprr >= 1.0:
                print(f"overfit ep={ep} loss={ev_loss:.4f} lprr={ev_lprr:.4f}")
            if ev_lprr >= 1.0:
                break
        dur = time.perf_counter() - inicio
        print(f"overfit_n: {len(ds)} mejor_lprr: {mejor:.4f} epocas: {ep} tiempo_segundos: {dur:.2f}")
        return None

    ds_train = DatasetPlacas(
        args.csv,
        split="train",
        aumentar=True,
        seed=args.seed,
        canales=args.canales,
        umbral_dos_filas=args.umbral_dos_filas,
        usar_auto=args.usar_auto,
        prob_auto=args.prob_auto,
    )
    ds_val = DatasetPlacas(
        args.csv,
        split="val",
        aumentar=False,
        seed=args.seed,
        canales=args.canales,
        umbral_dos_filas=args.umbral_dos_filas,
    )
    loader_train = DataLoader(ds_train, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=colacionar)
    loader_val = DataLoader(ds_val, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=colacionar)

    modelo = CRNN(canales=args.canales, umbral_dos_filas=args.umbral_dos_filas).to(device)
    optim = torch.optim.Adam(modelo.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="min", factor=0.5, patience=10, min_lr=1e-5)

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    best_path = salida / "best.pt"
    hist_path = salida / "historial.csv"

    config_ckpt = {
        "canales": args.canales,
        "umbral_dos_filas": args.umbral_dos_filas,
        "alto": ALTO,
        "ancho": ANCHO,
        "usar_auto": args.usar_auto,
        "prob_auto": args.prob_auto,
        "seed": args.seed,
    }

    mejor_lprr = -1.0
    mejor_val_loss = float("inf")
    mejor_ep = 0
    sin_mejora = 0
    historial = []
    inicio = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        modelo.train()
        loss_tr = 0.0
        pasos = 0
        for imgs, objetivos, long_obj, _, _, _ in loader_train:
            imgs = imgs.to(device)
            objetivos = objetivos.to(device)
            optim.zero_grad()
            logits = modelo(imgs)
            log_probs = F.log_softmax(logits.float(), dim=2)
            long_in = torch.full((imgs.size(0),), log_probs.size(0), dtype=torch.long, device=device)
            loss = criterio(log_probs, objetivos, long_in, long_obj.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
            optim.step()
            loss_tr += float(loss.item())
            pasos += 1
        loss_tr /= max(pasos, 1)

        val_loss, val_lprr = evaluar_loader(modelo, loader_val, criterio, device)
        lr_actual = optim.param_groups[0]["lr"]
        sched.step(val_loss)

        historial.append({
            "epoch": ep,
            "train_loss": f"{loss_tr:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "val_lprr": f"{val_lprr:.6f}",
            "lr": f"{lr_actual:.6g}",
        })

        mejoro = (val_lprr > mejor_lprr) or (mejor_lprr == 0.0 and val_loss < mejor_val_loss)
        if mejoro:
            mejor_lprr = val_lprr
            mejor_val_loss = val_loss
            mejor_ep = ep
            sin_mejora = 0
            torch.save({"state_dict": modelo.state_dict(), "config": config_ckpt}, best_path)
        else:
            sin_mejora += 1

        if ep == 1 or ep % 25 == 0 or mejoro:
            print(f"ep={ep} train_loss={loss_tr:.4f} val_loss={val_loss:.4f} val_lprr={val_lprr:.4f} lr={lr_actual:.6g}")

        if sin_mejora >= args.patience:
            print(f"early_stopping ep={ep} mejor_ep={mejor_ep}")
            break

    dur = time.perf_counter() - inicio
    with hist_path.open("w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_lprr", "lr"])
        escritor.writeheader()
        escritor.writerows(historial)

    print(f"train_muestras: {len(ds_train)} val_muestras: {len(ds_val)}")
    print(f"epocas_ejecutadas: {len(historial)} mejor_epoca: {mejor_ep}")
    print(f"mejor_val_lprr: {mejor_lprr:.4f}")
    print(f"tiempo_segundos: {dur:.2f}")
    print(f"pesos: {best_path.as_posix()}")
    print(f"historial: {hist_path.as_posix()}")
    return best_path

def main():
    args = parsear_args()
    entrenar_ocr(args)

if __name__ == "__main__":
    main()
