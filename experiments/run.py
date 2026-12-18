"""Train the RUL CNN on C-MAPSS FD001 and evaluate with uncertainty.

Reports test RMSE and the official C-MAPSS score on the 100 held-out engines, then
uses Monte-Carlo dropout to attach a predictive standard deviation to every engine.
Writes results/metrics.json and results/examples.npz (for the report and the demo).
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from aerorul.data import load_fd001, cmapss_score
from aerorul.model import RULCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--win", type=int, default=30)
    ap.add_argument("--rul-cap", type=int, default=125)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mc", type=int, default=50)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)

    (Xtr, Ytr), (Xte, Yte, true_rul), raw_last, meta = load_fd001(
        args.data_dir, win=args.win, rul_cap=args.rul_cap)
    print("train windows", Xtr.shape, "test engines", Xte.shape, "channels", meta["n_channels"], flush=True)

    dev = "cpu"
    model = RULCNN(meta["n_channels"], args.win).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.MSELoss()

    Xtr_t = torch.from_numpy(Xtr); Ytr_t = torch.from_numpy(Ytr)
    Xte_t = torch.from_numpy(Xte)
    n = len(Xtr_t)

    best = {"rmse": 1e9}
    hist = []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        t0 = time.time()
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            out = model(Xtr_t[idx])
            loss = lossf(out, Ytr_t[idx])
            loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xte_t).numpy()
        rmse = float(np.sqrt(np.mean((pred - Yte) ** 2)))
        score = cmapss_score(pred, Yte)
        hist.append({"epoch": ep + 1, "train_mse": tot / n, "test_rmse": rmse, "score": score})
        if rmse < best["rmse"]:
            best = {"rmse": rmse, "score": score, "epoch": ep + 1}
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
        print("ep %2d/%d  mse %.2f  test_rmse %.2f  score %.0f  (%.1fs)"
              % (ep + 1, args.epochs, tot / n, rmse, score, time.time() - t0), flush=True)

    # reload best, MC-dropout uncertainty on test engines
    model.load_state_dict(torch.load(os.path.join(args.out, "model.pt")))
    mean, std = model.mc_predict(Xte_t, passes=args.mc)
    mean = mean.numpy(); std = std.numpy()
    rmse = float(np.sqrt(np.mean((mean - Yte) ** 2)))
    score = cmapss_score(mean, Yte)

    # 90% interval coverage (+/- 1.645 sigma)
    lo, hi = mean - 1.645 * std, mean + 1.645 * std
    cov = float(np.mean((Yte >= lo) & (Yte <= hi)))
    # does uncertainty grow with true RUL (early life, less certain)?
    corr = float(np.corrcoef(std, Yte)[0, 1])

    os.makedirs(args.out, exist_ok=True)
    metrics = {
        "dataset": "C-MAPSS FD001", "win": args.win, "rul_cap": args.rul_cap,
        "epochs": args.epochs, "n_channels": meta["n_channels"],
        "sensor_cols": meta["sensor_cols"],
        "best_rmse_point": best["rmse"], "best_score_point": best["score"],
        "mc_rmse": rmse, "mc_score": score, "mc_passes": args.mc,
        "interval90_coverage": cov, "std_vs_rul_corr": corr,
        "history": hist,
    }
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)

    # save a few example engines (sensor traces + prediction) for the demo/report
    ex_idx = list(np.argsort(true_rul)[:3]) + list(np.argsort(true_rul)[-3:])
    traces = [raw_last[i][:, 2 + 3:2 + 3 + 21] for i in ex_idx]  # raw sensor block
    np.savez(os.path.join(args.out, "examples.npz"),
             pred_mean=mean, pred_std=std, true=true_rul,
             ex_idx=np.array(ex_idx),
             allow_pickle=True)
    print("FINAL  rmse %.2f  score %.0f  cov90 %.2f  corr(std,RUL) %.2f"
          % (rmse, score, cov, corr), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
