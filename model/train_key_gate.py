"""訓練二元 KeyGate（按下按鍵 / 非按鍵），資料來自 recorder/keyrec.py 的錄音資料夾。

  python train_key_gate.py --train <session...> --val <session...> [--non-key <session...>] --name win_gate

從每場的 audio.wav 找出所有敲擊候選，再對照 events.csv：
  正例：離按下時間 35 ms 以內的候選
  反例：放開按鍵、其他聲響與純背景。--non-key 的錄音（沒有按下按鍵）全部當反例，
        其中三分之一的時段不訓練，只用來報告誤判次數
候選的去噪、濾波與切割和 recording.py 相同。門檻只用 --val 選，測試場次不要放進來。
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

import config
import features
from key_gate import AUX_DIM, CLIP, PRE_SAMPLES, SR, KeyGateNet, extract_gate_aux_features

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audio_cleaning import reduce_background_sliding
from keystroke_audio import detect_keystrokes_adaptive, highpass_audio

MATCH = int(0.035 * SR)        # 與 audit_demo.py 相同的配對容許範圍
AMBIGUOUS = int(0.060 * SR)    # 35～60 ms 可能是同一下的第二個撞擊，不拿來訓練
MIN_INTERVAL_MS = 60           # 找候選要密，放開聲才不會蓋掉下一次按下
MIN_GAP = int(0.080 * SR)      # 兩次輸出至少相隔 80 ms
BLOCK = 15 * SR                # non-key 錄音每 15 秒一段，每三段留一段只做測試
NON_KEY_REPEAT = 3             # non-key 錄音比打字錄音短很多，訓練時重複使用


def match(peaks, presses):
    """由近到遠一對一配對，回傳 {候選索引: 按下索引}"""
    pairs = []
    for j, press in enumerate(presses):
        lo, hi = np.searchsorted(peaks, [press - MATCH, press + MATCH + 1])
        pairs += [(abs(int(peaks[i]) - int(press)), i, j) for i in range(lo, hi)]
    found, used = {}, set()
    for _, i, j in sorted(pairs):
        if i not in found and j not in used:
            found[i] = j
            used.add(j)
    return found


def load_session(folder, non_key=False):
    folder = Path(folder)
    audio, sr = sf.read(folder / "audio.wav", dtype="float32")
    if sr != SR or audio.ndim != 1:
        raise ValueError(f"{folder}：需要 {SR} Hz 單聲道")
    presses = np.array([], dtype=int)
    if (folder / "events.csv").exists():
        with open(folder / "events.csv", encoding="utf-8") as f:
            presses = np.sort([int(float(r["sample"])) for r in csv.DictReader(f)]).astype(int)
    if non_key and len(presses):
        raise ValueError(f"{folder}：--non-key 的錄音不應該有按鍵紀錄（{len(presses)} 下）")
    peaks = np.asarray(detect_keystrokes_adaptive(audio, SR, min_interval_ms=MIN_INTERVAL_MS)[0], dtype=int)
    clean = np.asarray(highpass_audio(reduce_background_sliding(audio, sr=SR), SR, 250), dtype=np.float32)
    padded = np.pad(clean, (PRE_SAMPLES, CLIP))
    found = match(peaks, presses)
    label = np.zeros(len(peaks), dtype=np.float32)
    label[list(found)] = 1
    distance = np.array([np.abs(presses - p).min() if len(presses) else SR for p in peaks])
    usable = (label == 1) | (distance > AMBIGUOUS)
    return dict(name=folder.name, X=np.stack([padded[p:p + CLIP] for p in peaks]), y=label, usable=usable,
                peaks=peaks, presses=presses, audio=padded)


def background(session, n, rng):
    """離所有候選與按鍵都超過 0.2 秒的純背景"""
    busy = np.sort(np.concatenate([session["peaks"], session["presses"]]))
    out = []
    for p in rng.integers(0, len(session["audio"]) - 2 * CLIP, n * 20):
        i = np.searchsorted(busy, p)
        if all(abs(int(busy[k]) - p) > 0.2 * SR for k in (i - 1, i) if 0 <= k < len(busy)):
            out.append(session["audio"][p:p + CLIP])
            if len(out) == n:
                break
    return np.array(out, dtype=np.float32).reshape(-1, CLIP)


def augment(x, rng):
    """音量 ±6 dB、時間 ±2 ms。物理特徵與音量有關，所以要在取特徵前做"""
    gain = 10 ** (rng.uniform(-6, 6, (len(x), 1)) / 20)
    shift = rng.integers(-88, 89, len(x))
    return (np.stack([np.roll(row, s) for row, s in zip(x, shift)]) * gain).astype(np.float32)


def suppress(peaks, prob, threshold):
    """門檻以上的候選，80 ms 內只留 KeyGate 分數最高的一個"""
    kept = []
    for i in sorted(np.flatnonzero(prob >= threshold), key=lambda i: -prob[i]):
        if all(abs(int(peaks[i]) - int(peaks[j])) >= MIN_GAP for j in kept):
            kept.append(i)
    return sorted(kept)


def detection_score(session, prob, threshold):
    kept = suppress(session["peaks"], prob, threshold)
    hit = len(match(session["peaks"][kept], session["presses"]))
    recall, precision = hit / max(1, len(session["presses"])), hit / max(1, len(kept))
    return 2 * precision * recall / max(1e-9, precision + recall), precision, recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--non-key", nargs="*", default=[])
    ap.add_argument("--name", default="key_gate")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if {Path(p).resolve() for p in a.train} & {Path(p).resolve() for p in a.val}:
        raise SystemExit("--train 與 --val 不可以有同一場錄音")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    train = [load_session(p) for p in a.train]
    other = [load_session(p, non_key=True) for p in a.non_key]
    val = [load_session(p) for p in a.val]
    for s in train + val + other:
        print(f"{s['name']}: 按下 {len(s['presses'])}，候選 {len(s['peaks'])}，"
              f"正例 {int(s['y'].sum())}，反例 {int((s['usable'] & (s['y'] == 0)).sum())}")
    quiet = np.concatenate([background(s, 150, rng) for s in train])
    held = [s["peaks"] // BLOCK % 3 == 2 for s in other]
    noise = [s["X"][~h] for s, h in zip(other, held)] * NON_KEY_REPEAT
    negative = np.concatenate([quiet] + noise)
    X = np.concatenate([s["X"][s["usable"]] for s in train] + [negative])
    y = np.concatenate([s["y"][s["usable"]] for s in train] + [np.zeros(len(negative), dtype=np.float32)])
    print(f"訓練 {len(y)} 個片段：正例 {int(y.sum())}，反例 {int((y == 0).sum())}"
          f"（含背景 {len(quiet)}、non-key 錄音 {len(negative) - len(quiet)}）")

    mel = features.MelSpec().to(dev)

    def spec(x):
        with torch.no_grad():
            return mel(features.max_norm(torch.as_tensor(x).float()).to(dev))

    aux = extract_gate_aux_features(X)
    aux_mu, aux_sd = aux.mean(0), aux.std(0) + 1e-5
    values = torch.cat([spec(X[i:i + 512]).flatten() for i in range(0, len(X), 512)])
    mel_mu, mel_sd = values.mean().item(), values.std().item()

    def inputs(x):
        z = (extract_gate_aux_features(x) - aux_mu) / aux_sd
        return ((spec(x) - mel_mu) / mel_sd)[:, None], torch.as_tensor(z).float().to(dev)

    net = KeyGateNet(aux_dim=AUX_DIM).to(dev)
    weight = torch.tensor(float((y == 0).sum() / y.sum()), device=dev)
    steps = (len(y) + a.bs - 1) // a.bs
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps)
    for ep in range(1, a.epochs + 1):
        net.train()
        total, order = 0.0, rng.permutation(len(y))
        for i in range(0, len(y), a.bs):
            b = order[i:i + a.bs]
            loss = F.binary_cross_entropy_with_logits(
                net(*inputs(augment(X[b], rng))), torch.as_tensor(y[b]).to(dev), pos_weight=weight)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item() * len(b)
        if ep % 5 == 0 or ep == a.epochs:
            print(f"  ep {ep:3d} loss {total / len(y):.3f}")

    net.eval()

    def score(x):
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(net(*inputs(x[i:i + 256]))).cpu().numpy()
                                   for i in range(0, len(x), 256)])

    probs = [score(s["X"]) for s in val]
    table = [(np.mean([detection_score(s, p, t) for s, p in zip(val, probs)], 0), t)
             for t in np.arange(0.05, 1.0, 0.05)]
    # F1 在很寬的門檻範圍內幾乎一樣。取與最佳值相差 0.005 以內的最高門檻，減少誤判
    best = max(row[0][0] for row in table)
    (f1, precision, recall), threshold = [row for row in table if row[0][0] >= best - 0.005][-1]
    print(f"驗證場次：門檻 {threshold:.2f}  找到按下 {recall:.3f}  輸出中真的是按下 {precision:.3f}  F1 {f1:.3f}")
    for s, h in zip(other, held):
        if h.any():
            wrong = len(suppress(s["peaks"][h], score(s["X"][h]), threshold))
            print(f"{s['name']} 沒訓練過的時段：{int(h.sum())} 個聲響，誤判成按鍵 {wrong}")
    out = config.RUN_DIR / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"version": 1, "arch": "key_gate_v1", "aux_dim": AUX_DIM, "mel_mu": mel_mu, "mel_sd": mel_sd,
                "aux_mu": aux_mu.tolist(), "aux_sd": aux_sd.tolist(), "threshold": float(threshold),
                "strong_threshold": float(threshold), "min_interval_ms": MIN_INTERVAL_MS,
                "model": net.cpu().state_dict()}, out / "key_gate.pt")
    print(f"模型存在 {out / 'key_gate.pt'}")


if __name__ == "__main__":
    main()
