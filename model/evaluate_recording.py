"""用整段錄音評估系統：自己找按鍵、認按鍵，再和按鍵紀錄比對（論文表 6 的 Test 2 與表 8）。

  python evaluate_recording.py --ckpt runs/<分類器>/best.pt --gate runs/<KeyGate>/key_gate.pt \\
    --sessions <場次1> <場次2>

每個場次是 recorder/keyrec.py 的錄音資料夾（audio.wav 與 events.csv）。不加 --gate 就是沒有 KeyGate 的版本。
兩種計分：
  時間配對：輸出與按下時間相差 35 ms 以內算找到，再分成 correct / wrong / missed / extra
  LCS：只比較按鍵順序，recall = LCS / 實際按鍵數，precision = LCS / 輸出數
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

MATCH = int(0.035 * 44100)        # 與 audit_demo.py 相同的配對容許範圍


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


def lcs_length(a, b):
    """最長共同子序列的長度"""
    codes = {k: i for i, k in enumerate(dict.fromkeys([*a, *b]))}
    b = np.array([codes[k] for k in b], dtype=int)
    row = np.zeros(len(b) + 1, dtype=int)
    for k in a:
        best = np.maximum(row[1:], np.where(b == codes[k], row[:-1] + 1, 0))
        row = np.concatenate([[0], np.maximum.accumulate(best)])
    return int(row[-1])


def score(pressed, output):
    """pressed、output 都是依時間排序的 [(取樣點, 按鍵), ...]"""
    pairs = match(np.array([s for s, _ in output], dtype=int), np.array([s for s, _ in pressed], dtype=int))
    correct = sum(output[i][1] == pressed[j][1] for i, j in pairs.items())
    return {"pressed": len(pressed), "output": len(output), "correct": correct,
            "wrong": len(pairs) - correct, "missed": len(pressed) - len(pairs),
            "extra": len(output) - len(pairs),
            "lcs": lcs_length([k for _, k in pressed], [k for _, k in output])}


def summary(r):
    pressed, output = max(1, r["pressed"]), max(1, r["output"])
    return (f"按下 {r['pressed']}  correct {r['correct']} ({r['correct'] / pressed:.1%})  wrong {r['wrong']}  "
            f"missed {r['missed']}  extra {r['extra']}  |  LCS recall {r['lcs'] / pressed:.1%}  "
            f"precision {r['lcs'] / output:.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="train_cnn.py 存的 best.pt")
    ap.add_argument("--gate", default=None, help="train_key_gate.py 存的 key_gate.pt（不加就是沒有 KeyGate）")
    ap.add_argument("--sessions", nargs="+", required=True, help="測試場次資料夾，不要用訓練過的場次")
    ap.add_argument("--cleaning", default="none", help="音訊清理模式，與網站相同（預設 none，不分離人聲）")
    a = ap.parse_args()

    from key_gate import KeyGate
    from realtime import KeyClassifier
    from recording import recognize_uploaded_recording

    classifier = KeyClassifier(a.ckpt)
    gate = KeyGate(a.gate) if a.gate else None
    total = {}
    for folder in map(Path, a.sessions):
        audio, sr = sf.read(folder / "audio.wav", dtype="float32")
        with open(folder / "events.csv", encoding="utf-8") as f:
            pressed = sorted((int(float(r["sample"])), r["key"]) for r in csv.DictReader(f)
                             if r["key"] in classifier.labels)
        keys, _ = recognize_uploaded_recording(audio, sr, classifier, key_gate=gate, cleaning=a.cleaning)
        result = score(pressed, [(round(k["t"] * sr), k["key"]) for k in keys])
        print(f"{folder.name}: {summary(result)}", flush=True)
        total = {k: total.get(k, 0) + v for k, v in result.items()}
    if len(a.sessions) > 1:
        print(f"合計: {summary(total)}")


if __name__ == "__main__":
    main()
