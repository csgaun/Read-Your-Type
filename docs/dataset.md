# 資料集說明

原始錄音可能錄到環境聲，按鍵紀錄也會顯示輸入內容，因此錄音與切片不放在公開的儲存庫。你可以用下列方法錄製相同格式的資料，或向團隊索取。

## 論文使用的資料

| 資料 | 筆電 | 數量 | 用途 |
|---|---|---|---|
| 十鍵切片（大） | MacBook | 1,000 個，每鍵 100 個 | 五折區塊交叉驗證與訓練 |
| 十鍵切片（小） | MacBook | 400 個，每鍵 40 個 | 獨立錄音測試 |
| 39 鍵錄音 | MacBook | 訓練 5,202 下，測試 838 下 | 雙階段模型 |
| 39 鍵錄音 | MSI | 訓練 6,112 下，測試 2,622 下 | 雙階段模型 |

39 鍵為 `0`–`9`、`a`–`z`、空白、Enter 和 Backspace。訓練數量包含驗證錄音，訓練與測試來自不同場錄音。MSI 的錄音工具從訓練錄音切出 5,039 個片段，從測試錄音切出 2,301 個。太小聲或太靠近其他聲音的按鍵不會切成片段。兩台筆電另外錄了非按鍵聲音，用來訓練 KeyGate。

## 資料格式

`recorder/keyrec.py` 每錄一場會產生一個資料夾：

~~~text
recordings/user-<代號>/session-<時間>/
  audio.wav                      整段錄音
  events.csv                     每次按鍵的 key 與 sample（取樣點位置）
  report.txt                     切割結果
  key_a/key_a_0001_clean.wav     切好的單一按鍵
~~~

片段為 44.1 kHz、單聲道、0.15 秒的 WAV，標籤取自檔名。使用 `--mac-style` 時，檔名結尾為 `_clean`。

## 自行錄製

需要 Python 3.9 以上及麥克風。錄音前請先關閉麥克風的降噪功能。

~~~bash
cd recorder
python -m pip install -r requirements.txt
python keyrec.py --test                       # 檢查麥克風收音
python keyrec.py --user <代號> --mac-style      # 開始錄音，按 Esc 結束並自動切割
~~~

完整步驟見[錄音工具使用說明](../recorder/使用說明.md)。

- 請把不同按鍵混著打。每個鍵分開錄時，模型可能只靠背景聲就猜對。
- 至少錄兩場，讓訓練和測試使用不同的錄音。
- 訓練 KeyGate 時，另外錄一場沒有按下按鍵的聲音，例如敲桌子或點滑鼠。
- 不要輸入密碼或其他私人內容。

## 訓練與測試

從 `model/` 執行。先依[模型說明](../model/README.md)安裝依賴。

~~~bash
# 39 鍵分類器：訓練場次與測試場次分開
python train_cnn.py --arch small_ensemble --split none --raw-clips \
  --raw <訓練場次1> <訓練場次2> --test-raw <測試場次> --name my_39key

# KeyGate：門檻只用驗證場次選
python train_key_gate.py --train <訓練場次> --val <驗證場次> \
  --non-key <非按鍵場次> --name my_gate

# 切片測試：只考分類器
python test_model.py --ckpt runs/my_39key/best.pt --test <測試場次>

# 整段錄音測試：系統自己找按鍵，回報 correct / wrong / missed / extra 與 LCS
python evaluate_recording.py --ckpt runs/my_39key/best.pt \
  --gate runs/my_gate/key_gate.pt --sessions <測試場次1> <測試場次2>
~~~

`evaluate_recording.py` 不加 `--gate` 就是沒有 KeyGate 的版本。用論文的 MSI 模型與兩場測試錄音執行，會得到表 8 的數字：

| KeyGate | Correct | Wrong | Missed | Extra | LCS recall | LCS precision |
|---|---:|---:|---:|---:|---:|---:|
| 沒有 | 1,375 | 140 | 1,107 | 1,192 | 72.8% | 70.6% |
| 有 | 2,043 | 182 | 397 | 155 | 79.6% | 87.7% |

## 索取論文使用的資料

請在本儲存庫開啟 Issue，說明用途和需要的資料。團隊會依錄音者的意願決定是否提供。
