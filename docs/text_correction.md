# 本地文字校正

結果頁預設開啟「自動轉送 Qwen 校正」。即時辨識每次更新按鍵結果後，前端自動將初步文字及逐鍵真實 Top-3 送給本機後端，不需要按校正按鈕或輸入指令。上傳音檔的辨識結果也使用相同流程。沒有傳送參考答案，也不會修改原始按鍵、聲學準確率或訓練模型。

前端約每 400 ms 啟動一次待處理請求，不因持續打字重新延後計時。每個結果區同時只允許一個校正請求，推論期間收到的新辨識結果只保留最新一份。完成後自動處理最新快照，不累積逐鍵請求。原始辨識立即顯示，校正文字註明已處理到前幾下按鍵。重開一段錄音或切換模型時，不顯示不相符的舊建議。

400 ms 是轉送的合併等待時間，Qwen 推論還有額外延遲，7B 的實際速度需在組員筆電上量測。Mac 瀏覽器預設選 Mac 模型，其他預設 Windows，亦可從模型選單調整。可取消自動校正以單獨使用原辨識。

## Windows

在專案根目錄、既有 Python 環境中執行

```powershell
python -m pip install -r requirements-text-correction.txt
python scripts/download_text_model.py --profile windows
```

再依 README 啟動原有後端與前端，選 Windows 模型。模型為 Qwen/Qwen3-0.6B，CPU 推論，首次使用才載入記憶體。

### 有 NVIDIA 顯卡的 Windows

安裝 [Ollama](https://ollama.com/) 並保持執行，再下載模型（4.68 GB，執行時約需 6 GB 顯存）

```powershell
python scripts/download_text_model.py --profile windows-7b
```

結果頁選「Windows GPU · Qwen2.5-7B」。基礎模型與 Mac 版相同，4-bit 量化格式不同（GGUF Q4_K_M 與 MLX），兩邊輸出可能有差異。

#### windows-7b 的提示與保護

這個設定使用自己的提示（`build_key_prompt`），其他設定沿用原本的提示。

- 只列出信心低於 80% 的按鍵，以及單字裡的數字，附上 Top-3 並依單字排列。
- 提示說明常見錯誤是相鄰鍵、數字鍵在字母上方，並附 4 個自編的示範例子（與測試句不重複）。
- 在有把握的 Enter 分段，單行超過 100 字時在空白處分段。
- 每段修改超過 35%（至少 3 個字元）時保留原文，避免模型改寫內容。

字元錯誤率（%，越低越好）。原提示是 `build_prompt` 目前的版本，三者都用 Qwen2.5-7B：

| 測試文字 | 修正前 | 原提示 | 新提示 |
|---|---:|---:|---:|
| 一般英文句子（40） | 7.2 | 6.0 | 1.7 |
| 隨機漏掉 6% 按鍵的句子（20） | 12.6 | 8.3 | 8.2 |
| 代碼與人名（8） | 8.6 | 15.6 | 21.1 |
| 實際整句輸入的 3 行，依按鍵時間切片段 | 6.8 | 1.4 | 2.0 |
| 同樣 3 行，由系統自己找按鍵 | 17.7 | 15.0 | 8.2 |

前三列不是整句輸入的錄音，而是用未參與訓練的單一按鍵片段拼成。一般句子是 20 個不同句子各拼兩次，代碼與人名是 4 個各拼兩次。3 行實際輸入只有 147 個字元，僅供參考。代碼、人名與隨機字串會變差，這類內容請以原始辨識為準。

## MacBook（Apple Silicon）

在 MacBook 的 Python 環境執行

```sh
python -m pip install -r requirements-text-correction.txt
python scripts/download_text_model.py --profile mac
```

依 README 啟動專案，在結果頁選 Mac 模型。使用 mlx-community/Qwen2.5-7B-Instruct-4bit，權重約 4.28 GB，推論還需要額外記憶體。MLX 需 Apple Silicon，Intel Mac 不適用。此版本需在 Mac 實機驗證。

權重放在 .model-cache/text-windows 或 text-mac，不加入 Git。下載完成後推論使用本機檔案。下載器可在 Windows 預先下載 Mac 權重，但 Windows 無法執行 MLX。

## API

POST /api/correct-text，JSON 包含 original_text、events、profile。events 每項包含 key 與 top，top 必須為 3 組 key/prob，prob 範圍 0 至 1。profile 為 windows、windows-7b 或 mac。回傳 original_text、corrected_text、model、profile。缺少 Top-3 時拒絕校正，不填入預設機率。

資料來自 `model/realtime.py` 的 `KeyClassifier`，依實際聲學分類分數排序回傳 `top`。前端以辨識結果 `result.keys` 建立初步文字，逐鍵擷取 `top.slice(0, 3)` 傳給 API，再將同一份資料放進 Qwen 的輸入。此流程不讀取對照答案。

後端直接將原始文字與逐鍵 Top-3 傳給本地 Qwen，讓模型根據英文拼字與上下文產生校正文字。提示允許補字、刪字及選擇 Top-3 之外的詞。程式只檢查輸出 JSON 格式，沒有字典候選搜尋、編輯成本排序或指定詞替換。

請分開報告原始與校正後的字元錯誤率，保留隨機字串、專有名詞及未見句子作為測試資料，不能用單一句子證明改善。語言模型在本機運作，校正可能改變原本意思。

先交付校正介面與模型載入流程，供組員下載 Mac 7B 後驗證。已移除人工建立 Top-3 的推論範例，沒有使用真實聲學 Top-3 完成的校正效果數據。Mac 7B 尚未在本機下載或執行。

校正需另外等待模型推論，與快速／緩衝聲學辨識延遲分開計算。未下載權重時 API 回傳 503，原始辨識仍可使用。模型安裝及下載指令只需首次設定時執行，完成後重啟後端與網頁，開始即時辨識即可自動校正。MacBook 必須使用 Apple Silicon 才能執行這個 MLX 版本。每份請求上限 256 下按鍵，較長測試請分次錄音。

模型來源

自動化單元測試只驗證介面資料傳遞、格式與錯誤處理，使用替代模型，不作校正效果評估。

前端轉送佇列可使用 Node 22.18+ 或 24 執行 `node --experimental-strip-types --test frontend/tests/correctionQueue.test.mjs`。

- https://huggingface.co/Qwen/Qwen3-0.6B
- https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit
