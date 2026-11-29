---
sidebar_position: 0.6
title: 用 CodefyUI 教學
description: 用 CodefyUI 帶一堂課：一台共用的伺服器或每位學生各裝一套、教學外掛、透過 git 發放圖與專案、為實驗課寫一個自訂節點、讓 Copilot 使用本機模型，以及一份 90 分鐘的實驗課教案。
---

# 用 CodefyUI 教學

這一頁寫給老師與助教。它涵蓋每門課只需要決定一次的事（學生怎麼使用 CodefyUI、要安裝哪些套件、要不要用 Copilot、用哪個模型），並附上一份可以直接照著上的實驗課教案。學生有自己的一頁：[用 CodefyUI 學習](./learning-with-codefyui)。

## 一台共用的伺服器，還是每位學生各裝一套 {/* #one-shared-instance-or-one-install-per-student */}

| | 每位學生各裝一套 | 一台共用的伺服器 |
| --- | --- | --- |
| 設定 | 每位學生執行安裝程式與 `cdui start` | 你在全班連得到的機器上啟動一台伺服器 |
| 隔離 | 完全隔離：各自的圖、執行、專案與外掛 | 沒有隔離：所有人共用圖、執行、外掛與憑證 |
| 運算 | 每台筆電的 CPU（或 GPU） | 一台機器跑所有人的訓練 |
| 憑證 | 學生各自的 | 伺服器持有的憑證，所有人都在用 |
| 網路 | 安裝後不需要 | 可信任的網路；純 HTTP |
| 適合 | 正式課程、作業、任何要評分的東西 | 素材已準備好的短示範或工作坊 |

**建議每位學生各裝一套。** CodefyUI 沒有使用者帳號。在共用的伺服器上，每位學生都能打開、修改、刪除每一個圖與每一次執行，而伺服器持有的任何憑證都是大家的：[共用的伺服器](./shared-instances)列出了這些憑證（ChatGPT 登入、`.env` 裡的 LLM key、Kaggle、Hugging Face、git）。

### 每位學生各裝一套 {/* #one-install-per-student */}

把[安裝](/getting-started/installation)裡的安裝指令發給學生，請他們在第一堂實驗課之前先執行；第一次安裝會下載 PyTorch，那是最慢的部分。實驗課一開始的幾分鐘，確認 `cdui start` 可以執行、[http://localhost:8000](http://localhost:8000) 打得開。

在同一步驟安裝課程需要的套件，例如：

```bash
cdui plugin install edu foundations stats
```

### 一台共用的伺服器 {/* #one-shared-instance */}

把編輯器開放在網路上（[發佈，在區域網路上提供服務](./publish#6-serving-on-your-lan)）：

```bash
cdui start --host 0.0.0.0 --port 8000
```

在這麼做之前，先了解它開放了什麼：任何連得到這個連接埠的人都能控制這台伺服器，而且走的是純 HTTP。只在可信任的網路上使用，也不要讓伺服器持有任何你不願意和整間教室共用的憑證。需要真正的登入與 TLS 時，改為綁定 loopback，前面再放一個反向代理（[部署](./deployment)）。

綁定網路位址時，每個瀏覽器（包括伺服器本機上的瀏覽器）都不能安裝或移除外掛。請先在伺服器那台機器上用 `cdui plugin install ...` 裝好課程需要的東西；或者，如果你接受教室裡任何人都能安裝程式碼，就用 `CODEFYUI_ALLOW_REMOTE_PLUGIN_INSTALL=1` 啟動伺服器（[外掛中心，透過網路安裝](./plugin-center#installing-over-the-network)）。

## 教學外掛 {/* #the-teaching-plugins */}

從**外掛中心**（工具列**設定**，按**開啟外掛中心**）安裝，或執行 `cdui plugin install <id>`。前六個隨 CodefyUI 一起提供；其餘是從各自儲存庫下載的官方外掛。

| Id | 用途 |
| --- | --- |
| `edu` | 教科書 I 系列實驗課的動手做節點：篩選表格列、滑動視窗（手做卷積）、句子向量、可切換的分類器（KNN、線性、邏輯斯迴歸、SVM、決策樹、隨機森林），以及可堆疊的 MLP 積木與訓練節點 |
| `foundations` | 資料表示與經典機器學習，一步一步來：欄位統計、token embedding、KNN、線性與邏輯斯迴歸、前饋網路；每一步都在 verbose 模式下記錄 |
| `deep` | 每個張量轉換都看得見的視覺與序列模型：殘差區塊、patchify、self-attention、cross-attention 與 multi-head attention |
| `rl` | 強化學習：把 softmax、gather、baseline 與損失拆開呈現的 policy gradient 節點 |
| `stats` | 單一節點完成的描述統計：describe、分組彙總、直方圖、百分位數、相關係數、混淆矩陣，以及表格與圖表檢視 |
| `eval` | 評估管線：JSONL 資料集、提示詞範本、Hugging Face 模型、批次推論與常用指標（exact match、F1、top-k、BLEU、ROUGE-L），以及不同執行之間的比較。會安裝 `transformers` |
| `graph-copilot` | **Copilot — General Agent**：編輯器裡的 AI 代理。搭配下面的教學技能，它會當家教而不是替學生做完。需要 LLM 供應者 |
| `self-learning` | 把一個自由描述的機器學習問題變成逐步的課程：LLM 建立並執行一個圖，外掛再產出附截圖的繁體中文 Markdown 課程、可列印的頁面與一份起始練習。需要 LLM 供應者 |
| `official-template` | 撰寫你自己的外掛的起點：範例節點、預設組合、範例圖、測試與工具面板 |

內建套件的節點在節點面板中會冠上套件名稱，例如 `edu:FilterRows` 或 `foundations:Edu-KNN`，所以學生可以用套件 id 搜尋。套件的範例會出現在範例圖庫的**課程**底下。

## 學習路徑 {/* #learning-paths */}

### 在課堂上使用內建路徑 {/* #use-the-built-in-paths-in-a-class */}

範例圖庫的**學習**檢視（也可以從歡迎畫面與空白畫布上的**一步一步學**進入）有四條路徑、共 20 課，全部建立在內建範例上：**第一步**、**從零開始認識神經網路**、**序列與注意力**與**模型如何訓練與評估**。每一課都能用隨附的資料在 CPU 上離線執行。每一課會顯示**你會學到**、**動手試試**與**自我檢查**；按**在新分頁開啟課程**會打開它的範例，課程卡片則留在側欄**範例**分頁的最上方。

- 把一條路徑當成兩堂實驗課之間的作業：「完成**第一步**的第 1 到 3 課」。
- 用一課當作實驗課的前十分鐘：大家一起打開它、做**動手試試**，再一起討論**自我檢查**。
- 進度（「2 / 5」、**已完成**）只存在每位學生自己的瀏覽器裡，不會送到你或伺服器那裡，所以它不是誰做了什麼的紀錄；需要的話請學生另外繳交。

### 撰寫你自己的路徑 {/* #write-your-own-path */}

路徑存在 CodefyUI 安裝目錄裡的一個檔案：`examples/learning_paths.json`。要加入你自己的路徑，就在它的 `paths` 清單裡加一條。一條只有一課的最小路徑：

```json
{
  "version": 1,
  "paths": [
    {
      "id": "week-1",
      "level": "beginner",
      "title":   {"en": "Week 1: tensors", "zh-TW": "第一週：張量"},
      "summary": {"en": "Shapes before models.", "zh-TW": "先懂形狀，再談模型。"},
      "lessons": [
        {
          "id": "week-1-reshape",
          "example": "Others/Tensor-Ops-Tour",
          "title": {"en": "Reshape keeps the numbers", "zh-TW": "Reshape 不改變數字"},
          "objectives": [
            {"en": "Reshape 24 numbers into a 4 x 6 grid.", "zh-TW": "把 24 個數字重塑成 4 x 6 的方格。"},
            {"en": "Read each result's shape in the log.", "zh-TW": "在紀錄中讀出每個結果的形狀。"}
          ],
          "try": [
            {"en": "Change the first Reshape to 6,4 and run again.", "zh-TW": "把第一個 Reshape 改成 6,4 再執行一次。"},
            {"en": "Set Split chunks to 4. How many rows per piece?", "zh-TW": "把 Split 的 chunks 設成 4。每一塊有幾列？"}
          ],
          "check": [
            {"q": {"en": "Does reshaping 4 x 6 to 1 x 1 x 4 x 6 change any value?", "zh-TW": "把 4 x 6 重塑成 1 x 1 x 4 x 6 會改變任何數值嗎？"},
             "a": {"en": "No; only how the same 24 numbers are indexed.", "zh-TW": "不會；只改變同樣 24 個數字的索引方式。"}}
          ]
        }
      ]
    }
  ]
}
```

規則：

- **每一課都必須指向一個存在的內建範例。** `example` 是 `examples/` 底下該範例的資料夾（放 `graph.json` 的那一個），必須是相對路徑，不能有 `..`、開頭的斜線或反斜線。範例不存在的課會被拿掉，拿掉之後沒有任何課的路徑也會被拿掉。目前還不能使用外掛的範例。
- `id` 只能用小寫英文字母、數字與連字號。課的 `id` 在所有路徑之間都必須唯一，因為進度是用它來記錄的。
- `level` 是 `beginner`、`intermediate` 或 `advanced`。一條路徑有 1 到 12 課；每一課有 2 或 3 個 `objectives`、2 或 3 個 `try`，以及 1 或 2 個 `check` 問題。
- 每一段文字都要同時有 `en` 與 `zh-TW`，不能是空白，最多 600 個字元。不認得的鍵會被拒絕。
- 選用的 `requires` 清單（`"download"`、`"gpu"`、`"plugin:<id>"`）會在課上顯示一個標籤，例如「第一次執行時會下載資料」。
- **每次學習檢視載入這個檔案時都會驗證它。** 違反任何一條規則的檔案會得到**空的清單**（「目前沒有可用的學習路徑。」），並在伺服器紀錄中留下一則指出問題的警告：`learning paths file failed validation (...)`。每次修改後都打開學習檢視確認；開發用的 checkout 也可以執行 `backend/tests/test_learning_paths.py`。

這個檔案屬於安裝的一部分，`cdui update` 可能會覆蓋它。請把你的版本放在課程的儲存庫裡，更新後再複製回去。

## 透過 git 發放圖或專案 {/* #hand-out-a-graph-or-a-project-through-git */}

**單一個圖。** 打開它，按工具列的**匯出** -> **匯出為 JSON**。學生用側欄**圖表**分頁底部的**匯入...**載入檔案；它會開在新分頁，不會取代任何東西。適合一次性的練習。

**把整個實驗課做成一個專案**（圖、資料、自訂節點、說明）。[專案目錄](./project-directories)本身就是一個 git 儲存庫，所以發放方式和任何儲存庫一樣：

1. 建立它：在專案晶片（工具列最左邊）的選單中選**新增專案…**，或執行 `cdui project init my-lab`。
2. 把起始的圖放進 `graphs/`，小型資料檔放進 `assets/data/`，實驗課用的節點放進 `mods/nodes/`（見下文），再加上一份 `AGENTS.md`（見[為你的班級調整 Copilot](#steer-the-copilot-for-your-class)）。
3. 如果實驗課需要外掛，用 `cdui project freeze my-lab` 記下它們的確切版本。
4. 提交並推送到課程使用的 git 主機。
5. 學生打開專案晶片的選單，選**從 git URL 複製…**（僅限 https），貼上網址。專案會帶著它的圖打開。需要固定版本外掛的學生執行 `cdui project restore <資料夾>`。
6. 學生在**版本控制**裡提交自己的成果，推送到自己的 fork 或分支，這也是繳交作業的方式。

`cdui project validate <資料夾>` 會檢查專案裡的每一個圖，適合放在評分腳本或繳交儲存庫的 CI 裡。

## 為實驗課寫一個自訂節點 {/* #write-a-custom-node-for-a-lab */}

當實驗課需要一個 CodefyUI 沒有的節點（你自己的資料集、想讓學生單獨觀察的某個步驟），就在實驗課專案的 `mods/nodes/` 放一個含有 `BaseNode` 子類別的 Python 檔。它會以 `project:<NODE_NAME>` 出現在節點面板中。

- 檔案結構見[專案 mods](./project-directories#project-mods)，節點 API 見[建立自訂節點](/advanced/custom-nodes)。
- 在每位學生同意之前，`mods/` 裡的東西都不會執行：打開或 clone 專案時，會出現一個列出每個檔案的信任提示。先告訴學生會看到它、要讀它；這也是談「執行別人的程式碼」的好時機。
- 修改節點之後，按**重新載入節點**（在工具列上，視窗較窄時在**檔案**選單裡）載入新版本。
- Copilot 內建的 `author-project-node` 技能可以幫你起草這樣的節點。
- 要在多門課重複使用的節點，更適合做成外掛：從 `official-template` 外掛開始。

## 讓 Copilot 使用本機模型 {/* #the-copilot-with-a-local-model */}

Copilot 的請求從瀏覽器送到 CodefyUI 伺服器，再從那裡送到你設定的端點。端點放在教室裡的電腦上時，Copilot 不會把學生的文字、圖或結果送出教室。

1. 安裝 [Ollama](https://ollama.com)（或 LM Studio、vLLM），下載一個支援工具呼叫的模型，例如 `ollama pull qwen3`。Copilot 靠呼叫工具運作；不支援工具呼叫的模型無法讀取或編輯圖。
2. 安裝 Copilot：`cdui plugin install graph-copilot`。
3. 從工具列上的切換按鈕打開 Copilot，打開它的 **Settings**，選 **Custom (OpenAI-compatible)**，把 base URL 設成 `http://127.0.0.1:11434/v1`（Ollama），key 留空，再輸入模型 id。在你按下 **Refresh** 之前，自訂端點不會被查詢模型清單。

base URL 是**從 CodefyUI 伺服器**連過去的，不是從學生的瀏覽器。在共用的伺服器上，把 Ollama 跑在伺服器那台機器上，`127.0.0.1` 就是對的。每位學生各裝一套時，可以讓每台筆電跑自己的模型，或由你為整間教室跑一台模型伺服器（Ollama 用 `OLLAMA_HOST=0.0.0.0` 啟動），學生輸入 `http://<你的機器位址>:11434/v1`。設定與 key 存在各自的瀏覽器裡。供應者與 key 的處理方式見 [Graph Copilot](/advanced/graph-copilot)。

### 為你的班級調整 Copilot {/* #steer-the-copilot-for-your-class */}

- 內建的**教學技能**讓 Copilot 變成家教：`tutor`（教而不是代做）、`explain-graph`（附形狀的忠實導覽）與 `debug-with-me`（一起除錯）。學生在訊息框輸入 `/` 選擇技能，或直接說自己正在學習。見 [Agent Skills](/advanced/skills#the-built-in-skills)。
- 實驗課專案根目錄的 `AGENTS.md` 會加進每一位打開這個專案的人的 Copilot 指示裡，例如：

  ```markdown
  This project is a lab for first-year students.
  Follow the tutor skill: ask before explaining, give a hint before the answer,
  and do not edit the graph unless the student explicitly asks.
  ```

- 放在專案 `skills/<name>/SKILL.md` 的自訂技能（評分標準、這堂課的用語）也會提供給 Copilot，而且優先於同名的內建技能；見 [Agent Skills](/advanced/skills)。
- Copilot 面板裡的 **Ask** 模式會拿掉所有會編輯、儲存或執行的工具。考試形式的練習，可以請學生留在 **Ask** 模式。學生自己就能切換模式，所以這是約定，不是鎖。

## 一份 90 分鐘的實驗課教案 {/* #an-example-90-minute-lab */}

主題：*第一個影像分類器，以及為什麼學習率很重要。* 每位學生各裝一套，Copilot 使用本機模型；實驗課是一個讓學生 clone 的專案。

| 時間 | 活動 | 學生做什麼 | 你確認什麼 |
| --- | --- | --- | --- |
| 0-10 | 準備 | clone 實驗課專案，接受信任提示，打開起始的圖 | 每個人的畫面上都有這個圖 |
| 10-25 | 暖身：形狀 | 建立 `TensorInput -> Reshape -> Softmax -> Print`（[你的第一個圖](./first-graph)）；預測每個形狀，再到檢視器確認 | 請兩位學生說出一個形狀與原因 |
| 25-45 | 第一個模型 | 打開 **Train CNN on MNIST**，把 `epochs` 設成 1，執行；讀訓練分頁與測試準確率 | 每個人都得到一個接近預期的數字 |
| 45-55 | 解說 | 問 Copilot：「一步一步解釋這個圖」（`explain-graph`）；寫下 `Flatten` 之後的形狀 | 比較答案：由各層參數推算（最後一次池化之後的通道數 x 高 x 寬），再用執行結果確認 |
| 55-75 | 實驗 | 每人做一個改動：`lr` x10、x100、/10。預測、執行、和第一次執行比較。用 `tutor` 技能討論 | 把結果收集到白板上；每人只跑一個 seed，所以要討論差異的範圍 |
| 75-85 | 除錯 | 你發一個壞掉的圖（例如 `Linear.in_features` 錯了，或少了 `Flatten`）；學生用 `debug-with-me` 修好，並自己動手改 | 修正只需要改一個參數或一個節點 |
| 85-90 | 收尾 | 每位學生寫一句話：學習率太高會怎樣、要怎麼認出來 | 透過版本控制繳交 |

變化版：經典機器學習的實驗課用 **Classify Iris with sklearn KNN** 搭配 `edu` 或 `foundations` 套件；統計用 `stats` 套件與 **Inspect a dataset first**；公平比較的實驗課用 **Five seeds, mean and spread**。

## 延伸閱讀 {/* #see-also */}

- [用 CodefyUI 學習](./learning-with-codefyui)：學生的第一個小時。
- [教學檢視器](./teaching-inspector)：每個節點的張量、梯度與逐步追蹤。
- [範例圖庫](./examples-gallery)：依主題列出所有內建範例。
- [外掛](/advanced/plugins)與[外掛中心](./plugin-center)。
