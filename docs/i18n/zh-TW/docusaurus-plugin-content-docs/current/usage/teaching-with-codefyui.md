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

**優先選擇每位學生各裝一套。** CodefyUI 沒有使用者帳號。在共用的伺服器上，每位學生都能打開、修改、刪除每一個圖與每一次執行，而伺服器持有的任何憑證都是大家的：[共用的伺服器](./shared-instances)列出了這些憑證（ChatGPT 登入、`.env` 裡的 LLM key、Kaggle、Hugging Face、git）。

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

在這麼做之前，先了解它開放了什麼：任何連得到這個 port 的人都能控制這台伺服器，而且走的是純 HTTP。只在可信任的網路上使用，也不要讓伺服器持有任何你不願意和整間教室共用的憑證。需要真正的登入與 TLS 時，改為綁定 loopback，前面再放一個反向代理（[部署](./deployment)）。

綁定網路位址時，每個瀏覽器（包括伺服器本機上的瀏覽器）都不能安裝或移除外掛。請先在伺服器那台機器上用 `cdui plugin install ...` 裝好課程需要的東西；或者，如果你接受教室裡任何人都能安裝程式碼，就用 `CODEFYUI_ALLOW_REMOTE_PLUGIN_INSTALL=1` 啟動伺服器（[外掛中心，透過網路安裝](./plugin-center#installing-over-the-network)）。

## 教學外掛 {/* #the-teaching-plugins */}

從**外掛中心**（工具列**設定**，按**開啟外掛中心**）安裝，或執行 `cdui plugin install <id>`。前六個隨 CodefyUI 一起提供；其餘是從各自儲存庫下載的官方外掛。

| Id | 用途 |
| --- | --- |
| `edu` | 教科書 I 系列實驗課的動手做節點：篩選表格列、滑動視窗（手做卷積）、句子向量、可切換的分類器（KNN、線性、邏輯斯迴歸、SVM、決策樹、隨機森林），以及可堆疊的 MLP 積木與訓練節點 |
| `foundations` | 資料表示與經典機器學習，一步一步來：欄位統計、token embedding、KNN、線性與邏輯斯迴歸、前饋網路；每一步都在 verbose 模式下記錄 |
| `deep` | 每個張量轉換都看得見的視覺與序列模型：殘差區塊、patchify、self-attention、cross-attention 與 multi-head attention |
| `rl` | 強化學習：把 softmax、gather、baseline 與 loss 拆開呈現的 policy gradient 節點 |
| `stats` | 單一節點完成的描述統計：describe、分組彙總、直方圖、百分位數、相關係數、混淆矩陣，以及表格與圖表檢視 |
| `eval` | 評估管線：JSONL 資料集、提示詞範本、Hugging Face 模型、批次推論與常用指標（exact match、F1、top-k、BLEU、ROUGE-L），以及不同執行之間的比較。會安裝 `transformers` |
| `graph-copilot` | **Copilot — General Agent**：編輯器裡的 AI 代理。搭配下面的教學技能，它會當家教而不是替學生做完。需要 LLM 供應者 |
| `self-learning` | 把一個自由描述的機器學習問題變成逐步的課程：LLM 建立並執行一個圖，外掛再產出附截圖的繁體中文 Markdown 課程、可列印的頁面與一份起始練習。需要 LLM 供應者 |
| `official-template` | 撰寫你自己的外掛的起點：範例節點、preset、範例圖、測試與工具面板 |

內建套件的節點在節點面板中會冠上套件名稱，例如 `edu:FilterRows` 或 `foundations:Edu-KNN`，所以學生可以用套件 id 搜尋。套件的範例會出現在範例圖庫的**課程**底下。

<!-- LEAD: complete from reports/edu-paths.md when the Learning Paths feature lands. -->
*（待補：用一句話說明學習路徑，也就是範例圖庫中來自 `examples/learning_paths.json` 的課程順序，以及老師可以怎麼使用或擴充它。）*

## 透過 git 發放圖或專案 {/* #hand-out-a-graph-or-a-project-through-git */}

**單一個圖。** 打開它，按工具列的**匯出** -> **匯出為 JSON**。學生用側欄**圖表**分頁底部的**匯入...**載入檔案；它會開在新分頁，不會取代任何東西。適合一次性的練習。

**把整個實驗課做成一個專案**（圖、資料、自訂節點、說明）。[專案目錄](./project-directories)本身就是一個 git 儲存庫，所以發放方式和任何儲存庫一樣：

1. 建立它：在專案晶片（工具列最左邊）的選單中選**新增專案…**，或執行 `cdui project init my-lab`。
2. 把起始的圖放進 `graphs/`，小型資料檔放進 `assets/data/`，實驗課用的節點放進 `mods/nodes/`（見下文），再加上一份 `AGENTS.md`（見[為你的班級調整 Copilot](#steer-the-copilot-for-your-class)）。
3. 如果實驗課需要外掛，用 `cdui project freeze my-lab` 記下它們的確切版本。
4. 提交並推送到課程使用的 git 主機。
5. 學生打開專案晶片的選單，選**從 git URL clone…**（僅限 https），貼上網址。專案會帶著它的圖打開。需要固定版本外掛的學生執行 `cdui project restore <資料夾>`。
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

使用本機模型時，學生的文字、圖與結果都不會離開教室：Copilot 的請求從瀏覽器送到 CodefyUI 伺服器，再只從那裡送到你設定的端點。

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
- Copilot 面板裡的 **Ask** 模式會拿掉所有會編輯、儲存或執行的工具。考試形式的練習，可以請學生留在 **Ask** 模式。

## 一份 90 分鐘的實驗課教案 {/* #an-example-90-minute-lab */}

主題：*第一個影像分類器，以及為什麼學習率很重要。* 每位學生各裝一套，Copilot 使用本機模型；實驗課是一個讓學生 clone 的專案。

| 時間 | 活動 | 學生做什麼 | 你確認什麼 |
| --- | --- | --- | --- |
| 0-10 | 準備 | clone 實驗課專案，接受信任提示，打開起始的圖 | 每個人的畫面上都有這個圖 |
| 10-25 | 暖身：形狀 | 建立 `TensorInput -> Reshape -> Softmax -> Print`（[你的第一個圖](./first-graph)）；預測每個形狀，再到檢視器確認 | 請兩位學生說出一個形狀與原因 |
| 25-45 | 第一個模型 | 打開 **Train CNN on MNIST**，把 `epochs` 設成 1，執行；讀訓練分頁與測試準確率 | 每個人都得到一個接近預期的數字 |
| 45-55 | 解說 | 問 Copilot：「一步一步解釋這個圖」（`explain-graph`）；寫下 `Flatten` 之後的形狀 | 比較答案：由各層參數推算（最後一次 pooling 之後的通道數 x 高 x 寬），再用執行結果確認 |
| 55-75 | 實驗 | 每人做一個改動：`lr` x10、x100、/10。預測、執行、和第一次執行比較。用 `tutor` 技能討論 | 把結果收集到白板上；每人只跑一個 seed，所以要討論差異的範圍 |
| 75-85 | 除錯 | 你發一個壞掉的圖（例如 `Linear.in_features` 錯了，或少了 `Flatten`）；學生用 `debug-with-me` 修好，並自己動手改 | 修正只需要改一個參數或一個節點 |
| 85-90 | 收尾 | 每位學生寫一句話：學習率太高會怎樣、要怎麼認出來 | 透過版本控制繳交 |

變化版：經典機器學習的實驗課用 **Classify Iris with sklearn KNN** 搭配 `edu` 或 `foundations` 套件；統計用 `stats` 套件與 **Inspect a dataset first**；公平比較的實驗課用 **Five seeds, mean and spread**。

## 延伸閱讀 {/* #see-also */}

- [用 CodefyUI 學習](./learning-with-codefyui)：學生的第一個小時。
- [教學檢視器](./teaching-inspector)：每個節點的張量、梯度與逐步追蹤。
- [範例圖庫](./examples-gallery)：依主題列出所有內建範例。
- [外掛](/advanced/plugins)與[外掛中心](./plugin-center)。
