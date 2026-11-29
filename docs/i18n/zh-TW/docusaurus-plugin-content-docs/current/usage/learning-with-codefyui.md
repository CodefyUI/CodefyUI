---
sidebar_position: 0.5
title: 用 CodefyUI 學習
description: 給學生的第一個小時：安裝、跟著導覽、做出第一個圖、訓練第一個模型、讀懂錯誤、請 Copilot 教你而不是替你做，以及接下來該打開哪些範例。
---

# 用 CodefyUI 學習

這一頁是寫給學生的。大約一小時，你會從什麼都沒裝，走到一個自己看得懂的手寫數字分類模型，也會學到怎麼找到「讓你變強」而不是「替你做完」的幫助。

**這一小時之後，你能夠：**

- 建立並執行一個圖，並說出每個節點對張量做了什麼；
- 訓練一個模型，讀懂它的損失曲線與測試準確率；
- 讀懂錯誤訊息，找到它指名的節點，並修好它；
- 把 Copilot 當成家教：它會問你問題，而不是直接幫你改圖。

**你需要：** 一台筆電（Windows、macOS 或 Linux，不需要 GPU）；會一點 Python 有幫助，但不是必要。請預留 60 到 75 分鐘。

## 安裝與啟動 {/* #install-and-start */}

如果老師給了你一個共用 CodefyUI 的網址，直接打開它，跳到[第一個小時](#the-first-hour)。否則先安裝一次：

```bash
# macOS / Linux
curl -fsSL https://raw.githubusercontent.com/CodefyUI/CodefyUI/main/install.sh | bash
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/CodefyUI/CodefyUI/main/install.ps1 | iex"
```

接著啟動伺服器，打開 [http://localhost:8000](http://localhost:8000)：

```bash
cdui start
```

`cdui start` 會在背景持續執行；`cdui status` 查看狀態，`cdui stop` 停止它。細節與出問題時怎麼辦，見[安裝](/getting-started/installation)。

## 第一個小時 {/* #the-first-hour */}

### 1. 跟著導覽走一遍（5 分鐘） {/* #1-take-the-tour-5-minutes */}

打開工具列的**設定**彈出視窗，按下**新手指引**旁的**開始**。它會一次介紹一個主要區域：節點面板、側邊面板、畫布、節點設定面板、**執行**、裝置、範例圖庫、結果面板與**設定**。用**下一步**或方向鍵前進。

:::tip 檢查點
你能說出現成的範例在哪裡找（**範例圖庫**），以及執行的輸出會出現在哪裡（下方的結果面板）。
:::

### 2. 做出你的第一個圖（15 分鐘） {/* #2-build-your-first-graph-15-minutes */}

照著[你的第一個圖](./first-graph)做。你會串起 `TensorInput -> Reshape -> Softmax -> Print`，加上一個 `Start` 節點，執行它，再點每個節點，在[教學檢視器](./teaching-inspector)裡看張量。

一邊做，一邊寫下每個節點之後的形狀。然後點每個節點，用檢視器顯示的 **shape** 對照你的猜測。「先預測形狀，再檢查」這個習慣，就是後面課程最需要的能力。

:::tip 檢查點
你能解釋為什麼這裡 `Reshape` 的 `shape` 必須是 `1,16`，以及 `Softmax` 對這 16 個數做了什麼（它們都變成正數，而且加起來等於 1）。
:::

### 3. 訓練你的第一個模型（20 分鐘） {/* #3-train-your-first-model-20-minutes */}

1. 按工具列的**範例圖庫**打開範例圖庫，選**快速開始**，再選 **Train CNN on MNIST**，按**在新分頁開啟**。
2. 讀畫布上的註解。它們說明這個圖做什麼，以及執行後該看哪裡。
3. 按**執行**。MNIST 隨 CodefyUI 一起安裝，不需要下載。模型會訓練 5 個 epoch，在筆電 CPU 上需要幾分鐘；想先快速試一次，可以先打開 **Training Pipeline** 卡片，把訓練迴圈的 `epochs` 改成 1。
4. 執行時打開結果面板的**訓練**分頁：epoch、損失與損失曲線會即時更新。
5. 結束後讀**執行紀錄**：**Test accuracy** 那一行（註解說大約 99%），以及預測的數字，它們應該和畫面上的 16 張圖一致。

在查任何資料之前，先問自己：

- 為什麼準確率是用第二個 `split` 設成 `test` 的 `Dataset` 來量？
- 如果學習率大 100 倍，損失曲線會怎樣？

第二題你等一下會和 Copilot 一起驗證。

:::tip 檢查點
你能指出定義網路的節點（`SequentialModel`）、衡量錯得多離譜的節點（損失函數）、更新權重的節點（優化器），以及在沒看過的資料上量測的節點（`EvaluateModel`）。
:::

### 4. 讀懂錯誤（10 分鐘） {/* #4-read-an-error-10-minutes */}

錯誤很正常，而且它帶著資訊。故意製造一個：

1. 回到你的第一個圖，把 `Reshape` 的 `shape` 改回 `-1,784`。
2. 按**執行**。執行會停在 `Reshape`：錯誤提示會用節點的標題指名它，提示上的**顯示**按鈕會選取該節點並把它捲到畫面中。
3. 在**執行紀錄**裡讀完整的錯誤。它會說哪個節點失敗、為什麼；這裡是 16 個數值無法排成每列 784 個。
4. 改好參數，再執行一次，確認錯誤消失。

面對任何錯誤，都問這三個問題：

1. **它指名哪個節點？** 從那裡開始，但原因可能在前一個節點（形狀常常在送到之前就已經錯了）。
2. **它預期什麼、實際拿到什麼？** 形狀錯誤會把兩個形狀都印出來，差異就是線索。
3. **最小的修改是什麼**，能讓兩者一致？

<!-- LEAD: complete from reports/edu-errors.md when the plain-language error hints land. -->
**白話錯誤提示** *（待補：用一句話說明 edu-errors 加入的錯誤提示，出現在哪裡、說些什麼。）*

### 5. 請 Copilot 教你，而不是替你做 {/* #ask-the-copilot-to-teach-not-do */}

Copilot 是一個 AI 代理外掛。從**外掛中心**安裝（工具列**設定**，按**開啟外掛中心**，找到 **Copilot — General Agent**，按**安裝**），或執行 `cdui plugin install graph-copilot`；接著從工具列上它的切換按鈕打開它，在它的 **Settings** 裡選擇供應者與模型。老師可能已經幫你設定好了，也可能用的是本機模型；見 [Graph Copilot](/advanced/graph-copilot)。

Copilot 預設會替你把東西做出來。想學習，就請它教你。CodefyUI 內建三個教學技能，Copilot 會照著做：

| 技能 | 它做什麼 | 試著說 |
| --- | --- | --- |
| `tutor` | 先問你會什麼，從張量來解釋這個圖，先給提示再給答案，一次只建議一個實驗，你沒要求就不改圖 | 「我正在學。教我這個圖怎麼運作，不要改它。」 |
| `explain-graph` | 一個節點一個節點導覽目前開啟的圖，附上每一步之後的形狀、損失函數、優化器與量測的東西，深淺照你要求 | 「一步一步解釋這個圖。」或「用一段話解釋它。」 |
| `debug-with-me` | 讀實際的錯誤或指標，指出是哪個節點，解釋原因，建議最小的修改，讓你自己動手 | 「我的執行失敗了。幫我找出原因，但讓我自己修。」 |

想自己指定技能，在訊息框輸入 `/`，從清單中選它；它會和你的下一則訊息一起送出。想確保它什麼都不能改時，把面板切到 **Ask** 模式：在 **Ask** 模式下，它拿不到編輯、儲存或執行的工具。

在第 3 步的 MNIST 圖上，一段好的第一次對話：

1. 「我是初學者。教我一批圖片在這個圖裡會經歷什麼。」
2. 回答它的問題。卡住時，請它給提示，而不是答案。
3. 「我想看看學習率太高會怎樣。先讓我預測。」
4. 自己改 `lr`，預測曲線，執行，再請它比較兩次執行。

Copilot 讀的是真實的執行結果；只要它引用一個數字，就問它出自哪一次執行。它永遠不需要你在對話裡貼密碼或 API key。

:::tip 檢查點
你改過一個參數、預測了會發生什麼、執行了它，並用自己的話向 Copilot 解釋了差異。
:::

## 學習路徑 {/* #learning-paths */}

<!-- LEAD: complete from reports/edu-paths.md when the Learning Paths feature lands. -->
*（待補：用一句話說明範例圖庫裡的學習路徑，也就是來自 `examples/learning_paths.json` 的課程順序，以及在哪裡找到它。）*

## 接下來打開哪些範例 {/* #which-examples-to-open-next */}

下面這些都在**範例圖庫**裡，在 CPU 上離線執行，從幾秒到幾分鐘：

| 下一步 | 範例 | 你會學到 |
| --- | --- | --- |
| 先看資料 | **Inspect a dataset first** | 訓練之前先看筆數、樣本與像素統計 |
| 張量 | **Tensor ops tour** | 各個變形節點對形狀做了什麼 |
| 梯度 | **One backward pass** | 打開 **Capture gradients**，看可以手算驗證的梯度 |
| 誠實的評估 | **Split and check for leaks** | 訓練、驗證與測試的切分，以及為什麼它們不能重疊 |
| 過擬合 | **Early stopping, keep the best** 與 **Dropout narrows the overfit gap** | 讀懂訓練損失與驗證損失之間的差距 |
| 學習率 | **Find a learning rate** 與 **BatchNorm tames a high LR** | 為什麼學習率最重要 |
| 公平比較 | **Five seeds, mean and spread** | 為什麼一次執行不足以宣稱有進步 |
| 經典機器學習 | **Classify Iris with sklearn KNN** 與 **Six classifiers on two moons** | 不是神經網路的模型 |

完整清單見[範例圖庫](./examples-gallery)。如果你的課程使用教學套件（`edu`、`foundations`、`deep`、`rl`、`stats`），老師或你安裝之後，它們的範例會出現在**課程**底下。

## 接下來去哪裡 {/* #where-to-go-from-here */}

- [畫布基礎](./canvas-basics)與[執行圖](./running-graphs)：深入了解編輯器。
- [教學檢視器](./teaching-inspector)：梯度與逐步追蹤。
- [節點參考](./node-reference)：每個節點的 port 與參數。
- [Agent Skills](/advanced/skills)：Copilot 的技能如何運作。
