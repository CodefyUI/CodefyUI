import type { ExampleTranslations } from './types';

/**
 * Traditional Chinese for the example gallery, keyed by the `path`
 * `/api/examples/list` returns.
 *
 * The English name is the handle in the docs, in `examples/` on disk and in a
 * `run_graph.py` argument, so it is never replaced. `title` is what a card or
 * row shows as its heading in Chinese, with the English name beside it; at
 * most 14 Chinese characters (28 columns), the zh-TW test pins it.
 *
 * A description is one line of at most 40 columns -- what a card, a sidebar
 * row and the detail pane show without cutting -- saying what the graph does
 * and what it is explaining, never what a run needs. A download, a GPU, a
 * pack, a key, a sibling example to run first, and every longer explanation
 * live in a canvas note. `exampleLocales/zh-TW.test.ts` pins the rule.
 */
const zhTW: ExampleTranslations = {
  // ── Usage examples -- the beginner-facing starters ──
  'Usage_Example/Api-Function': {
    title: '用 HTTP 呼叫圖',
    description: '把 POST body 裡的訊息原樣回傳',
  },
  'Usage_Example/CNN-MNIST/InferenceCNN-MNIST': {
    title: '用 CNN 辨識 MNIST',
    description: '載入存好的權重，認出一個數字',
  },
  'Usage_Example/CNN-MNIST/TrainCNN-MNIST': {
    title: '在 MNIST 上訓練 CNN',
    description: '60,000 張訓練，10,000 張測試',
  },
  'Usage_Example/GPT-Mini/TrainGPT-Mini': {
    title: '在 MNIST 上訓練 Transformer',
    description: '注意力用在影像，不只在文字',
  },
  'Usage_Example/HuggingFace-Dataset/TrainCNN-Beans': {
    title: '在豆子資料上訓練 CNN',
    description: '資料集的每一段都是一顆節點',
  },
  'Usage_Example/ResNet-CIFAR10/TrainResNet-CIFAR10': {
    title: '在 CIFAR10 上訓練 ResNet',
    description: '每個區塊只學一個修正量',
  },
  'Usage_Example/ResNet18-CIFAR10-Baseline': {
    title: 'ResNet-18 CIFAR-10 基準',
    description: '每一層都在編輯器裡，不寫 Python',
  },
  'Usage_Example/Segmentation-Synthetic-Shapes': {
    title: '逐像素分割形狀',
    description: '替每個像素標上圓形、方形或背景',
  },

  // ── Classical ML ──
  'Classical/Iris-Sklearn-KNN': {
    title: '用 sklearn KNN 分類 Iris',
    description: '兩個花瓣欄位，五個鄰居投票',
  },
  'Classical/Tabular-Iris-Pipeline': {
    title: 'Iris 表格特徵處理流程',
    description: '每個特徵的平均值最後都接近 0',
  },
  'Classical/Classifier-Showdown-Moons': {
    title: '六種分類器比雙月資料',
    description: '哪一種邊界彎得夠',
  },

  // ── LLM -- embeddings, retrieval, causal-LM training ──
  'LLM/RAG-LLMChat-API': {
    title: '用聊天 API 做 RAG',
    description: '檢索在本機，生成不在本機',
  },
  'LLM/RAG-Local-Offline': {
    title: '完全在本機的 RAG',
    description: '0.5B 模型靠五篇筆記作答',
  },
  'LLM/Sentence-Similarity-zhTW': {
    title: '中文句子相似度',
    description: '四組句子意思相同，用字不同',
  },
  'LLM/TrainCausalLM-TinyStories': {
    title: '用 TinyStories 預訓練',
    description: '從隨機權重到一則短故事',
  },
  'LLM/Word-Embedding-Analogy': {
    title: '詞嵌入類比',
    description: 'King - man + woman 得到 queen',
  },

  // ── Diffusion ──
  'Diffusion/Forward-Process': {
    title: '在數字上做前向擴散',
    description: '加一步雜訊；那個 7 還看得出來',
  },
  'Diffusion/Mini-UNet-Compact': {
    title: 'Mini U-Net 節點',
    description: '跑一步去雜訊，輸出形狀與輸入相同',
  },
  'Diffusion/Toy-Sampling': {
    title: '簡易反向擴散取樣',
    description: '20 步；沒訓練過，輸出仍是雜訊',
  },
  'Diffusion/Train-DDPM-Blobs': {
    title: '在色塊上訓練 DDPM',
    description: '先學會去雜訊，再取樣出新影像',
  },

  // ── Transformer ──
  'Transformer/MoE-TopK-Routing': {
    title: 'MoE 前 k 名路由',
    description: '每個 token 只跑 4 位專家中的 2 位',
  },
  'Transformer/Causal-Attention-From-Scratch': {
    title: '從頭寫因果注意力',
    description: 'Q K^T、縮放、遮罩、softmax、乘上 V',
  },

  // ── RNN ──
  'RNN/RNN-OneStep': {
    title: '把 RNN 展開三步',
    description: '同一組權重，每一步都重複使用',
  },
  'RNN/LSTM-Recall-First-Token': {
    title: 'LSTM 記住第一個詞元',
    description: '把一個 token 帶過 9 步雜訊',
  },
  'Papers/Gradient-Clipping-RNN': {
    title: '梯度裁剪救回 RNN',
    description: '裁剪梯度後 RNN 就學得會',
  },
  'Papers/Autoencoder-MNIST-2D': {
    title: '自編碼器把數字壓成 2D',
    description: '每個數字壓成 2 個數，和 PCA 對照',
  },
  'Papers/LSTM-Forecast-Sine': {
    title: 'LSTM 預測含雜訊波形',
    description: '預測波形的下一個值',
  },
  'Papers/Transformer-Sort': {
    title: 'Transformer 學會排序',
    description: '用自注意力排序 10 個數字',
  },
  'Papers/Weight-Decay-Regression': {
    title: '權重衰減讓擬合平滑',
    description: '同一個網路，有無權重衰減',
  },
  'Papers/Early-Stopping-Regression': {
    title: '依驗證損失提早停止',
    description: '驗證損失回升時就停止訓練',
  },

  // ── Paper reproductions ──
  'Papers/Dropout-Srivastava-2014': {
    title: 'Dropout 2014：縮小過擬合',
    description: '同一個 MLP 加與不加 dropout 0.5',
  },
  'Papers/BatchNorm-Ioffe-2015': {
    title: 'BatchNorm 2015：高學習率',
    description: 'SGD lr 0.5 下的 MLP，有無 BN',
  },
  'Papers/ResNet-Degradation-He-2016': {
    title: 'ResNet 2016：更深也能訓練',
    description: '20 層 MLP：一般與加捷徑',
  },
  'Papers/Adam-Kingma-2015': {
    title: 'Adam 2015：比較三種最佳化器',
    description: '同一個 MLP 用三種最佳化器訓練',
  },
  'Papers/Label-Smoothing-Szegedy-2016': {
    title: '標籤平滑 2016',
    description: '硬標籤與 label smoothing 0.1',
  },
  'Papers/SGDR-Loshchilov-2017': {
    title: 'SGDR 2017：餘弦重啟',
    description: '餘弦重啟與固定學習率',
  },
  'Papers/Vanishing-Gradients-Glorot-2010': {
    title: 'Glorot 2010：梯度消失',
    description: '深層 sigmoid MLP 與 ReLU 版',
  },

  // ── Reinforcement learning ──
  'RL/RLHF-Reward-and-KL': {
    title: 'RLHF 的獎勵與 KL 項',
    description: '一個給答案打分，一個不讓策略跑遠',
  },
  'RL/Reward-Hacking-Shortcut': {
    title: '走捷徑的獎勵駭客',
    description: '訓練集滿分，保留集卻被騙',
  },
  'RL/GRPO-Step-GridWorld': {
    title: '在軌跡上做一步 GRPO',
    description: '每一回合都和同組的回合比較',
  },

  // ── Paper reproductions -- reinforcement learning ──
  'Papers/REINFORCE-CartPole': {
    title: 'REINFORCE 平衡 CartPole',
    description: '直接用回報做策略梯度',
  },
  'Papers/DQN-CartPole': {
    title: 'DQN 平衡 CartPole',
    description: '從經驗回放學出 Q 值',
  },
  'Papers/PPO-CartPole': {
    title: 'PPO 平衡 CartPole',
    description: '裁切比值的策略更新加上 GAE',
  },
  'Papers/QLearning-GridWorld': {
    title: 'Q-learning 走過陷阱格子',
    description: '用 Q 值繞過兩個陷阱走到終點',
  },

  // ── Vision-language-action ──
  'VLA/TrainVLA-PushWorld': {
    title: '在 PushWorld 訓練 VLA',
    description: '該推哪一顆冰球，由指令決定',
  },

  // ── Model architectures -- illustrative forward passes ──
  'Model_Architecture/BERT-Encoder-Transformer': {
    title: 'BERT 編碼器',
    description: '每個 token 都注意到其他每一個',
  },
  'Model_Architecture/BiGRU-SpeechRecognition-RNN': {
    title: 'BiGRU 語音辨識',
    description: '32 幀，每幀 50 個音素分數',
  },
  'Model_Architecture/ConvNeXt-CNN': {
    title: 'ConvNeXt 區塊',
    description: 'patchify stem、一個 7x7、兩個 1x1 卷積',
  },
  'Model_Architecture/DQN-Atari-RL': {
    title: 'DQN 讀 Atari 畫面',
    description: '四張堆疊畫面換四個 Q 值',
  },
  'Model_Architecture/DiT-Diffusion-Transformer': {
    title: 'DiT 擴散 Transformer',
    description: '帶雜訊的 patch 進去，預測的雜訊出來',
  },
  'Model_Architecture/EfficientNet-CNN': {
    title: 'EfficientNet MBConv 區塊',
    description: '先擴張，再 squeeze-excite，最後投影',
  },
  'Model_Architecture/GPT-DecoderOnly-Transformer': {
    title: 'GPT 純解碼器',
    description: '同一個張量同時當輸入與 memory',
  },
  'Model_Architecture/LLaMA-Decoder-Transformer': {
    title: 'LLaMA 純解碼器',
    description: '整個堆疊前先做一次 LayerNorm',
  },
  'Model_Architecture/PPO-Robotics-RL': {
    title: 'PPO 機器人控制器',
    description: '376 個輸入換 17 個動作機率',
  },
  'Model_Architecture/ResNet-SkipConnection-CNN': {
    title: 'ResNet 與跳躍連接',
    description: '捷徑就畫成 Add 節點',
  },
  'Model_Architecture/Seq2Seq-Attention-RNN': {
    title: 'Seq2Seq 加注意力',
    description: '解碼器每一步都查詢 10 個狀態',
  },
  'Model_Architecture/SwinTransformer-Transformer': {
    title: 'Swin Transformer 金字塔',
    description: '64 個 token 併成 16 個更寬的 token',
  },
  'Model_Architecture/TimeSeries-LSTM-RNN': {
    title: 'LSTM 時間序列預測',
    description: '24 筆歷史讀數，輸出一個數字',
  },
  'Model_Architecture/UNet-Segmentation-CNN': {
    title: 'UNet 影像分割',
    description: '每個像素一個 logit，輸出 32x32',
  },
  'Model_Architecture/ViT-ImageClassifier-Transformer': {
    title: 'ViT 影像分類器',
    description: '一張影像變成 16 個 patch token',
  },

  // ── plugin: foundations -- Foundations teaching pack (C1, C2) ──
  'plugin:foundations/C1-3/Kernel-Effects': {
    title: 'C1-3 四種固定 3x3 卷積核',
    description: '邊緣、銳化、垂直邊緣與模糊',
  },
  'plugin:foundations/C2-1/Supervised-Learning-101': {
    title: 'C2-1 監督式學習入門',
    description: '用 160 個點訓練，保留的 40 個點評分',
  },
  'plugin:foundations/C2-2/Concentric-Circles-Failure': {
    title: 'C2-2 線性模型分不開同心圓',
    description: '兩圈點，沒有直線切得開',
  },
  'plugin:foundations/C2-3/Decision-Tree-Iris': {
    title: 'C2-3 Iris 決策樹',
    description: '深度 3 的樹，印成一條條規則',
  },
  'plugin:foundations/C2-3/SVM-RBF-Beats-Circles': {
    title: 'C2-3 SVM RBF 核技巧',
    description: '畫出來的邊界收成一個圈',
  },
  'plugin:foundations/C2-4/MLP-Solves-Circles': {
    title: 'C2-4 MLP 分開同心圓',
    description: '兩道 ReLU 轉折，把圈變成區域',
  },
  'plugin:foundations/C2-4/MLP-Without-Activation': {
    title: 'C2-4 沒有活化函數的深度',
    description: '兩層線性疊起來還是一層',
  },
  'plugin:foundations/C2-5/MLP-Inline-Demo': {
    title: 'C2-5 MLP 單節點示範',
    description: '兩個月牙形；一顆節點擬合又分類',
  },
  'plugin:foundations/C2-5/MLP-MNIST-Training': {
    title: 'C2-5 在 MNIST 訓練 MLP',
    description: '影像攤平，再走 784-128-64-10',
  },
  'plugin:foundations/Classical/Column-Stats-101': {
    title: '逐欄統計入門',
    description: '逐欄印出平均、標準差與最小值',
  },
  'plugin:foundations/Classical/KNN-from-Scratch': {
    title: '從頭寫 Iris KNN',
    description: 'k=5 的多數決，畫成散佈圖',
  },
  'plugin:foundations/Classical/Linear-Logistic-Compare': {
    title: '線性與邏輯迴歸比較',
    description: '同一套骨架，輸出數值或品種',
  },

  // ── plugin: deep -- Deep Models teaching pack (C3, C4, C6) ──
  'plugin:deep/C3-1/Conv2D-Kernel-Effects': {
    title: 'C3-1 Conv2D 特徵圖',
    description: '8x8 影像變 32 張特徵圖，池化成 4x4',
  },
  'plugin:deep/C3-1/LeNet-MNIST-Training': {
    title: 'C3-1 在 MNIST 訓練 LeNet',
    description: '5 個 epoch，測 10,000 個沒看過的數字',
  },
  'plugin:deep/C3-2/UNet-Forward-Shapes': {
    title: 'C3-2 Mini U-Net 前向形狀',
    description: '16 縮到 4 再放大回來，跳接 48 通道',
  },
  'plugin:deep/C3-3/Diffusion-Denoise-Loop': {
    title: 'C3-3 擴散去噪迴圈',
    description: '20 步；U-Net 沒訓練過，輸出仍是雜訊',
  },
  'plugin:deep/C4-1/LSTM-Sequence-Forward': {
    title: 'C4-1 LSTM 讀 10 個詞元',
    description: '10 個隱藏狀態，最後一個另外印出',
  },
  'plugin:deep/C4-2/Co-Reference-Attention': {
    title: 'C4-2 真實文字的自注意力',
    description: '14 個字、25 個 token、25x25 的圖',
  },
  'plugin:deep/C4-3/Transformer-Block-Assembled': {
    title: 'C4-3 前置正規化區塊',
    description: '六顆節點，(1, 5, 8) 進、(1, 5, 8) 出',
  },
  'plugin:deep/C4-4/LLM-Inference-Pipeline': {
    title: 'C4-4 LLM 推論流程',
    description: '一層：提示詞進，隱藏狀態出',
  },
  'plugin:deep/C6-1/World-Model-Next-State': {
    title: 'C6-1 世界模型預測下一步',
    description: '輸入狀態與動作，輸出預測',
  },
  'plugin:deep/C6-2/ViT-Full-Forward': {
    title: 'C6-2 ViT 讀 16 個區塊',
    description: '每塊 4x4 patch 變成 48 維 token',
  },
  'plugin:deep/C6-3/VLM-Cross-Modal-Attention': {
    title: 'C6-3 VLM 跨模態注意力',
    description: '9 塊 patch 讀 4 個文字 token，4 個 head',
  },
  'plugin:deep/C6-4/MoE-Routing': {
    title: 'C6-4 MoE 前 2 名路由',
    description: '逐個 token 印出專家編號與權重',
  },
  'plugin:deep/Diffusion/Cross-Attention-101': {
    title: '交叉注意力入門',
    description: '兩個 head，6 個 query 對上 4 個 key',
  },
  'plugin:deep/Diffusion/Mini-UNet-Expanded': {
    title: 'Mini U-Net 展開版',
    description: '每個區塊都看得到；skip 用 Concat 合併',
  },
  'plugin:deep/LLM/Multi-Head-Causal': {
    title: '多頭因果注意力',
    description: '兩張 5x5 的圖，遮罩處畫上斜線',
  },
  'plugin:deep/LLM/Self-Attention-101': {
    title: '自注意力入門',
    description: '6 個 token，一張誰讀誰的 6x6 圖',
  },
  'plugin:deep/Transformer/Patchify-101': {
    title: '切塊 Patchify 入門',
    description: '影像變成 16 個 token，每個 48 個數字',
  },

  // ── plugin: rl -- Reinforcement Learning teaching pack (C5) ──
  'plugin:rl/C5-1/RL-Trajectory-Mockup': {
    title: 'C5-1 把一回合寫成張量',
    description: '狀態、動作、獎勵與回報',
  },
  'plugin:rl/C5-3/RLHF-Reward-Model': {
    title: 'C5-3 RLHF 獎勵模型',
    description: '未訓練的獎勵頭給兩份回答打分',
  },
  'plugin:rl/C5-4/GRPO-Group-Advantage': {
    title: 'C5-4 GRPO 組內優勢',
    description: '8 個獎勵與組內平均，不用 critic',
  },
  'plugin:rl/RL/Policy-Gradient-101': {
    title: '策略梯度入門',
    description: '一步 REINFORCE：損失與優勢',
  },

  // ── plugin: eval -- Eval pack ──
  'plugin:eval/Eval/AB-Text-Classification': {
    title: '文字分類器 A/B 評估',
    description: '兩個情感分類模型逐筆比較',
  },
  'plugin:eval/Eval/VQA-Shapes': {
    title: 'VQA 評估骨架',
    description: '影像加問題，答案逐筆評分',
  },

  // ── plugin: stats -- Stats teaching pack ──
  'plugin:stats/Stats/Confusion-Matrix-Heatmap': {
    title: '混淆矩陣熱圖',
    description: '真實對上預測，45 列 iris 資料',
  },
  'plugin:stats/Stats/Iris-Describe-Table': {
    title: '一個節點做 Iris describe()',
    description: '四個欄位，各八項統計量',
  },
  'plugin:stats/Stats/Iris-GroupBy-Chart': {
    title: 'Iris 依品種分組作圖',
    description: '三根長條：平均花瓣長度',
  },

  // ── Data and IO examples (feat/examples-data-io) ──
  'Usage_Example/Augment-Then-Train': {
    title: '先擴增再訓練',
    description: '訓練時旋轉數字並調整明暗',
  },
  'Usage_Example/Resume-From-Checkpoint': {
    title: '從檢查點接續訓練',
    description: '10 個 epoch 後存檔，再接著訓練 10 個',
  },
  'Classical/KFold-Cross-Validation': {
    title: 'K 折交叉驗證',
    description: '三份資料、三個誤差、一個平均',
  },
  'Others/Reduce-And-Switch': {
    title: 'Reduce 與 Switch',
    description: '選一個欄位，摺疊成一個數字',
  },
  'Others/Tensor-Ops-Tour': {
    title: '張量運算導覽',
    description: '對同一個網格切分、堆疊、選列、池化',
  },

  // ── Built-ins added after the plugin blocks (papers, concepts, llm) ──
  'Papers/GroupNorm-Wu-2018': {
    title: 'GroupNorm 2018：批次 2',
    description: '一次 2 張：BatchNorm 對上 GroupNorm',
  },
  'RNN/Conv1d-Sequence-Classifier': {
    title: 'Conv1d 分類序列',
    description: '時間卷積用滑動視窗讀 token',
  },
  'RL/Reward-Model-Bradley-Terry': {
    title: '從偏好學獎勵模型',
    description: '訓練前後的 Bradley-Terry 損失',
  },
  'RL/Discounted-Returns': {
    title: '折扣回報',
    description: '一個獎勵、三個 gamma、三種回報',
  },
  'LLM/Data-Mix-Ratios': {
    title: '資料混合比例',
    description: '兩個語料：照原樣混合，再 1:1 混合',
  },
  'Others/One-Backward-Pass': {
    title: '一次反向傳播',
    description: '梯度只會到達被查過的那幾列',
  },
  'Others/Image-Batch-IO': {
    title: '批次讀寫影像',
    description: '寫入 8 張影像，再讀回整個資料夾',
  },
  // ── Practical recipes: data, evaluation, experiments, deploy ──
  'Data/Dataset-Inspection': {
    title: '先檢查資料集',
    description: '數量、樣本與像素統計',
  },
  'Data/Split-And-Leak-Check': {
    title: '切分資料並檢查洩漏',
    description: '切出三份，再檢查有無外洩',
  },
  'Training/Early-Stopping-Best-Checkpoint': {
    title: '提早停止並留最佳權重',
    description: '驗證損失不再進步就停，存最佳權重',
  },
  'Training/Transfer-Frozen-Backbone': {
    title: '凍結骨幹做遷移學習',
    description: '沿用數字骨幹，只用 20 張學新標籤',
  },
  'Evaluation/Multi-Seed-Mean-Std': {
    title: '五個種子的平均與變異',
    description: '同一做法跑五次，報平均與標準差',
  },
  'Evaluation/Checkpoint-Confusion-Matrix': {
    title: '評估存好的檢查點',
    description: '混淆矩陣與各數字的準確率',
  },
  'Evaluation/Compare-Two-Checkpoints': {
    title: '比較兩個檢查點',
    description: '第 1 與第 15 個 epoch 同場比較',
  },
  'Evaluation/Embedding-Projection-2D': {
    title: '把嵌入投影到 2D',
    description: '把分類器的隱藏層用 PCA 投影',
  },
  'Research/LR-Range-Test': {
    title: '找出合適的學習率',
    description: '學習率範圍測試，再用挑出的值訓練',
  },
  'Research/LR-BatchSize-Grid': {
    title: '學習率乘批次大小',
    description: '2x2 的訓練網格，依分數排名',
  },
  'Research/Ablation-Input-Standardization': {
    title: '消融實驗：輸入縮放',
    description: '同一模型，有無輸入縮放',
  },
  'Deploy/Classifier-Service/Train-And-Export': {
    title: '訓練並匯出分類器',
    description: '在 iris 上訓練，存成 safetensors',
  },
  'Deploy/Classifier-Service/Serve-As-Function': {
    title: '用 HTTP 提供分類器',
    description: '載入權重，透過 HTTP 回答',
  },
  'LLM/RAG-Retrieval-Hit-Rate': {
    title: '量測檢索命中率',
    description: 'RAG 檢索器的 hit@1 與 hit@3',
  },
  'LLM/Finetune-Char-LM-Custom-Text': {
    title: '微調小型字元語言模型',
    description: '先學故事，再用事實微調',
  },
};

export default zhTW;
