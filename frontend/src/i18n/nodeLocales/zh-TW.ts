import type { NodeTranslations } from './types';

const zhTW: NodeTranslations = {
  // ── Control ──
  Start: {
    description: '標記執行的進入點，trigger 接到的節點就是起點',
    details:
      '相當於 Scratch 的「當綠旗被點擊」積木：節點本身在執行時不做任何事，也不傳遞資料。trigger 連線是告訴引擎要執行圖上的哪一塊，' +
      '因此通常接到 Dataset 之類的資料起點。',
  },

  // ── Classical (sklearn) ──
  Accuracy: {
    description: '比對預測標籤與真實標籤，輸出準確率、答對數與總數',
    details:
      '準確率是答對數除以總數，範圍在 [0, 1]。標籤會轉成字串比對，所以 0 和 \'0\' 算相同；兩份清單長度必須一致，兩邊都空的時候回傳 0。' +
      '準確率也會記錄為執行指標 accuracy，讓參數掃描可以依此排序。',
  },
  RegressionMetrics: {
    description: '比對預測值與真實值，輸出 MSE、MAE 與 R²',
    details:
      'MSE 是均方誤差，MAE 是平均絕對誤差，R² 是 1 - SS_res / SS_tot，其中 SS_tot 是目標值相對其平均的離散程度：' +
      '1 代表完全擬合，0 代表和直接預測平均值一樣，低於 0 則更差。[N] 與 [N, 1] 逐元素比較。' +
      '有多個輸出時（預測值與目標值都是相同形狀的 [N, T]），R² 會逐欄計算後取平均，讓尺度不同的輸出權重相同；MSE 與 MAE 則對所有數值取平均。' +
      '某一欄的目標值全部相同時 R² 為 NaN。三個數值也會記錄為執行指標 mse、mae 與 r2，讓參數掃描可以依此排序。',
  },
  ClassificationMetrics: {
    description: '計算精確率、召回率、F1 與混淆矩陣',
    details:
      '數值與 sklearn.metrics 的 precision_recall_fscore_support 和 confusion_matrix 相同，直接計算。標籤和 Accuracy ' +
      '一樣轉成字串比對，類別是兩份清單中出現過的所有標籤，依排序排列。average 決定逐類分數如何合併：macro（各類別單純平均）、' +
      'weighted（依各類別真實數量加權平均）或 micro（由合併後的計數算出；單一標籤資料時等於準確率）。從未被預測的類別精確率為 0，' +
      '同 sklearn 的 zero_division=0。confusion_matrix 是 [C, C] 張量：列是真實類別，欄是預測類別。precision、recall 與 f1 ' +
      '也會記錄為執行指標。',
    params: {
      average: '逐類分數合併成一個數值的方式',
    },
  },
  DecisionTreeClassifier: {
    description: '遞迴切分特徵，輸出學到的規則',
    details:
      'sklearn 的 CART 決策樹，分割準則可選 gini、entropy 或 log loss。除了預測結果，還會輸出 ' +
      'tree_text（if/else 規則的可讀文字）與 feature_importances（每個特徵一個分數，總和為 1）。' +
      'max_depth 設成 0 時會長到葉節點純淨為止。',
    params: {
      max_depth: '樹的最大深度。0 = 不設限（一路長到全純）。',
      criterion: '切分品質的衡量函式：gini 不純度、entropy 或 log loss。',
      random_state: '同分時打破平手用的種子；可重現的關鍵。',
    },
  },
  KNN: {
    description: '以最近的 k 個訓練點投票決定每筆查詢的類別',
    details:
      'sklearn 的 KNeighborsClassifier 以 KD-tree 或 ball-tree 索引訓練集，能處理較大的資料；k ' +
      '會被限制在訓練筆數之內。weights 設成 distance 時越近的鄰居權重越高。另外會輸出各類別的投票比例。foundations ' +
      '外掛的 Edu-KNN 介面相同，以暴力法做同樣的計算並輸出距離，兩者可直接互換。',
    params: {
      n_neighbors: '鄰居數 k。',
      weights: '投票權重：uniform 每個鄰居等權；distance 越近權重越大。',
      metric: '距離度量。minkowski 預設 p=2 等同 euclidean。',
    },
  },
  LinearRegression: {
    description: '以最小平方法擬合，預測查詢目標並輸出係數與截距',
    details:
      'sklearn 的封閉解最小平方法 $\\beta = (X^\\top X)^{-1} X^\\top y$，X 秩不足時改用 SVD 求解，' +
      '不需要學習率也不需要迭代。目標值可以是單欄或多欄，可以是張量，也可以是數字列表，例如切分後的 y_train；' +
      '關掉 fit_intercept 時迴歸會通過原點。',
    params: {
      fit_intercept: '若為 False，迴歸直線會通過原點（不擬合截距）。',
    },
  },
  LogisticRegression: {
    description: 'softmax 分類器，輸出類別與各類機率',
    details:
      'sklearn 的 LogisticRegression。C 是正則化強度的倒數，越小正則化越強；penalty 可選 l2、l1 或 ' +
      'none，求解器會自動配合。y_train 至少要有兩個類別；coef 每個類別一列，剛好兩類時只有一列。介面與 foundations ' +
      '外掛的 Edu-LogisticRegression 相同，兩者可直接互換。',
    params: {
      C: '正則化強度的倒數（值越小，正則化越強）。',
      max_iter: '求解器最大迭代次數。',
      penalty: '正則化類型。l1 用 saga 求解器，l2 與 none 用 lbfgs。',
    },
  },
  MLPClassifier: {
    description: '訓練前饋神經網路，標註每筆查詢的類別',
    details:
      'sklearn 的 MLPClassifier，以 Adam 訓練。hidden_sizes 是以逗號分隔的各層寬度，\'16,16\' ' +
      '代表兩層各 16 個神經元；activation 設成 identity 時整個網路仍是線性的。另外會輸出 softmax ' +
      '機率與最後的訓練損失。介面與線性分類器相同，換成這個節點不必重接線路。',
    params: {
      hidden_sizes: '逗號分隔的隱藏層大小。「16,16」代表兩層、每層 16 個神經元。',
      activation: '隱藏層活化函數。「identity」會讓整個網路退化成線性，用來示範為什麼需要非線性活化。',
      max_iter: '最大訓練迭代次數（在整個資料集上跑幾輪）。',
      learning_rate_init: 'Adam 的初始學習率。',
      seed: '可重現用的隨機種子。',
    },
  },
  SVMClassifier: {
    description: '以最大邊界的分隔面切開類別，並標註每筆查詢',
    details:
      'sklearn 的 SVC。kernel（linear、rbf、poly、sigmoid）決定邊界能有多彎，rbf、poly、' +
      'sigmoid 靠 kernel trick 做到。C 在邊界寬度與訓練違例之間取捨，gamma 可填 scale、auto 或數字。' +
      '另外會輸出 support vectors，也就是落在邊界附近的訓練點；沒有開啟機率估計，因此沒有 probabilities 輸出。',
    params: {
      C: '懲罰強度；C 越小邊界越寬，可容忍更多違規。',
      kernel: '核函式：linear 線性、rbf 高斯、poly 多項式、sigmoid。',
      gamma: 'rbf/poly/sigmoid 的核係數。「scale」用 1/(F·var(X))、「auto」用 1/F，也可以填數字字串。',
    },
  },
  RandomForestClassifier: {
    description: '由多棵決策樹投票決定每筆查詢的類別',
    details:
      'sklearn 的 RandomForestClassifier：每棵樹在隨機重抽的樣本上訓練，投票結果以各類別機率輸出，' +
      '邊界比單棵決策樹平滑。n_estimators 決定樹的數量，越多越穩也越慢；max_depth 設成 0 代表深度不限。輸入與 ' +
      'predictions 輸出和其他 classical 分類器一致。',
    params: {
      n_estimators: '森林裡的樹數量。越多通常越穩、越慢。',
      max_depth: '每棵樹的最大深度，0 = 不限。',
      seed: '隨機種子，固定後結果可重現。',
    },
    inputs: {
      x_train: '訓練特徵 [N, F]。',
      y_train: '訓練標籤（長度 N）。',
      x_query: '要分類的查詢特徵 [M, F]。',
    },
    outputs: {
      predictions: '每筆查詢的預測標籤。',
      probabilities: '各類別的投票機率 [M, C]。',
      classes: '類別標籤，與 probabilities 欄序一致（排序後）。',
    },
  },

  // ── CNN ──
  Conv2d: {
    description: '在影像上滑動可學習的卷積核，每個產生一張特徵圖',
    details:
      '底層是 nn.Conv2d：$y[i,j]=\\sum_{k,l} x[i+k,j+l]\\cdot w[k,l] + b$。' +
      'in_channels 必須等於輸入的通道數；權重一開始是隨機的，訓練時才被學出來。',
    params: {
      in_channels: '輸入通道數',
      out_channels: '輸出通道數',
      kernel_size: '卷積核大小',
      stride: '卷積步幅',
      padding: '兩側的零填充',
      dilation: '卷積核元素之間的間距（1 = 一般卷積）',
      groups:
        '把通道分成這麼多個獨立的組。in_channels 與 out_channels 都必須能被它整除；groups = in_channels 就是逐通道（depthwise）卷積。',
      bias: '每個輸出通道加上可學習的偏差。後面緊接 BatchNorm 時通常關掉。',
    },
  },
  Conv2dExplicit: {
    description: '用你指定的卷積核做卷積，不是網路學出來的',
    details:
      '沒有可學參數，也沒有隨機初始化。內建預設為 EdgeDetection3x3、Sharpen3x3、VerticalEdge3x3；把 ' +
      'preset 設成 Custom 就能自填 NxN 矩陣，元素數量必須剛好是 kernel_size × kernel_size。' +
      '同一個卷積核以分組卷積（也就是逐通道（depthwise）卷積）逐通道套用，通道數不變。' +
      '整數或布林輸入會先轉成 float32，輸出也是 float32。',
    params: {
      preset: '內建的 3×3 卷積核，或選 Custom 自己寫一個矩陣。',
      kernel_size: 'NxN 卷積核的邊長 N（只有 Custom 會用到）。',
      weights: '自訂的卷積核矩陣（NxN）；格子大小跟著 kernel_size 走。',
      stride: '卷積步幅',
      padding: '空間維度兩側的零填充',
    },
  },
  MaxPool2d: {
    description: '取每個視窗中的最大值，縮小高與寬',
    details:
      '底層是 nn.MaxPool2d，只開放 kernel_size 與 stride，沒有 padding。用預設值（kernel_size ' +
      '2、stride 2）時，高與寬各減半。',
    params: {
      kernel_size: '池化視窗大小',
      stride: '池化視窗步幅',
    },
  },
  BatchNorm2d: {
    description: '對每個通道在批次與高寬上正規化',
    details:
      '底層是 nn.BatchNorm2d：$y = \\frac{x - \\mu_C}{\\sqrt{\\sigma_C^2 + ' +
      '\\epsilon}} \\gamma + \\beta$，其中 $\\mu_C$、$\\sigma_C^2$ 是每個通道在 (N, H, W) ' +
      '上的統計量。num_features 必須等於輸入的通道數。統計量一律取自這次執行的批次（不保留 running ' +
      '平均），所以每個通道至少要有兩個值。',
    params: {
      num_features: '要正規化的特徵（通道）數量',
    },
  },
  Dropout: {
    description: '隨機把元素歸零，其餘按比例放大',
    details:
      '底層是 nn.Dropout，留下來的元素會乘上 $1/(1-p)$，讓平均值維持不變。單獨當節點用時每次都以訓練模式重建，' +
      '評估階段也照樣丟棄；放進 SequentialModel 則跟隨模型的訓練／評估狀態。',
    params: {
      p: '元素被歸零的機率',
    },
  },
  Dropout2d: {
    description: '隨機把整個通道歸零，其餘按比例放大',
    details:
      '底層是 nn.Dropout2d（空間 Dropout）：(N, C, H, W) 或 (C, H, W) 輸入的每個通道以機率 p 整個歸零，' +
      '留下的通道乘上 $1/(1-p)$。單獨當節點用時每次都以訓練模式重建；放進 SequentialModel 則跟隨模型的訓練／評估狀態。' +
      '三維輸入的讀法也不同：這個節點把它當成一張 (C, H, W) 影像；SequentialModel 中的層收到的是批次，會讀成 (N, C, L)，' +
      '對每個樣本的每個通道把長度 L 的那一列整列歸零（torch 會發出警告）。',
    params: {
      p: '通道被歸零的機率',
    },
  },
  PixelShuffle: {
    description: '把通道轉成像素，放大 r 倍',
    details:
      '底層是 nn.PixelShuffle（子像素卷積上採樣）：(*, C*r*r, H, W) 變成 (*, C, H*r, W*r)，r 是 upscale_factor。' +
      '通道數必須能被 r*r 整除。這一步不學參數，前面通常接一個輸出 C*r*r 通道的 Conv2d。',
    params: {
      upscale_factor: '高與寬放大的倍數 r',
    },
  },
  Activation: {
    description: '套用選定的非線性函數，形狀不變',
    details:
      '共二十種函數，各對應同名的 torch.nn.functional 呼叫：relu、leaky_relu、elu、gelu、silu、mish、' +
      'selu、prelu、sigmoid、tanh、hardswish、softmax、log_softmax、softplus、softsign、hardtanh、' +
      'hardsigmoid、relu6、logsigmoid、tanhshrink。形狀不變。softmax 與 log_softmax 沿 dim 正規化' +
      '（預設最後一個維度）；prelu 每次執行都會新建一個未訓練的斜率 0.25；hardtanh 截到 [-1, 1]。',
    params: {
      function: '要套用的活化函數',
      dim: 'softmax / log_softmax：沿哪一維正規化（-1 = 最後一維）',
    },
  },
  Conv1d: {
    description: '沿著長度軸滑動可學習的卷積核',
    details:
      '底層是 nn.Conv1d：$y[i]=\\sum_k x[i+k]\\cdot w[k]+b$。in_channels 必須等於輸入的通道數，' +
      'out_channels 決定要學幾個濾波器。輸入為 (N, C, L)。',
    params: {
      in_channels: '輸入通道數',
      out_channels: '輸出通道數',
      kernel_size: '卷積核大小',
      stride: '卷積步幅',
      padding: '兩側的零填充',
    },
  },
  Conv3d: {
    description: '在深度、高度與寬度上滑動可學習的 3D 卷積核',
    details:
      '底層是 nn.Conv3d，用於體積資料（CT、MRI）與影片片段。輸入為 (N, C, D, H, W)，D、H、W 各自變成 ' +
      'floor((尺寸 + 2*padding - kernel_size) / stride) + 1。in_channels 必須等於輸入的通道數。',
    params: {
      in_channels: '輸入通道數',
      out_channels: '輸出通道數',
      kernel_size: '卷積核大小',
      stride: '卷積步幅',
      padding: '六個面各自補上的零填充',
    },
  },
  ConvTranspose1d: {
    description: '把序列上採樣，讓長度變長',
    details:
      '底層是 nn.ConvTranspose1d，也稱一維反卷積。輸入為 (N, C, L)，輸出長度為 $(L-1)\\times \\text{stride} - ' +
      '2\\,\\text{padding} + \\text{kernel\\_size} + \\text{output\\_padding}$；output_padding 必須小於 stride。',
    params: {
      in_channels: '輸入通道數',
      out_channels: '輸出通道數',
      kernel_size: '卷積核大小',
      stride: '卷積步幅',
      padding: '兩側的零填充',
      output_padding: '額外加到輸出長度的大小',
    },
  },
  ConvTranspose2d: {
    description: '把特徵圖上採樣，放大高與寬',
    details:
      '底層是 nn.ConvTranspose2d，也稱反卷積。輸出高度為 $(H-1)\\times \\text{stride} - ' +
      '2\\,\\text{padding} + \\text{kernel\\_size} + \\text{output\\_padding}$，' +
      '寬度同理；多個輸入尺寸對應到同一輸出時，由 output_padding 決定取哪一個。',
    params: {
      in_channels: '輸入通道數',
      out_channels: '輸出通道數',
      kernel_size: '卷積核大小',
      stride: '卷積步幅',
      padding: '兩側的零填充',
      output_padding: '輸出形狀的額外大小',
    },
  },
  AvgPool2d: {
    description: '取每個視窗的平均值，縮小高與寬',
    details:
      '底層是 nn.AvgPool2d。視窗裡每個數值都會納入計算，結果比 MaxPool2d 平滑。用預設值（kernel_size 2、' +
      'stride 2）時，高與寬各減半。',
    params: {
      kernel_size: '池化視窗大小',
      stride: '池化視窗步幅',
      padding: '兩側的零填充',
    },
  },
  AdaptiveAvgPool2d: {
    description: '把每個通道平均縮到指定的高與寬',
    details:
      '底層是 nn.AdaptiveAvgPool2d，池化窗口由輸入尺寸反推，因此 (N, C, H, W) 會得到 (N, C, output_height, ' +
      'output_width)，沒有批次維度的 (C, H, W) 則得到 (C, output_height, output_width)。預設的 1x1 會把每個通道壓成一個數字。',
    params: {
      output_height: '目標輸出高度',
      output_width: '目標輸出寬度',
    },
  },
  AdaptiveMaxPool2d: {
    description: '取每個通道在指定高與寬上的最大值',
    details:
      '底層是 nn.AdaptiveMaxPool2d，池化窗口由輸入尺寸反推，因此 (N, C, H, W) 會得到 (N, C, output_height, ' +
      'output_width)，沒有批次維度的 (C, H, W) 則得到 (C, output_height, output_width)。預設的 1x1 會保留每個通道的最大值（全域最大池化）。',
    params: {
      output_height: '目標輸出高度',
      output_width: '目標輸出寬度',
    },
  },
  MaxPool1d: {
    description: '沿長度軸取每個視窗裡的最大值',
    details:
      '底層是 nn.MaxPool1d。輸入是 (C, L) 或 (N, C, L)，輸出長度為 ' +
      'floor((L + 2*padding - kernel_size) / stride) + 1。用預設值（kernel_size 2、stride 2）時長度減半。',
    params: {
      kernel_size: '最大池化視窗大小',
      stride: '池化視窗步幅',
      padding: '兩端的填充',
    },
  },
  MaxPool3d: {
    description: '取每個 3D 視窗裡的最大值，深度、高度與寬度都會縮小',
    details:
      '底層是 nn.MaxPool3d。輸入是 (C, D, H, W) 或 (N, C, D, H, W)，D、H、W 各自變成 ' +
      'floor((尺寸 + 2*padding - kernel_size) / stride) + 1。用預設值（kernel_size 2、stride 2）時各減半。',
    params: {
      kernel_size: '最大池化視窗大小',
      stride: '池化視窗步幅',
      padding: '六個面各自的填充',
    },
  },
  AvgPool1d: {
    description: '沿長度軸取每個視窗的平均值',
    details:
      '底層是 nn.AvgPool1d。輸入是 (C, L) 或 (N, C, L)，輸出長度為 ' +
      'floor((L + 2*padding - kernel_size) / stride) + 1。用預設值（kernel_size 2、stride 2）時長度減半。',
    params: {
      kernel_size: '池化視窗大小',
      stride: '池化視窗步幅',
      padding: '兩端的零填充',
    },
  },
  AdaptiveAvgPool1d: {
    description: '把每個通道平均縮到指定長度',
    details:
      '底層是 nn.AdaptiveAvgPool1d，池化窗口由輸入尺寸反推，因此任何 (N, C, L) 輸入都會得到 ' +
      '(N, C, output_size)。預設的 1 會把每個通道壓成一個數字（全域平均池化）。',
    params: {
      output_size: '目標輸出長度',
    },
  },

  // ── Normalization ──
  LayerNorm: {
    description: '對每個樣本在最後幾個維度上正規化',
    details:
      '底層是 nn.LayerNorm：$y = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} ' +
      '\\gamma + \\beta$。normalized_shape 以逗號分隔整數，例如 512 或 64,32，必須與輸入最後幾個維度相符。',
    params: {
      normalized_shape: '要正規化的維度形狀（逗號分隔整數）',
      eps: '加在分母上、維持數值穩定的小常數 epsilon',
    },
  },
  RMSNorm: {
    description: '用每個樣本的均方根縮放它',
    details:
      '底層是 nn.RMSNorm（torch 沒有時改用等價的模組）：在最後 normalized_shape 個維度上計算 ' +
      '$y = \\frac{x}{\\sqrt{\\mathrm{mean}(x^2) + \\epsilon}} \\gamma$。和 LayerNorm 不同，它不減平均也不加偏差，' +
      'LLaMA 類的 Transformer 使用它。normalized_shape 以逗號分隔整數，例如 512 或 64,32。' +
      '這個節點的 eps 預設為 1e-6；層編輯器的 RMSNorm 沒有 eps 欄位，使用 nn.RMSNorm 的預設值，也就是 float32 的機器精度（約 1.2e-7）。' +
      '把這個節點匯入編輯器時會保留它的 eps。',
    params: {
      normalized_shape: '要正規化的維度形狀（逗號分隔整數）',
      eps: '數值穩定性的 Epsilon',
    },
  },
  GroupNorm: {
    description: '把通道分成幾組，在每一組之內做正規化',
    details:
      '底層是 nn.GroupNorm。num_channels 必須等於輸入的通道數，且能被 num_groups 整除；統計量與批次大小無關，' +
      '這點比 BatchNorm2d 穩定。',
    params: {
      num_groups: '將通道分成的群組數',
      num_channels: '通道數（必須能被 num_groups 整除）',
    },
  },
  InstanceNorm2d: {
    description: '每個樣本的每個通道各自在高寬上正規化',
    details:
      '底層是 nn.InstanceNorm2d，等同於每個通道自成一組的 GroupNorm，風格轉換與影像生成用的就是這種正規化。' +
      'affine 預設關閉，除非打開，否則沒有可學的 $\\gamma$ 與 $\\beta$。',
    params: {
      num_features: '特徵（通道）數',
      affine: '是否使用可學習的仿射參數',
    },
  },
  BatchNorm1d: {
    description: '對每個特徵在批次上正規化',
    details:
      '底層是 nn.BatchNorm1d。輸入為 (N, C) 或 (N, C, L)，num_features 必須等於 C；(N, C, ' +
      'H, W) 的影像張量請改用 BatchNorm2d。正規化後會再做一次可學的縮放與平移。統計量一律取自這次' +
      '執行的批次（不保留移動平均），所以每個特徵至少要有兩個值。',
    params: {
      num_features: '要正規化的特徵數',
    },
  },

  // ── RNN ──
  RNNCell: {
    description: '結合這一步的輸入與前一步的隱藏狀態',
    details:
      '底層是 nn.RNNCell：$h_t = \\phi(W_{ih} x_t + W_{hh} h_{t-1} + b)$，$\\phi$ 由 ' +
      'nonlinearity 決定，權重依 seed 確定性初始化。hidden 可省略，預設全零；把前一個 cell 的 hidden ' +
      '接到下一個的 hidden，即可手動展開遞迴。',
    params: {
      input_size: '每個時間步的輸入向量維度。',
      hidden_size: '隱藏狀態的維度。',
      nonlinearity: '套用在遞迴輸出上的活化函式。',
      seed: 'W_ih / W_hh / 偏置初始化的隨機種子。',
    },
  },
  LSTM: {
    description: '以四個閘掃過序列，輸出每步狀態與最後狀態',
    details:
      '底層是 nn.LSTM，四個閘分別是輸入、遺忘、記憶單元與輸出。output 埠是每個時間步的隱藏狀態，hidden 埠是最後的 h_n；' +
      '細胞狀態 c_n 不對外輸出。',
    params: {
      input_size: '輸入的預期特徵數',
      hidden_size: '隱藏狀態的特徵數',
      num_layers: '遞迴層數量',
      batch_first: '若為 True，輸入/輸出形狀為 (batch, seq, feature)',
      bidirectional: '若為 True，則為雙向 LSTM',
    },
  },
  GRU: {
    description: '以兩個閘掃過序列，輸出每步狀態與最後狀態',
    details:
      '底層是 nn.GRU，兩個閘分別是重置閘與更新閘。output 埠是每個時間步的隱藏狀態，hidden 埠是最後一步，形狀為 ' +
      '(num_layers × 方向數, batch, hidden_size)。batch_first 開啟時，輸入為 (batch, ' +
      'seq_len, input_size)。',
    params: {
      input_size: '輸入的預期特徵數',
      hidden_size: '隱藏狀態的特徵數',
      num_layers: '遞迴層數量',
      batch_first: '若為 True，輸入/輸出形狀為 (batch, seq, feature)',
      bidirectional: '若為 True，則為雙向 GRU',
    },
  },
  RNN: {
    description: '不用閘掃過序列，輸出每步狀態與最後狀態',
    details:
      '底層是 nn.RNN，即最基本的 Elman 遞迴層 $h_t=\\tanh(W x_t + U h_{t-1} + b)$（或 relu）。output 埠是最後一層在每個時間步的' +
      '隱藏狀態（雙向時兩個方向並排，寬度為 2 × hidden_size），hidden 埠是最後一步，形狀為 (num_layers × 方向數, batch, hidden_size)。batch_first 開啟時，' +
      '輸入為 (batch, seq_len, input_size)。',
    params: {
      input_size: '輸入的預期特徵數',
      hidden_size: '隱藏狀態的特徵數',
      num_layers: '遞迴層數量',
      nonlinearity: '每個新隱藏狀態套用的活化函數',
      batch_first: '若為 True，輸入/輸出形狀為 (batch, seq, feature)',
      bidirectional: '若為 True，則為雙向 RNN',
    },
  },

  // ── Transformer ──
  MultiHeadAttention: {
    description: '以 query/key/value 計算注意力與權重',
    details:
      '本層直接使用 PyTorch 的 nn.MultiheadAttention。' +
      '$\\text{Attention}(Q,K,V)=\\text{softmax}(\\frac{QK^T}{\\sqrt{d_k}})V$，' +
      'embed_dim 會平均分給 num_heads 個頭；輸入預設為 (seq, batch, embed)，開啟 batch_first ' +
      '才是批次在前，輸出的權重是各頭的平均。',
    params: {
      embed_dim: '模型的總維度',
      num_heads: '平行注意力頭的數量',
      batch_first: '設為 True 時，輸入與輸出的形狀是 (batch, seq, embed)，和 RNN 節點的預設相同。關閉時是 torch transformer 的預設 (seq, batch, embed)。既有的圖都依這個排列建立，所以這裡維持它為預設。',
    },
  },
  TransformerEncoder: {
    description: '以多層自注意力編碼序列',
    details:
      '共 num_layers 層，每層是自注意力加上寬度 dim_feedforward 的前饋網路，d_model 會分給 nhead 個頭。' +
      '張量固定為 (seq, batch, d_model)，沒有 batch_first 選項。',
    params: {
      d_model: '模型維度',
      nhead: '注意力頭的數量',
      num_layers: '編碼器層數',
      dim_feedforward: '前饋網路維度',
    },
  },
  TransformerDecoder: {
    description: '以編碼器記憶解碼目標序列',
    details:
      '共 num_layers 層，每層是自注意力、對 memory 的交叉注意力與寬度 dim_feedforward 的前饋網路，' +
      'd_model 會分給 nhead 個頭。張量固定為 (seq, batch, d_model)，沒有 batch_first 選項；' +
      '也不套用因果遮罩，每個目標位置都看得到整個序列。',
    params: {
      d_model: '模型維度',
      nhead: '注意力頭的數量',
      num_layers: '解碼器層數',
      dim_feedforward: '前饋網路維度',
    },
  },
  MoELayer: {
    description: '每個 token 交給 top-k 專家，加權相加',
    details:
      'gate 以線性層對每個專家評分，softmax 只在選中的 k 個專家上正規化，每個 token 的權重和為 1；' +
      'routing_weights 與 expert_indices 會回報路由結果。專家權重每次執行都依 seed 重新初始化，前向也在 ' +
      'no_grad 下計算，所以這層不會被訓練。Switch Transformer、Mixtral、DeepSeek-MoE ' +
      '都採用這個路由結構。',
    params: {
      num_experts: '專家 FFN 的數量。',
      top_k: '每個 token 路由到的專家數（上限為 num_experts）。',
      hidden_dim: '每個 token 的隱藏維度 H。',
      expert_hidden_dim: '每個專家 FFN 內部的寬度。',
      seed: '初始化的隨機種子，固定後結果可重現。',
    },
  },

  // ── RL ──
  DQN: {
    description: '以 MLP 把狀態轉成每個動作的 Q 值',
    details:
      '深度 Q 網路：三層 Linear、中間夾 ReLU，大小由 state_dim、hidden_dim、action_dim 決定。' +
      'state 輸入是選填的，只是拿剛建好的網路跑一次前向；沒接時 Q 值全是 0。',
    params: {
      state_dim: '狀態空間維度',
      action_dim: '動作空間維度',
      hidden_dim: '隱藏層維度',
    },
  },
  PPO: {
    description: 'Actor-Critic：共用主幹、動作頭與價值頭',
    details:
      '兩層 Linear 加 Tanh 的共用主幹，接上 softmax 的 actor 與純量 critic，forward 回傳 ' +
      '(action_probs, value)。state 輸入是選填的，只是拿剛建好的網路跑一次前向；沒接時 action 全是 0。',
    params: {
      state_dim: '狀態空間維度',
      action_dim: '動作空間維度',
      hidden_dim: '隱藏層維度',
    },
  },
  EnvWrapper: {
    description: '依 ID 建立環境並 reset',
    details:
      '封裝 Gymnasium，env_name 可填 gymnasium.make 接受的任何 ID，例如 CartPole-v1，' +
      '而且必須先安裝該套件。不想多裝套件時，改用 GridWorldEnv。reset 同時輸出第一個觀測。' +
      '設了種子的執行會用執行種子 reset 環境並設定動作空間的種子，所以第一個觀測每次相同；沒設種子時每次不同。',
    params: {
      env_name: 'Gymnasium 環境 ID',
    },
  },
  KLDivergence: {
    description: 'KL(p || q)，輸入可為機率或 logits',
    details:
      'reduction 聚合每個樣本的 KL（最後一軸的總和）：預設 batchmean 與 mean 都是對樣本取平均，sum 加總，' +
      'none 每個樣本給一個值，形狀是輸入去掉最後一軸（[B, T, V] 得到 [B, T]）。1-D 輸入視為一個樣本。KL 不對稱：' +
      'p 是策略，q 是被拉近的那個凍結參考策略。',
    params: {
      input_kind: 'p、q 是已經算好的機率，還是尚未經過 softmax 的 logits。',
      reduction: '如何把每個樣本的 KL 聚合起來。batchmean 與 mean = 對樣本取平均（RLHF 的預設）；sum = 加總；none = 每個樣本一個值。',
    },
  },
  RewardModel: {
    description: '用 MLP 頭把隱藏狀態打成每筆一個純量分數',
    details:
      'RLHF 的獎勵頭：先用人類偏好訓練它，再讓 PPO 去最大化它給的分數。兩層 Linear 加 ReLU 收成單一輸出，依 seed ' +
      '初始化，所以初始權重可重現。可接受 [B, H] 或 [B, T, H]（取最後一個 token）；輸入是選填的，沒接時 rewards ' +
      '是空張量。',
    params: {
      input_dim: '隱藏狀態的維度 H。',
      hidden_dim: 'MLP 中間層的寬度。',
      seed: '初始化的隨機種子，固定後結果可重現。',
    },
  },
  GridWorldEnv: {
    description: '方格世界，終點在對角，另有陷阱',
    details:
      '代理人從左上角出發，終點在對角：抵達終點以 goal_reward 結束回合，踩到陷阱以 trap_reward 結束，其餘每步給 ' +
      'step_reward（預設 0）。不需要安裝 gymnasium。觀測是格子的 one-hot，所以 state_dim 等於 size ' +
      '× size，動作固定 4 個；單層 Linear 在這個 one-hot 上就是一張表格式策略。',
    params: {
      size: '格子邊長。4 就是課本畫的 4×4。',
      traps: "陷阱格，寫成 '列,行'，多個用 ';' 分隔（例如 '1,1; 2,3'）。留空表示沒有陷阱。",
      step_reward: '沒有結束回合的那一步給多少獎勵。0 讓獎勵保持稀疏，整個回合只在最後結算。',
      goal_reward: '走到終點的獎勵（回合結束）。',
      trap_reward: '踩到陷阱的獎勵（回合結束）。',
      max_steps: '步數上限。走滿就結束回合，算沒走到終點。',
    },
  },
  PolicyRollout: {
    description: '讓策略跑 N 個回合，輸出狀態、動作與獎勵',
    details:
      '動作是從 softmax(logits / temperature) 抽樣而來，所以同一個策略跑兩次不會一樣；seed 固定整批。' +
      '另外會輸出 logits、抽樣當下記錄的 log_probs（PPO 的 log_probs_old）、每回合的回報、長度與 ' +
      'episode_ids，以及文字報告和第一個回合的逐步表格。env 只需要提供 reset() 與 step(action)：' +
      'GridWorldEnv 的，或 EnvWrapper 產生的 Gymnasium 環境（觀測會轉成浮點張量，terminated 或 ' +
      'truncated 時回合結束）。成功率與平均回合回報也會記錄為執行指標：success_rate 與 mean_return，' +
      '讓參數掃描可以依此排序。env 若不回報回合結果（Gymnasium 環境沒有終點），就沒有成功率：' +
      '該輸出為空、報告會註明，只記錄 mean_return。',
    params: {
      episodes: '要走幾個回合。設成 1 看單一軌跡；設成 K 就是 GRPO 的一組樣本。',
      temperature: '抽樣溫度。低 = 偏向利用（每次都挑機率最高的動作）、高 = 偏向探索。',
      seed: '抽樣的隨機種子，固定後結果可重現。',
    },
  },
  RLTrainingLoop: {
    description: '訓練代理人：REINFORCE、DQN、PPO',
    details:
      '反覆執行「在環境中行動、更新網路」共 episodes 個回合，或在最近 20 個回合的平均回報達到 target_return 時提早結束。' +
      'REINFORCE 每個回合做一次策略梯度更新；DQN 每走一步就從經驗回放緩衝區抽樣更新一次，並使用目標網路；' +
      'PPO 每收集 steps_per_update 步，就以 GAE 優勢最佳化 clipped objective。REINFORCE 與 DQN 需要每個動作輸出一個分數的模型' +
      '（DQN 或 SequentialModel）；PPO 需要回傳 (policy, value) 的 actor-critic，例如 PPO 節點的模型。env 可用 GridWorldEnv，' +
      '或 EnvWrapper 產生、動作空間為離散的 Gymnasium 環境。所有隨機性都來自 seed，所以相同權重重跑會得到相同結果。' +
      '一次只走一步的小型策略網路通常在 cpu 上最快。' +
      '訓練時即時更新損失曲線，mean_return（達標後再加上 solved_at_episode）會記錄為執行指標，讓參數掃描可以依此排序。',
    inputs: {
      model: '代理人。REINFORCE 與 DQN 用每個動作的 Q 值或 logits；PPO 用 (policy, value)。',
      env: 'GridWorldEnv 或 EnvWrapper 產生的環境（離散動作）。',
      optimizer: '最佳化模型參數的最佳化器（使用它的學習率）。',
    },
    outputs: {
      model: '訓練後的模型。',
      episode_returns: '[episodes] 每個回合未折扣的總回報。',
      losses: '每次更新一個損失：REINFORCE 每次策略梯度更新、DQN 每個梯度步、PPO 每次 rollout（其 minibatch 的平均）。',
      metrics:
        'Dict：episodes、env_steps、updates、mean_return_last_20、best_return、solved_at_episode（未達標為 None）、wall_time。',
      report: '這次訓練的簡短摘要。',
    },
    params: {
      algorithm: 'reinforce（Williams 1992）、dqn（Mnih 等 2013）或 ppo（Schulman 等 2017）。',
      episodes: '訓練預算，以完整回合數計。',
      gamma: '折扣因子。',
      max_steps_per_episode: '回合超過這個步數就截斷。0 表示沿用環境自己的上限。',
      target_return: '最近 20 個回合的平均回報達到這個值就停止。0 表示不提早停止。CartPole-v1 以 475 算是解出。',
      seed: '決定環境重設、動作抽樣、replay 與 minibatch 抽樣的隨機種子。',
      grad_clip_norm: '每次更新前裁剪梯度範數。0 表示不裁剪。',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
      log_interval: '每 N 個回合回報一次進度並記錄 metric。',
      baseline: '從回報中減去的基準：none，或這次更新那一批回合的平均回報。',
      normalize_returns: '減去這一批回報的平均值後，再除以它們的標準差。',
      episodes_per_update: '每次策略梯度更新使用幾個回合。多個回合讓梯度更穩定，在獎勵只出現在最後時也讓基準更公平。',
      steps_per_update: '每次 PPO rollout 收集的環境步數。',
      ppo_epochs: '每份 rollout 要走過幾遍。',
      minibatch_size: '每個 PPO 梯度步使用的步數。',
      clip_eps: 'ratio 的裁剪範圍 ε。',
      gae_lambda: 'GAE 的 λ：1 是 Monte Carlo 回報，0 是一步 TD。',
      value_coef: '價值損失的權重。',
      entropy_coef: 'entropy 獎勵的權重，讓策略持續探索。',
      replay_size: '經驗回放緩衝區的容量（轉移筆數）。',
      batch_size: '每個梯度步使用的轉移筆數。',
      epsilon_start: '第一個回合的探索率。',
      epsilon_end: '衰減結束後的探索率。',
      epsilon_decay_episodes: 'epsilon 在這麼多個回合內線性降到 epsilon_end。',
      target_update_every: '每 N 個環境步把模型複製到目標網路。',
      learning_starts: '第一次更新前要先收集多少環境步的經驗。',
      double_dqn: '用模型挑下一個動作，再用目標網路評分（Double DQN）。',
    },
  },
  Discount: {
    description: '折扣回報 G_t = r_t + γ·G_{t+1}',
    details:
      '由後往前摺疊，所以每一步只算一次。獎勵只落在第 T 步時，G_0 = γ^(T-1)。接上 episode_ids 就會在回合邊界重新起算，' +
      '沒接時整個張量當成一個回合。',
    params: {
      gamma: '折扣因子。1 = 完全不折扣；越小則越晚拿到的獎勵越不值錢，代理人也就越偏好快點達成目標。',
    },
  },
  PPOClipObjective: {
    description: '逐樣本 min(rA, clip(r,1±ε)A)',
    details:
      '可以直接給 ratio，也可以給 log_probs_new 與 log_probs_old，比值就是 exp(new - old)。' +
      '另外把未截斷項與截斷項分開輸出，還有純量損失 -mean(objective)、被截斷的樣本遮罩與 clip_fraction。clip ' +
      '壓平的是目標而不是機率比：超出區間後再往前推得不到好處，但並沒有被禁止。',
    params: {
      epsilon: '截斷半徑。常用 0.1–0.2：太大則一個幸運樣本就可能暴衝，太小則學得很慢。',
    },
  },
  GroupRelativeAdvantage: {
    description: '組平均為基準：A_i = r_i - mean(r)',
    details:
      'GRPO 的基準：以組平均取代 PPO 學出來的 critic，基準是算出來的而不是估出來的。同組內的優勢加總為 0，這是最快的接線檢查；' +
      '一組樣本分數全部相同時優勢全為 0，這一組學不到東西。expand_index（PolicyRollout 的 episode_ids）' +
      '把優勢攤回它涵蓋的每一步，normalize 則再除以該組的標準差。',
    params: {
      normalize: '是否再除以組內的母體標準差（除以 n，unbiased=False）。預設關閉，這樣算出來的數字還能跟手算對得起來。',
    },
  },
  PreferenceDataset: {
    description: '合成偏好對，分成訓練與保留兩份',
    details:
      '模擬 RLHF 的偏好資料。每筆的真實品質是前 signal_dims 個維度的加權和，品質高的那一筆就是贏家。最後一個維度是捷徑：' +
      '在訓練集裡跟品質高度相關，在保留集裡則是純雜訊，所以獎勵模型只要抓到它，訓練準確率滿分、保留集準確率卻會掉下來，這就是可重現的獎勵作弊。' +
      'shortcut_strength 設 0 就沒有捷徑。',
    params: {
      n_pairs: '訓練用的偏好對數量。',
      holdout_pairs: '保留驗證用的偏好對數量，只拿來量、不拿來訓練。',
      feature_dim: '一個回答的特徵維度。',
      signal_dims: '有幾個維度承載真實品質。越多越分散，也就越難贏過那條捷徑。',
      shortcut_strength: '捷徑維度在訓練集裡有多響亮。設 0 等於整條拿掉，也就是對照組（保留集準確率會維持在高點）。',
      seed: '資料生成的隨機種子，固定後結果可重現。',
    },
  },
  BradleyTerryLoss: {
    description: '從兩個獎勵分數算出偏好損失、P(w>l) 與準確率',
    details:
      '損失為 -log sigmoid(r_w - r_l)，只有兩個分數的差有意義：兩邊同時加上一個常數，機率完全不變。這就是 RLHF ' +
      '從來不需要人類給絕對分數的原因，也是兩個獎勵模型的分數不能互相比較的原因。',
    params: {},
  },
  BradleyTerryTrain: {
    description: '在偏好對上訓練獎勵模型',
    details:
      '以 Bradley-Terry 目標訓練一個兩層 MLP，每個 epoch 記錄損失與兩個準確率。兩個準確率之間的落差就是獎勵作弊：' +
      '模型可以在訓練過的那批資料上拿到滿分 1.000，學到的卻是捷徑而不是偏好。保留集輸入是選填的，沒接時保留集的數字是 NaN。' +
      '每個 epoch 也會記錄為執行指標：train_loss、train_accuracy，接了保留集時還有 holdout_accuracy，讓參數掃描可以依此排序。',
    params: {
      epochs: '在偏好對上跑幾輪。夠把訓練集完全學起來即可。',
      hidden_dim: '獎勵頭中間層的寬度。',
      lr: '學習率。',
      seed: '訓練的隨機種子，固定後結果可重現。',
    },
  },

  // ── Data ──
  TensorInput: {
    description: '手動輸入張量，或以隨機、零、一、arange 填滿',
    details: '隨機模式的數值由 seed 決定，同一個 seed 每次都得到相同的張量；explicit、zeros、ones、arange 不受 seed 影響。',
    params: {
      shape: '張量形狀，以逗號分隔的整數（例如 \'1,4,4\'）',
      dtype: '資料型別',
      value_mode: '張量填充方式',
      values: '巢狀值列表（當 value_mode=explicit 時使用）',
      seed: '可重現隨機數的種子（當 value_mode=random 時使用）',
    },
  },
  Dataset: {
    description: '載入影像資料集，如 MNIST、CIFAR10',
    details:
      '把變換鏈接到 train_transform 或 eval_transform 就能控制前處理與資料增強；兩個都沒接時套用 ' +
      'ToTensor 與 Normalize(0.5)。第一次執行會把檔案下載到 data_dir。',
    params: {
      name: '要載入的資料集',
      split: '資料分割',
      data_dir: '下載/儲存資料集的目錄',
    },
  },
  ImageFolderDataset: {
    description: '從「一個類別一個資料夾」的結構載入自己的影像',
    details:
      '標籤依資料夾名稱的字母順序決定，classes 輸出也照同一順序列出。split 決定要讀 path 底下哪個子目錄；類別資料夾直接放在 ' +
      'path 之下時選「(none)」。類別清單是 path 底下所有分割資料夾（train、val、valid、validation、test）中類別資料夾的排序聯集，' +
      '所以某個分割缺少某個類別時，每個類別的編號仍與訓練集相同；執行紀錄會列出缺少的資料夾。' +
      '接上 path 時會取代 path 參數，並排在產生它的節點之後執行。',
    params: {
      path: '放置各個分割的資料夾。相對路徑會相對於同時放著 models/ 與 images/ 的資料目錄。',
      split: '要載入的子資料夾。如果類別資料夾直接放在 path 底下、沒有分割這一層，選「(none)」；這時沒有分割可以區分兩個 transform 埠，所以接了哪一個就用哪一個，兩個都接時以 train_transform 為準。',
    },
  },
  SyntheticDataset: {
    description: '生成 2D 玩具資料集，如同心圓、雙月',
    details:
      '底層是 sklearn 的 make_circles / make_moons / make_blobs / ' +
      'make_classification，seed 固定產生的點。三個輸出與 CSVReader 相同，TrainTestSplit ' +
      '與分類器節點可以直接接上。',
    params: {
      kind: 'circles 同心圓（線性不可分）；moons 雙交錯半月；blobs 等向高斯群聚（線性可分）；classification 通用 sklearn make_classification。',
      n_samples: '要生成的樣本總數。',
      noise: 'circles/moons：加在點上的高斯雜訊標準差。blobs：群集的分散程度（cluster_std = 5 × noise，至少 0.1）。classification：隨機翻轉標籤的比例（sklearn 的 flip_y）。',
      factor: 'circles 內外圈半徑比，介於 0 與 1 之間。其他 kind 會忽略。',
      centers: 'blob 群聚的中心數（只在 kind=blobs 時使用）。',
      seed: '可重現用的隨機種子。',
    },
  },
  SyntheticSequence: {
    description: '生成整數序列資料集，標籤就在序列一端',
    details:
      '其餘位置都是不帶資訊的干擾 Token。recall_first 把答案放在第 1 個位置，依賴距離等於整條序列，是檢驗 RNN ' +
      '梯度消失的標準任務；recall_last 放在最後一格，距離只有 1。vocab_size 輸出等於 n_classes + ' +
      'n_distractors，即下游 Embedding 的 num_embeddings 最小值。',
    params: {
      kind: 'recall_first 答案在第 1 個位置（依賴距離 = seq_len）；recall_last 答案在最後一個位置（依賴距離 = 1）。',
      seq_len: '每條序列的長度 T。調大就是把依賴距離拉遠。',
      n_samples: '要生成幾筆序列。太少模型會直接背下來，建議上萬筆。',
      n_classes: '答案有幾種（也就是類別數）。亂猜的準確率是 1/n_classes、亂猜的損失是 ln(n_classes)。',
      n_distractors: '干擾 Token 有幾種。它們不帶任何資訊，只負責把答案和輸出隔開。',
      seed: '可重現用的隨機種子。訓練集與測試集請用不同的 seed。',
    },
    outputs: {
      dataset: '序列資料集：每筆是 (序列 (seq_len,) int64、標籤 int)。',
      vocab_size: '這份資料用到的 Token 種類數（= n_classes + n_distractors）。下游 Embedding 的 num_embeddings 至少要設成這個數。',
    },
  },
  HuggingFaceDataset: {
    description: '從 HuggingFace 載入影像分類資料集',
    details:
      '資料由 HuggingFace 的 datasets 套件載入，第一次執行需要網路連線。資料集欄位不是預設的 image / label ' +
      '時，請設定 image_column 與 label_column；split 也接受 train[:1000] 這種切片寫法。',
    params: {
      dataset_name: 'HuggingFace Hub 上的 repo id（例：cifar10、ylecun/mnist、uoft-cs/cifar100）',
      subset: '多 config 資料集的 config 名稱（空字串=不指定）',
      split: '資料分割：train/test/validation，亦支援切片語法（如 train[:1000]）',
      image_column: '影像欄位名（不同資料集可能是 image、img、pixel_values）',
      label_column: '標籤欄位名',
      cache_dir: '覆寫 HuggingFace 快取位置（空=用 ~/.cache/huggingface）',
    },
  },
  KaggleDataset: {
    description: '下載 Kaggle 資料集為 ImageFolder',
    details:
      '需要網路連線與 Kaggle 憑證：環境變數 KAGGLE_USERNAME 與 KAGGLE_KEY，或放在 ~/.kaggle 的 ' +
      'kaggle.json。類別資料夾不在下載內容的根目錄時，用 subdir 指到真正的起點。' +
      '資料夾裡只有分割資料夾（train、val、test）時會停止執行並要求設定 subdir，否則這些分割會被當成類別。',
    params: {
      dataset_slug: 'Kaggle 資料集的 owner/slug（例：puneet6060/intel-image-classification）',
      subdir: '下載後資料夾內，包含類別子資料夾的相對路徑',
      cache_dir: '覆寫 kagglehub 快取位置（空=用預設）',
    },
  },
  DataLoader: {
    description: '把資料集分成批次，供訓練逐批取用',
    details: 'shuffle 每個 epoch 重新排序，用的是由本次執行種子衍生的產生器，所以順序只取決於種子。',
    params: {
      batch_size: '每批次的樣本數',
      shuffle: '每個 epoch 是否隨機打亂資料',
      num_workers: '資料載入的子程序數量',
      pin_memory: '把批次放在鎖頁記憶體中，加快傳到 GPU 的速度（在 CPU 上沒有作用）',
      drop_last: '丟掉最後不滿一批的資料，讓每一批的大小都一樣',
      persistent_workers: '在 epoch 之間保持 worker 行程存活。需要 num_workers > 0。',
      prefetch_factor: '每個 worker 預先載入幾批資料。num_workers 為 0 時會被忽略。',
    },
  },
  Transform: {
    description: '為資料集裝上前處理流程',
    details:
      '把變換鏈接到 transform 之後，下面三個參數就會被忽略。這個節點是給本身沒有 transform 輸入埠的資料集用的，例如 ' +
      'HuggingFaceDataset、KaggleDataset 與自訂資料集；Dataset 與 ImageFolderDataset ' +
      '自己就能接變換鏈。接在 DatasetSplit 的輸出上時，流程只套用在那一份切分。' +
      'SyntheticShapes 與 SyntheticSegmentation 會忽略裝上去的流程，執行紀錄會提示這一點。',
    params: {
      resize: '縮放後正方形的邊長（0 表示不縮放）。接上變換鏈時會被忽略。',
      normalize: '套用正規化（mean=0.5, std=0.5）。接上變換鏈時會被忽略；資料集統計值的預設組合在 NormalizeTransform。',
      to_tensor: '將 PIL 影像轉為張量。接上變換鏈時會被忽略。',
    },
  },

  // ── Data / 變換鏈（core#136）──
  ResizeTransform: {
    description: '把每個樣本縮放成指定邊長的正方形',
    details: '放在 ToTensorTransform 之前。兩邊都明確指定，所以非正方形的影像會被壓扁，不會維持原本的比例。',
    params: {
      size: '縮放後正方形的邊長（像素）',
      interpolation: '重取樣濾波器。nearest 保留硬邊緣（遮罩、標籤圖）；bicubic 在照片上比較銳利。',
    },
  },
  ToTensorTransform: {
    description: 'PIL 影像轉成 0~1 的 CxHxW 浮點張量',
    details: '多數變換鏈的分界：幾何與色彩步驟放在它前面，NormalizeTransform 放在它後面。',
  },
  NormalizeTransform: {
    description: '各通道標準化為 (x - mean) / std',
    details: '需要張量，所以放在 ToTensorTransform 之後。預設組合收錄 ImageNet、CIFAR-10、CIFAR-100 公布的通道統計值。',
    params: {
      preset: '用來標準化的通道統計值。Half 會把 [0, 1] 映射到 [-1, 1]，也是 CodefyUI 在有預設組合之前一直採用的做法；想重現論文結果時，請選你實際訓練的資料集。',
      mean: '每個通道的平均值，以逗號分隔。只給一個值就套用到所有通道。',
      std: '每個通道的標準差，以逗號分隔。只給一個值就套用到所有通道。',
    },
  },
  RandomCrop: {
    description: '先補邊，再隨機取一個 size x size 的視窗',
    details: 'size 32 配 padding 4 是標準的 CIFAR-10 設定：物體每輪都會偏移幾個像素。',
    params: {
      size: '裁切後正方形的邊長（像素）',
      padding: '裁切前四邊各補上的像素數。設 0 會真的裁出比原圖小的視窗；補的量等於想要的位移量時，輸出大小會和輸入一樣。',
      padding_mode: '補上的邊框內容。constant 是黑色，reflect 則鏡射影像邊緣（不會留下人工邊框讓模型去學）。',
    },
  },
  RandomHorizontalFlip: {
    description: '以機率 p 左右鏡射影像',
    details: '用在照片上沒問題；但左右有意義的資料（數字、文字）不能這樣做。',
    params: {
      p: '每個樣本被翻轉的機率',
    },
  },
  RandomRotation: {
    description: '隨機旋轉，角度在 ±degrees 以內',
    details: '角度在範圍內均勻抽樣。小角度對手寫與衛星影像有幫助；角度太大會破壞方向本身就是特徵的類別。',
    params: {
      degrees: '旋轉範圍的半寬（度）。設 15 表示每個樣本最多往任一邊轉 15 度。',
      expand: '放大輸出畫布，避免角落被裁掉。這會改變影像尺寸，所以下游任何假設固定形狀的節點後面都要再接一個縮放。',
      fill: '旋轉後空出來的角落要填什麼值，單位取決於這一步在鏈中的位置。在 ToTensor 之前影像是 0-255，數值會取整數（255 是白色，0.5 變成 0）；在 ToTensor 之後是 0-1（1.0 是白色）。兩種情況下 0 都是黑色。',
    },
  },
  ColorJitter: {
    description: '隨機調整亮度、對比、飽和度與色相',
    details: '預設值（亮度、對比、飽和度 0.4，色相 0.1）是常見 ImageNet 配方採用的數值。',
    params: {
      brightness: '亮度會乘上一個從 [1-b, 1+b] 抽出的係數。設 0 表示停用。',
      contrast: '範圍規則與亮度相同。設 0 表示停用。',
      saturation: '範圍規則與亮度相同。設 0 表示停用。',
      hue: '色相會平移一個從 [-h, +h] 抽出的量，色環寬度為 1，所以上限是 0.5。請設小一點：超過 0.2 左右，某個類別賴以辨識的顏色就不再是那個類別的顏色了。',
    },
  },
  RandAugment: {
    description: '隨機挑 num_ops 個操作套用，強度相同',
    details:
      '操作集合是傾斜、平移、旋轉、色調分離、曝光過度、色彩、對比、亮度、銳利度、直方圖等化、自動對比與 identity。需要 PIL 影像或 ' +
      'uint8 張量，所以放在 ToTensorTransform 之前。',
    params: {
      num_ops: '每個樣本要套用幾個操作。論文的預設值是 2。',
      magnitude: '所有操作的強度，範圍是 0 到 num_magnitude_bins - 1。模型與資料集越大就調越高；小模型配小資料集，通常還沒需要 15 就已經欠擬合了。',
      num_magnitude_bins: '強度刻度的解析度。torchvision 的預設值是 31；改動它會連帶改變 magnitude 的意義。',
    },
  },
  ComposeTransform: {
    description: '依埠的順序把多條變換鏈合併成一條',
    details:
      '節點接節點本身就會組合，所以只有在兩條鏈分開建立、又要合進同一條流程時才需要它。沒接線的埠會跳過，三個埠只接 step_1 和 ' +
      'step_3 就是依序組合這兩條。',
    params: {
      steps: '要合併幾條鏈',
    },
  },
  CSVReader: {
    description: '把 CSV 載入為特徵、標籤與欄位名稱',
    details:
      '數值欄位組成 [N, F] 的 float32 張量；include_columns 會再縮小這個範圍，沒設定時非數值欄位一律捨棄。' +
      'target_column 指定的欄位變成字串標籤列表，target_type 設為 number 時則變成浮點數列表；有列缺少目標值時會停止執行並列出資料列編號，開啟 ' +
      'drop_missing_target 則改為捨棄這些列。整數標籤顯示為 \'1\' 而非 \'1.0\'。number 目標中有非數字的值時會停止執行並列出資料列編號。' +
      '特徵欄位中的 NaN 會保留，並記錄警告。沒設定 include_columns 時，標題空白的欄位（存檔時寫入的列索引，或每列結尾多一個逗號產生的空欄）' +
      '會被略過，含有任何文字格（例如 \'?\' 或 \'1,000\'）的欄位也會被略過，兩者都會在警告中列出。' +
      '檔案沒有標題列時關掉 skip_header，欄位會依序命名為 0、1、2。',
    params: {
      path: 'CSV 檔案路徑（絕對路徑或相對於後端工作目錄）。',
      target_column: '標籤欄位名稱（選填）。留空表示沒有標籤、純資料載入。',
      target_type: 'class：目標變成字串類別標籤。number：目標變成浮點數列表，用於回歸。',
      include_columns: '要保留的特徵欄位（逗號分隔，選填）。留空表示「除了 target 之外所有數值欄位」。',
      drop_missing_target: '捨棄目標值為空的列並記錄是哪些列。關閉時，這種列會讓執行停止並列出列編號。',
      skip_header: 'True 代表第一列是欄位名稱；False 則自動把欄位命名為 0、1、2…',
    },
  },
  ColumnSelector: {
    description: '從 2D 張量中挑出指定的欄位，依位置或名稱',
    details: '用名稱挑選時必須連上 columns 輸入；indices 與 names 同時設定時以 names 為準。',
    params: {
      indices: '以逗號分隔的欄位索引，例：「0,2,3」。當 names 為空時使用。',
      names: '以逗號分隔的欄位名稱。一旦設定就會蓋過 indices，並且需要連上 columns 輸入。',
    },
  },
  Normalize: {
    description: '沿指定軸正規化張量，並輸出所用的統計量',
    details:
      'zscore = $(x-\\mu)/\\sigma$、minmax = $(x-\\min)/(\\max-\\min)$、unit_norm = ' +
      '$x/\\|x\\|_2$。axis=0 逐欄計算，axis=1 逐列計算。整欄數值相同時除以 1 而不是 0，結果為 0 而非 NaN。' +
      'stats 接上另一個 Normalize 的統計量時，直接套用、不重新計算：把訓練集的 stats 接到測試集的 Normalize。' +
      '此時正規化方法依 stats 而定，mode 不起作用。逐列統計量（axis 1）只屬於計算它的那些列，' +
      '所以 axis 1 時接上的 stats 只決定正規化方法，每一列都用自己的統計量正規化。兩個節點的 axis 必須相同。',
    params: {
      mode: '正規化方法。',
      axis: '計算統計量的軸。0 = 逐欄，1 = 逐列。',
    },
  },
  DatasetSplit: {
    description: '用固定種子把資料集切成訓練與驗證兩份',
    details:
      '先用種子打亂樣本索引，同一個種子每次都得到同樣的切分。`subset` 會先只保留這麼多筆打亂後的樣本，' +
      '方便快速實驗。兩份共用輸入資料集的 transform。',
    params: {
      val_fraction: '保留作為驗證集的樣本比例。0 表示全部歸到訓練集。',
      subset: '切分前只隨機保留這麼多筆樣本。0 表示全部保留。',
      seed: '打亂用的種子。同一個種子得到同樣的切分。',
    },
  },
  TensorDataset: {
    description: '把特徵張量與目標配對成資料集',
    details:
      '包裝 torch.utils.data.TensorDataset，讓 DataLoader 與 TrainingLoop 能用張量訓練，例如 CSVReader → TrainTestSplit 的輸出。' +
      'target_type 為 number 時目標轉成 float32，一維目標會變成 [N, 1]，對齊單一輸出的模型，讓 MSELoss 逐元素比較。' +
      '為 class 時目標轉成給 CrossEntropyLoss 用的 int64 類別索引：標籤依排序編號（全是數字時依數值排序），classes 列出這個順序；' +
      '整數張量則直接視為類別索引。測試集或驗證集請把訓練集 TensorDataset 的 classes 輸出接到本節點的 classes 輸入：' +
      '這樣即使該切分缺少某個類別，編號仍與訓練集一致；出現訓練集沒有的標籤時會停止執行。' +
      '為 token 時目標維持原本形狀並轉成 int64，例如給 LMCrossEntropyLoss 用的 [N, T] 下一個 token 編號；浮點目標會被拒絕。特徵與目標的列數必須相同。',
    params: {
      target_type: 'number：float32 目標，用於回歸損失。class：int64 類別索引，用於 CrossEntropyLoss。token：維持原形狀的 int64 整數目標，例如給 LMCrossEntropyLoss 用的 [N, T] token 編號。',
    },
    inputs: {
      classes: '選填的類別順序，用來為標籤編號：在測試集的節點接上訓練集 TensorDataset 的 classes 輸出。',
    },
  },
  TrainTestSplit: {
    description: '把特徵與標籤切成訓練集與測試集',
    details:
      '切分本身呼叫的是 sklearn.model_selection.train_test_split。開啟 stratify ' +
      '會讓兩邊維持相同的類別比例，標籤不平衡時尤其重要。',
    params: {
      test_size: '保留作為測試集的樣本比例，必須大於 0 且小於 1（0 或 1 會讓其中一邊是空的）。',
      seed: '隨機洗牌的種子，方便可重現。',
      stratify: '是否在兩邊保留每個類別的比例（分層抽樣）。',
    },
  },
  KFoldSplit: {
    description: '把 k 折切分中的一折留作驗證集',
    details:
      'sklearn.model_selection.KFold 把資料列切成 `n_folds` 折；第 `fold` 折（從 0 起算）成為 x_val/y_val，其餘各折成為 x_train/y_train。' +
      '交叉驗證就是把 `fold` 從 0 掃描到 n_folds - 1，並依記錄的指標排序，例如 RegressionMetrics 的 `r2` 或 Accuracy 的 `accuracy`；' +
      '各變體的平均值就是交叉驗證分數。折的切法只取決於 n_folds、shuffle 與 seed，與執行的種子無關，所以每個變體切出的折都相同。' +
      '關掉 `shuffle` 時，每一折是依資料列順序連續的一段。`stratify` 改用 StratifiedKFold，讓每一折維持各類別的比例，需要類別標籤。',
    params: {
      n_folds: '折數，至少 2，且不能超過資料列數。',
      fold: '留作驗證集的那一折，從 0 到 n_folds - 1。把它掃描過這個範圍就是交叉驗證。',
      shuffle: '切折之前先打亂資料列。關閉時每一折是連續的一段。',
      seed: '打亂用的種子。同一個種子得到同樣的折。',
      stratify: '讓每一折維持各類別的比例（StratifiedKFold），需要類別標籤。',
    },
    inputs: {
      features: '特徵張量 [N, F]。',
      labels: '每個樣本的標籤或目標值（LIST 或張量）。',
    },
    outputs: {
      x_train: '`fold` 以外各折的特徵。',
      y_train: '`fold` 以外各折的標籤。',
      x_val: '第 `fold` 折的特徵。',
      y_val: '第 `fold` 折的標籤。',
    },
  },
  DatasetBatch: {
    description: '從資料集中取出一個批次，輸出影像與對應標籤',
    details:
      '影像輸出形狀為 (N, C, H, W)。標籤在分類資料集是 (N,) 的類別編號，在分割資料集是 (N, H, W) 的逐像素遮罩。' +
      'start_index 超過資料集長度時會繞回開頭。',
    params: {
      batch_size: '一次取幾筆樣本（決定輸出的 N）。',
      start_index: '從資料集的第幾筆開始取（方便換不同樣本觀察）。批次超過最後一筆時會繞回開頭：10 筆資料、start 8、batch 4 會取 8、9、0、1。',
    },
    inputs: {
      dataset: '來源資料集（例如 Dataset 節點輸出的 MNIST）。',
    },
    outputs: {
      images: '影像批次張量，形狀 (N, C, H, W)。',
      labels: '對應的標籤：分類資料集是 (N,) 類別；分割資料集是 (N, H, W) 的逐像素遮罩。',
    },
  },
  RowSelector: {
    description: '從 2D 張量中挑出指定的列，依位置或名稱',
    details:
      '用名稱挑選時必須連上 labels 輸入，張量的每一列對應一個標籤；indices 與 names 同時設定時以 names 為準。' +
      '一個名稱會選出所有帶有該標籤的列，例如 labels 為 [cat, dog, cat] 時 names=cat 得到兩列；多個名稱時依名稱列出的順序輸出。' +
      '要依條件（例如分數 > 80）篩選，請用 EDU 套件裡的 FilterRows。',
    params: {
      indices: '逗號分隔的列索引，例如 \'0,2,3\'。當 `names` 留空時使用。',
      names: '逗號分隔的列名稱，每個名稱選出所有帶有該標籤的列。設定時優先於 `indices`，且需要連上 `labels` 輸入。',
    },
    inputs: {
      tensor: '輸入的 2D 張量 [rows, cols]。',
      labels: '可選的列標籤清單，用 `names` 選列時需要連上。',
    },
    outputs: {
      tensor: '形狀為 [len(selected_rows), cols] 的張量。',
    },
  },
  SyntheticSegmentation: {
    description: '生成影像與逐像素遮罩的資料集',
    details:
      '每張是單通道小圖，上面隨機畫一到兩個形狀；遮罩逐像素標記 0 為背景、1 為圓形、2 為方形，規模小到能在 CPU 上訓練 UNet。' +
      '全部由 seed 在記憶體中生成，不需要下載；訓練集與測試集請用不同的 seed。',
    params: {
      image_size: '正方形影像邊長（像素）。CPU 上建議 32–96。',
      n_samples: '產生幾張影像。',
      noise: '加到影像上的高斯雜訊強度（不影響遮罩）。',
      seed: '亂數種子；換 seed 換一批不同的圖（train / test 用不同 seed）。',
    },
    outputs: {
      dataset: '分割資料集：每筆是 (影像 (1,H,W) float、遮罩 (H,W) 整數，0/1/2 三類)。',
    },
  },
  SyntheticShapes: {
    description: '生成小圖資料集，每張有一個柔和光斑',
    details:
      '影像為單通道，數值正規化到 [-1, 1]，也就是擴散模型訓練慣用的範圍。每個光斑是暗背景上的高斯函數，位置與大小由 seed 決定。' +
      '每筆附一個固定為 0 的假標籤，可以直接通過 DataLoader。',
    params: {
      image_size: '正方形影像邊長（像素）。擴散在 CPU 上偏慢，建議 16–32。',
      n_samples: '產生幾張影像。',
      seed: '亂數種子，決定這批光斑的位置與大小。',
    },
    outputs: {
      dataset: '影像生成資料集：每筆是 (影像 (1,H,W) float、範圍 [-1,1])。',
    },
  },

  // ── Training ──
  Optimizer: {
    description: '把梯度變成權重更新：11 種演算法',
    details:
      '共 11 種 torch.optim 演算法：Adam、SGD、AdamW、RMSprop、Adagrad、RAdam、NAdam、Rprop、ASGD、' +
      'Adamax、Adadelta。超參數只會在接受它的演算法下出現（momentum 屬於 SGD 與 RMSprop，betas 屬於 ' +
      'Adam 家族，amsgrad 只有 Adam 與 AdamW）；weight_decay 設成非 0 卻選了沒有這個參數的演算法（如 ' +
      'Rprop）會直接失敗，而不是悄悄忽略。不提供 LBFGS：它需要一個重新計算損失的 closure，TrainingLoop 的 step 不會傳入。',
    params: {
      type: '最佳化器演算法',
      lr: '學習率',
      weight_decay: '權重衰減（L2 懲罰）',
      momentum: '動量係數（0 = 單純的梯度下降）',
      betas: 'Adam 家族用來計算梯度與梯度平方移動平均的係數，格式為「beta1, beta2」',
      eps: '加在分母上的項，用來維持數值穩定。Adagrad 會沿用自己的 1e-10 預設值，不受此設定影響。',
      amsgrad: '使用 Adam 的 AMSGrad 變體',
      nesterov: 'Nesterov 加速梯度。需要 momentum > 0 且 dampening = 0。',
      dampening: '施加在動量項上的阻尼',
    },
  },
  Loss: {
    description: '交叉熵、MSE、BCE 等 11 種損失函數',
    details:
      '共 11 種 torch.nn 損失函數，都接受兩個張量 loss_fn(output, target)，也就是 TrainingLoop 的呼叫方式：' +
      'CrossEntropyLoss、MSELoss、BCEWithLogitsLoss、L1Loss、SmoothL1Loss、NLLLoss、KLDivLoss、HuberLoss、BCELoss、' +
      'HingeEmbeddingLoss（目標為 +1/-1）與 PoissonNLLLoss（輸出視為對數速率）。' +
      '需要三個張量的損失（MarginRankingLoss、CosineEmbeddingLoss）不在選項裡，因為 TrainingLoop 無法呼叫；' +
      '要用的話請在 PythonScript 節點裡呼叫。只有部分類型接受的選項（label_smoothing、類別權重、ignore_index、' +
      'pos_weight、delta）只會在適用的類型下出現。在 TrainingLoop 裡，CrossEntropyLoss 與 NLLLoss 遇到逐 token 的 ' +
      'logits [B, T, V] 搭配 [B, T] 類別目標時，會對每個 token 取平均，結果與 LMCrossEntropyLoss 相同：' +
      '輸出的前兩個維度與目標相符時，類別視為在最後一維。通道在前的輸出 [B, C, L] 搭配 [B, L] 目標，' +
      '則照 torch 的讀法處理。',
    params: {
      type: '損失函數類型',
      label_smoothing: '把 one-hot 目標變得平滑一些：0 表示硬目標，0.1 是常見的正則化強度',
      reduction: '如何合併每個樣本的損失：mean（平均）、sum（加總）或 none（維持逐樣本）',
      weight: '各類別的權重，以逗號分隔，例如兩類不平衡時可用「1, 5」。留空表示每個類別權重相同。',
      ignore_index: '不計入損失、也不產生梯度的目標值，例如 padding 標籤',
      pos_weight: '正類別的權重，可以是單一數字或每個輸出各一個。留空表示不加權。',
      delta: 'HuberLoss：誤差小於此值時取平方，大於時線性計算',
    },
  },
  TrainingLoop: {
    description: '訓練模型指定的輪數，輸出訓練後的模型與 loss',
    details:
      '驗證、早停、學習率排程、梯度裁剪、混合精度與梯度累積都是選用。接續訓練是把 CheckpointLoader.epoch 接到 ' +
      'start_epoch：輪數編號是整段訓練的絕對值，losses 只涵蓋這次執行跑過的輪。按停止會寫出中斷檢查點並回傳已算出的曲線，' +
      '不會報錯。',
    params: {
      epochs: '訓練 epoch 數量',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
      early_stopping_patience: '監控的指標未改善 N 個 epoch 後停止（0 = 停用）',
      monitor: '早停監控的指標。val_loss：越低越好（預設）。val_accuracy：越高越好，僅在使用分類損失函數（CrossEntropyLoss/NLLLoss，或單一輸出模型搭配 BCEWithLogitsLoss）且有接上 val_dataloader 時才會記錄；兩者缺一就會退回 val_loss 並記錄警告，而不是去監控一個從未被算出來的數值。',
      checkpoint_every: '每 N 個完整 epoch 存一次檢查點，讓伺服器當機時最多只損失 N 個 epoch，而不是整次執行。與 CheckpointSaver 互相獨立，恢復方式也相同：把 CheckpointLoader.epoch 接到 start_epoch。每個檢查點大小大約是模型加上最佳化器狀態（常常是模型本身的好幾倍），而且是在訓練執行緒上同步寫入；大模型搭配偏低的 N、跑很長的訓練，執行完之前可能會用掉好幾 GB 磁碟空間，因為執行中的任務目前沒有機制限制這件事（0 = 停用）',
      grad_clip_norm: '最大梯度範數裁剪（0 = 停用）',
      batch_metrics: '同時把每一批的損失記錄成 train_loss_batch 這條序列（預設關閉：每批一列資料量相當可觀）',
      precision: '混合精度。bf16 在 Ampere 以後的顯卡上可以把活化值的記憶體用量大約減半，其他都不用改；fp16 則是給更舊的顯卡用的，會額外搭配損失縮放器。val_accuracy 會用跟這個相同的精度計算（不會強制轉成 fp32），才能跟 val_loss 維持可比較性，但精度較低的 logit 在接近平手時可能讓 argmax 換邊，讓量出來的準確率有些微變動。裝置做不到的話會自動退回 fp32 並記錄下來。',
      accumulate_steps: '累積這麼多批之後才做一次最佳化器更新，同時把每一批的損失除以同一個數字。batch_size 8 搭配 4，梯度會等同於 batch_size 32，但記憶體裡同時只放 8 筆；前提是損失取平均、每一批都是滿的，而且沒有跨批次計算的層（BatchNorm 就會跨批次計算）（1 = 關閉）。',
      max_steps: '總共跑滿這麼多次最佳化器更新後就停止，不論 epochs 設定為何。算的是最佳化器更新次數而不是批次數，所以不管 accumulate_steps 設多少意思都一樣（0 = 不限制）',
      log_interval: '開啟批次指標時，每 N 批記錄一次。長時間執行時調高可以讓圖表稀疏一點。',
      scheduler_step: '學習率排程器何時前進（#297）。epoch 是歷史行為；optimizer_step 會在每次最佳化器更新後走一步，以步數計價的排程（warmup_cosine、total_steps = max_steps 的 OneCycleLR）在步數預算的執行裡需要這個模式。ReduceLROnPlateau 由指標驅動，兩種模式下都維持每 epoch 一步。這個設定同時決定 LRScheduler 節點上每一個長度（T_max、total_steps、step_size）的單位是什麼，以及排程長度提醒是拿哪一把尺去量：epoch 模式量的是 epoch 數，optimizer_step 模式量的是這次執行的最佳化器步數預算（#308）。',
      log_grad_norm: '每 log_interval 個最佳化器步記錄一次裁剪前的全域梯度範數（grad_norm 序列；設定 grad_clip_norm 時另記 grad_norm_clipped），可用來追查損失突波與訓練穩定性（#298）。',
      log_update_ratio: '每 log_interval 個最佳化器步記錄 ||lr×grad|| / ||weights||（全域近似）為 update_ratio 序列，學習率健康度的經典訊號，約 1e-3 是常見的健康量級（#298）。',
      val_every_steps: '每 N 個最佳化器步在接入的 val_dataloader 上做一次訓練中途驗證，記錄 val_loss_step 序列（0 = 關閉）。epochs=1 + max_steps 的跑法裡，這是取得驗證「曲線」而非單一終點的唯一方式（#298）。',
      checkpoint_every_steps: '每 N 個最佳化器步存一個週期檢查點（0 = 關閉）。步數里程碑快照是研究能力湧現的原料；單 epoch 的跑法裡每 epoch 檢查點永遠不會觸發（#298）。每個檔案存的是已完成的 epoch 數，從它續訓會重跑存檔當下那個 epoch。檔案大小警告同 checkpoint_every。',
      deterministic: '要求 PyTorch 使用決定性的運算核心。沒有決定性實作的運算會發出警告，而不會讓執行失敗。',
      tensorboard: '同時把指標寫成 TensorBoard 事件檔，放在這次執行專屬的資料夾裡。用 `tensorboard --logdir <路徑>` 開啟；該路徑會列在這次執行的產出檔案中。',
      strategy:
        'single：在單一程序中訓練（預設）。ddp：在排入 worker、指派兩張以上 GPU 的執行中，每張卡一個程序，以 DistributedDataParallel 一起訓練同一個模型；batch_size 是每張卡的批次大小。其他情況（畫布、這台伺服器、只有一張卡、匯出的腳本）ddp 會在單一程序中訓練，並留下提示。',
    },
    outputs: {
      optimizer:
        '這次執行實際用來訓練的最佳化器。接到 CheckpointSaver.optimizer，存檔來源就是畫面上看得到的連線（#148）：輸入的最佳化器可用時就是同一個物件，' +
        '參數對不上模型時則是重新建立的那一個；這種情況下從 Optimizer 節點接到 CheckpointSaver 會存到從未訓練過的狀態。' +
        '早停還原最佳權重之後，最佳化器狀態仍是最後一個 epoch 的。',
      grad_norms: '這次呼叫每一個最佳化器步裁剪前的全域梯度範數，一步一個值（不受 log_interval 稀疏化影響）。log_grad_norm 關閉時為空張量。',
    },
  },
  EvaluateModel: {
    description: '分類模型在資料集上的準確率，附答對數與總數',
    details:
      '以批次跑完整個資料集，對每筆取 argmax 與標籤比對。單一輸出的模型（[B, 1] 或 [B]，例如用 BCEWithLogitsLoss 訓練的）視為二元分類：logit 大於 0 預測為類別 1。標籤可以是 [N] 或 [N, 1]。' +
      '準確率同時會以 eval_accuracy 指標記在指定的 step 上，' +
      '同一張圖有兩顆 EvaluateModel 就要設不同的 step，否則會蓋掉彼此的點。',
    params: {
      batch_size: '評估時每批跑幾筆（不影響結果，只影響速度/記憶體）。',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
      precision: '前向傳播用的混合精度。bf16 在 Ampere 以後的顯卡上可以把活化值的記憶體用量大約減半，其他都不用改；fp16 則是給更舊的顯卡用的。不論選哪一種，參數都維持 fp32；但降精度的前向傳播仍可能讓量出來的準確率有些微變動（精度較低的 logit 在接近平手時可能讓 argmax 換邊），所以要回報的準確率應該用 fp32 這個數字。裝置做不到的話會自動退回 fp32 並記錄下來。',
      step: 'eval_accuracy 這個指標記錄時使用的 step 值。同一張圖裡有多個 EvaluateModel 節點時（例如微調前後的比較），需要各自設定不同的 step，否則會在圖表上互相覆蓋。',
    },
  },
  BackwardOnce: {
    description: '標記反向傳播的起點，張量原樣輸出',
    details:
      'Backward 模式是工具列上的開關。開啟時，引擎會對這裡輸出的張量取合成純量 $\\mathcal{L} = ' +
      '\\sum(\\text{input})$ 再做反向傳播；關閉時節點照樣執行，只是原樣傳遞、沒有副作用。',
  },

  FreezeParameters: {
    description: '依名稱前綴凍結或解凍參數',
    details:
      '對名稱以 match 中任一前綴（以逗號分隔，空白表示全部）開頭的參數設定 requires_grad；開啟 invert 時改為作用在不符合的參數上：' +
      'match 填分類頭的前綴並開啟 invert，就是只訓練分類頭。模型就地修改後原樣往下傳。report 列出目前凍結與可訓練的參數張量數與參數數，' +
      '並列出沒有對到任何參數的前綴。',
    params: {
      mode: 'freeze 關閉 requires_grad，unfreeze 打開',
      match: '以逗號分隔的參數名稱前綴；空白表示全部',
      invert: '改為作用在不符合前綴的參數上',
    },
  },
  LRScheduler: {
    description: '訓練中改變學習率：12 種排程',
    details:
      '共 12 種排程，含 torch.optim.lr_scheduler 的 StepLR、MultiStepLR、ExponentialLR、' +
      'CosineAnnealingLR、CosineAnnealingWarmRestarts、ReduceLROnPlateau、OneCycleLR、LinearLR、' +
      'PolynomialLR，以及用 SequentialLR 組成的 warmup 系列。step_size、T_max、total_steps 的單位由 TrainingLoop 的 ' +
      'scheduler_step 決定：預設是輪數，另一種是最佳化器步數。長度大於整段訓練時排程跑不完。',
    params: {
      type: '排程器類型',
      step_size:
        'StepLR：每隔多久降一次學習率。MultiStepLR（milestones 留空時）：在此值的 1、2、3、4 倍處各降一次。單位跟著 TrainingLoop.scheduler_step 走（#308）：預設的 epoch 模式算的是 epoch（不是 batch），optimizer_step 模式算的是最佳化器步數。兩種模式下都必須小於整次執行在該單位下的長度，否則第一次下降永遠不會發生，整次執行都在同一個學習率上跑。',
      gamma:
        'StepLR、MultiStepLR、ExponentialLR 的衰減因子；ReduceLROnPlateau 也拿它當 factor。',
      T_max:
        'CosineAnnealingLR：一個餘弦週期的長度。單位跟著 TrainingLoop.scheduler_step 走（#308）：預設的 epoch 模式單位是 epoch，要設成和 TrainingLoop.epochs 一樣；optimizer_step 模式單位是最佳化器步數，要改成設成整次執行的步數預算（有設 max_steps 就是它，否則是 epochs × 每個 epoch 的批次數 ÷ accumulate_steps）。兩種模式下設小了會讓週期提早結束、餘弦曲線再往上翻，執行的尾段學習率反而是升的；設大了則是只走到曲線中途、結束時學習率還很高。兩者通常會少掉幾個百分點的準確率，而且畫面上完全看不出來是排程造成的。這裡刻意不強制：截斷的排程本來就是合理選擇。CosineAnnealingWarmRestarts 會把這個值當成 T_0（第一次重啟前的週期長度），那種情況下設成和整次執行的長度一樣反而永遠不會重啟。',
      milestones:
        'MultiStepLR：以逗號分隔的降速點，例如 "30, 80"，單位與 step_size 相同。留空則沿用舊規則：step_size 的 1、2、3、4 倍。',
      eta_min: 'CosineAnnealingLR / CosineAnnealingWarmRestarts：餘弦曲線降到的最低學習率。',
      T_mult: 'CosineAnnealingWarmRestarts：每次重啟後的週期是前一個的幾倍長。1 表示每個週期都是 T_max。',
      mode:
        'ReduceLROnPlateau：監看的指標應該下降還是上升。min 跟著驗證損失（沒有接 val_dataloader 時改看訓練損失）；max 跟著 val_accuracy，需要接 val_dataloader 並使用分類損失。',
      patience: 'ReduceLROnPlateau：監看的指標（見 mode）連續幾個 epoch 沒有進步，才把學習率乘上 gamma。',
      threshold: 'ReduceLROnPlateau：損失要進步多少比例才算變好（1e-4 = 0.01%）。',
      min_lr: 'ReduceLROnPlateau：學習率不會降到這個值以下。',
      max_lr: 'OneCycleLR 的最大學習率',
      pct_start: 'OneCycleLR：整個週期中把學習率升到 max_lr 所佔的比例，之後開始退火。',
      total_iters:
        'LinearLR / PolynomialLR：學習率到達最終值所需的排程器步數，之後維持不變。單位與 step_size 相同（TrainingLoop.scheduler_step）。',
      start_factor: 'LinearLR：起始學習率佔最佳化器學習率的比例（須大於 0）。小於 end_factor 即為暖身。',
      end_factor: 'LinearLR：最終學習率佔最佳化器學習率的比例。',
      power: 'PolynomialLR：衰減曲線的指數；1 表示在 total_iters 內直線降到 0。',
      total_steps:
        'OneCycleLR：整個 one-cycle 排程的長度；warmup 家族也用這個值當總長（暖身斜坡 + 衰減）。單位跟著 TrainingLoop.scheduler_step 走（#308）：預設的 epoch 模式是 epoch 數，要填 TrainingLoop.epochs，不是 batch 數（OneCycleLR 官方文件講的 step 是 batch）；optimizer_step 模式下它就是那個步數，要填整次執行的步數預算：有設 max_steps 就是它，否則是 epochs × 每個 epoch 的批次數 ÷ accumulate_steps。預設值 1000 遠大於一般的 epoch 數，在 epoch 模式照著不改就只會走到週期的開頭：學習率稍微升上去，然後從來不會退火下來。',
      warmup_steps:
        'warmup_cosine / warmup_linear / constant_with_warmup：先以線性斜坡從 ~0 升到最佳化器學習率的步數，之後才進入衰減段。以「排程器步」計價，搭配 TrainingLoop 的 scheduler_step=optimizer_step 並把 total_steps 設成該跑的 max_steps，「暖身 100 步再在 1500 步內退火」才是字面意思（#297）。預設的 scheduler_step=epoch 模式下一個排程器步就是一個 epoch，所以預設的 100 在只跑 5 個 epoch 的執行裡斜坡根本爬不完，整次執行都不會用到你設定的學習率（#308）。',
    },
  },

  // ── IO ──
  ImageReader: {
    description: '讀取影像為 (C,H,W) 張量，值域 [0,1]',
    details:
      '只寫檔名時會先找上傳影像目錄，找不到才依原樣相對於執行圖的行程工作目錄解析。resize 設為 0 就保留原尺寸。' +
      '把訓練資料集用的變換鏈接到 transform，影像就會以相同方式前處理，此時 resize 與 [0, 1] 轉換不再套用。' +
      'add_batch_dim 會輸出 (1, C, H, W)，可直接送進需要批次維度的模型。',
    params: {
      path: '選擇已上傳的影像，或上傳新檔案',
      mode: '載入影像的色彩模式（L = 灰階）',
      resize: '縮放為 (resize, resize) 正方形（0 = 不縮放）。接上變換鏈時會被忽略。',
      add_batch_dim: '輸出 (1, C, H, W)，影像可直接送進需要批次維度的模型',
    },
  },
  ImageWriter: {
    description: '把影像張量存成 PNG/JPEG/BMP/TIFF',
    details:
      '副檔名跟著選定的格式走（.jpeg 與 .tif 會照原樣保留）。相對路徑會寫到資料目錄下的 output 資料夾。超過一張的 (N, C, H, W) 批次會每張各寫一個檔案，' +
      '檔名後加上補零的編號（shape_0.png、shape_1.png……）；先前較大批次留下的檔案不會刪除。' +
      '浮點數值視為 [0, 1] 並裁切到這個範圍，有負值時會在執行紀錄留下警告；uint8 影像視為 0-255。' +
      '把 directory 接到 ImageBatchReader 的 directory，就能在寫完之後讀回這些檔案。',
    params: {
      path: '輸出檔案路徑',
      format: '影像格式',
    },
  },
  VideoWrite: {
    description: '把幀張量編碼成 mp4 或 gif，寫入媒體目錄',
    details:
      '輸入可以是 (T, C, H, W) 或 (T, H, W, C)。PATH 上有 ffmpeg 執行檔就輸出 mp4，沒有就退回 ' +
      'Pillow 輸出 gif。同名檔案會被覆蓋；另外輸出可在編輯器內嵌播放的參照與中間幀的 PNG。',
    params: {
      filename: '媒體目錄下的檔名（可含子資料夾）；副檔名依格式決定，同名會覆寫',
      format: 'auto：PATH 上有 ffmpeg 則 mp4，否則 gif。gif 永遠可用；mp4 需要安裝 ffmpeg',
      fps: '播放幀率（每秒幀數）。mp4 照原值保存；gif 的幀間隔以 1/100 秒為單位，所以會取整成 100/n（24 → 25、30 → 33.3，最高 50），video 輸出回報的是取整後的幀率',
      resize: '輸出高度（像素），等比縮放、最近鄰（0 = 原始大小）；96px 的研究畫面放大 2-3 倍較易觀看',
    },
  },
  VideoLoad: {
    description: '解碼影片為幀張量 (T,3,H,W)、fps 與幀數',
    details:
      '幀是 float、值域 [0,1]。mp4 與 webm 走 ffmpeg 執行檔解碼，gif 走 Pillow。相對路徑以媒體目錄為基準，' +
      '也就是 VideoWrite 的輸出位置。沒設 max_frames 時，長影片會整支載進記憶體。',
    params: {
      path: '影片檔案：絕對路徑，或相對於媒體目錄',
      max_frames: '最多解碼幀數（0 = 全部）；未設上限的長片會整段載入記憶體',
      stride: '每 N 幀取 1 幀（fps 輸出會等比例下降）',
    },
  },
  ImageBatchReader: {
    description: '把目錄下每張影像堆成 (N, C, H, W)',
    details:
      '符合 glob 樣式的檔案依檔名排序讀入，並全部縮放成同一個正方形尺寸才能堆疊；開不起來的影像會略過。max_images 可限制讀取張數。' +
      '接到 transform 的變換鏈（訓練資料集的 eval_transform）會取代 resize 與 [0, 1] 轉換，批次的前處理就和訓練資料完全相同；' +
      '此時每張影像處理後的尺寸必須一致。接上 directory（ImageWriter 的 directory 輸出）時會取代 directory 參數，並在寫入之後才執行；' +
      '規則相同，必須位於資料目錄或範例目錄之內。',
    params: {
      directory: '包含影像檔案的目錄',
      pattern: '檔案比對模式（如 *.png、*.jpg）',
      resize: '將所有影像調整為此正方形大小（批次處理必需）。接上變換鏈時會被忽略。',
      max_images: '最大載入影像數（0 = 全部）',
      mode: '色彩模式',
    },
  },
  FileReader: {
    description: '讀文字或 CSV 檔為字串，數值 CSV 另出張量',
    details:
      'csv 模式把數值列轉成 2D 浮點張量，只要有一格不是數字或某一列的欄數不同，張量輸出就是空的，執行紀錄會指出是哪一列；text 模式恆為空。相對路徑落在 graphs ' +
      '目錄（專案模式下是 assets/data），專案資料目錄以外的檔案一律拒讀。',
    params: {
      path: '檔案路徑',
      mode: '讀取方式',
      encoding: '文字編碼',
      csv_header: 'CSV 是否有標頭列（載入為張量時跳過）',
    },
  },

  ModelSaver: {
    description: '把模型權重或整個模組存成檔案',
    details:
      'state_dict 模式只存權重，也是預設；full_model 模式把整個模組 pickle 起來，遇到定義在函式內的層類別會直接拒存。' +
      '路徑用 .pth 也可以，safetensors 只支援 state_dict，相對路徑會寫到 models 目錄。',
    params: {
      path: '輸出檔案路徑（.pt、.pth 或 .safetensors）',
      save_mode: '儲存模式：state_dict（推薦）或完整模型',
      format: '檔案格式：pytorch（.pt/.pth）或 safetensors（.safetensors）',
    },
  },
  ModelLoader: {
    description: '從檔案載入權重到模型，或直接載入整個已儲存的模型',
    details:
      'state_dict 模式要接上模型，可讀 .pt、.pth 或 .safetensors。full_model 模式在 torch ' +
      '受限的 unpickler 下重建整個模組，只接受原生 torch.nn 層與 CodefyUI 自己的層，其餘一律拒絕，' +
      '包含自訂節點與外掛的類別。檔案中的張量名稱與模型完全對不上時會拒絕載入；strict 關閉時若只載入一部分，' +
      '執行紀錄會列出略過的張量。',
    params: {
      path: '權重檔案路徑（.pt、.pth 或 .safetensors）',
      load_mode:
        '載入模式：state_dict（需要模型輸入）或 full_model 完整模型。full_model 會重建存檔中的模組本身，並且在 torch 的受限解序列化器下讀取，因此只接受由標準 torch.nn 層與 CodefyUI 自己的層組成的模型，其餘一律拒絕 ， 包含來自自訂節點或外掛的類別，以及除了 transformer 層會存下的那兩個 torch 啟動函式以外的任何函式',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
      strict: '是否嚴格要求 state_dict 中的鍵值匹配（僅 state_dict 模式）',
    },
  },
  CheckpointSaver: {
    description: '存下模型、最佳化器、epoch 與損失歷史',
    details: '學習率排程與 fp16 損失縮放狀態在對應輸入有接線時也會一併存入。相對路徑會寫到 models 目錄，CheckpointLoader 讀的是同一種格式。',
    params: {
      path: '輸出檢查點檔案路徑',
      epoch: '要存進檢查點的 epoch 數：已完成的 epoch 數，CheckpointLoader.epoch 會把它交回 TrainingLoop.start_epoch。有接上 epoch 輸入時以輸入為準，忽略這個參數',
    },
  },
  CheckpointLoader: {
    description: '還原模型與最佳化器，輸出存檔時的 epoch',
    details:
      'epoch 輸出接到 TrainingLoop.start_epoch，損失歷史與 fp16 損失縮放狀態也會一併輸出。只有 ' +
      'lr_scheduler 接上 LRScheduler 時才會還原排程位置；沒接就丟棄並提示，改由 TrainingLoop 重放 ' +
      'start_epoch 步數推算。',
    params: {
      path: '檢查點檔案路徑',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
    },
  },
  Inference: {
    description: '以 eval 模式對模型做前向傳播，不計算梯度',
    details:
      'eval() 與搬到指定裝置這兩件事都直接作用在接進來的模型上，節點結束後仍然有效。' +
      '浮點輸入會轉成模型的 dtype（float64 資料在任何裝置上都能用）；整數輸入原樣傳入，供以 Embedding 開頭的模型使用。',
    params: {
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
    },
  },
  GraphInput: {
    description: '宣告這張圖的具名輸入，輸出外部傳進來的值',
    details:
      'API 呼叫端以 POST /api/graph/run 提供值；在畫布上執行時改用 default 參數。要接一個 Start 節點進來，' +
      '這個節點才會執行。type=image 時 API 傳 base64，畫布則讀伺服器本機的檔案路徑。',
    params: {
      name: '這個輸入在契約裡的名稱。必須符合 ^[a-zA-Z_][a-zA-Z0-9_]{0,63}$（英文字母、數字、底線，不能以數字開頭）。',
      type: 'API 呼叫端要傳給這個輸入的 JSON 型別。',
      required: '設為 False 時，API 呼叫端可以不傳這個輸入，改用 default。影像輸入必須保持必填。',
      default: '在畫布上執行時一律用這個測試值；只有 required=False 時，API 才把它當成備用值。依 type 解析（只有這裡會解析字串）。type=image 時是伺服器本機的檔案路徑，只供畫布執行使用。',
    },
  },
  GraphOutput: {
    description: '宣告這張圖的具名輸出，回傳接進來的值',
    details: 'POST /api/graph/run 會以這個節點的 name 為鍵回傳該值，CLI 執行器讀的是同一份契約。',
    params: {
      name: '這個輸出在契約裡的名稱。必須符合 ^[a-zA-Z_][a-zA-Z0-9_]{0,63}$（英文字母、數字、底線，不能以數字開頭）。',
    },
  },

  // ── Data Flow ──
  Switch: {
    description: '依從 0 開始的索引，轉發其中一個輸入',
    details:
      'selector 參數決定要轉發哪個輸入；selector 埠有接線時，改用執行時算出的值。接上最後一個空輸入時會再多出一個。' +
      '索引超出範圍或指到沒接線的輸入時，執行會停止並回報錯誤。用參數選擇時，只接到未選輸入的節點不會執行；' +
      '用埠選擇時，要到執行中才知道選哪個，所以所有已接線的輸入都會先算完。',
    params: {
      selector: '要轉發的輸入索引（從 0 開始）；selector 埠有接線時以埠的值為準',
      inputs: '可選擇的輸入數量',
    },
  },
  Map: {
    description: '對清單中的每個元素各跑一次子圖，收集成結果清單',
    details:
      'subgraph 參數填的是已儲存的預設組合名稱；它的第一個對外輸入接收每個元素，第一個對外輸出就是該元素的結果。一個元素算一個工作單位，' +
      '中途停止會在元素之間中斷並回傳已完成的部分。',
    params: {
      subgraph: '要套用到每個元素的子圖/預設組合名稱',
    },
  },
  Reduce: {
    description: '把清單聚合成單一值：總和、平均、最小、最大',
    details:
      'operation 可選 sum、mean、min、max、concat、stack、first、last，dim 只對 concat 與 ' +
      'stack 有作用。除了 first 與 last 之外，元素必須是數值或張量，空清單會直接報錯。',
    params: {
      operation: '聚合運算',
      dim: 'concat/stack 運算的維度',
    },
  },

  // ── Tensor Operations ──
  Permute: {
    description: '重新排列張量的維度順序',
    params: {
      dims: '新的維度順序（逗號分隔整數）',
    },
  },
  Squeeze: {
    description: '移除張量中大小為 1 的維度',
    params: {
      dim: '要壓縮的維度（-1 表示全部）',
    },
  },
  Unsqueeze: {
    description: '在指定位置插入一個大小為 1 的維度',
    params: {
      dim: '要插入的維度位置',
    },
  },
  Transpose: {
    description: '交換張量的兩個維度',
    details:
      '包裝 `torch.transpose(tensor, dim0, dim1)`。形狀規則：`dim0` 與 `dim1` 的大小互換，' +
      '例如 (B, T, C) 搭配 -2、-1 會得到 (B, C, T)。要一次重排兩個以上的維度，請改用 Permute。',
    params: {
      dim0: '要交換的第一個維度',
      dim1: '要交換的第二個維度',
    },
  },
  Slice: {
    description: '切出張量的一部分，寫法如 x[:, 1:3]',
    details:
      'Python / torch 的基本索引（`x[...]`）。`slices` 從第 0 維開始，每一維寫一項並以逗號分隔：' +
      '`start:stop:step`（任何部分都可省略）、`:` 或 `all` 表示保留整維、單一索引如 `0` 或 `-1`' +
      '（會移除該維，等同 `x[:, 0]`），以及 `...` 代表所有沒列出的維度。負數的 start / stop 從尾端算起，' +
      '超出範圍的邊界會被截到範圍內。沒列出的維度保持完整。輸出形狀：大小為 n 的維度被切後變成 ' +
      '`len(range(*slice(start, stop, step).indices(n)))`，例如 n=3 時 `-2:2` 只留 1 個元素。' +
      'step 必須是正數，要反轉某一維請用 Flip。結果是與輸入共用記憶體的視圖（view）。',
    params: {
      slices: '每一維一項，例如 \':, 1:3\' 或 \'..., -1\'（start:stop:step）',
    },
  },
  Select: {
    description: '沿某一維取出單一索引並移除該維（x[:, 0]）',
    details:
      '包裝 `torch.select(tensor, dim, index)`。形狀規則：`dim` 這一維會被移除，' +
      '所以 (B, T, C) 搭配 dim=1 會得到 (B, C)。負數的 `dim` 與 `index` 從尾端算起，' +
      '因此 dim=1、index=-1 就是最後一個時間步。想保留該維，請用 Slice 寫 `i:i+1`。',
    params: {
      dim: '要從哪一維取（負數從尾端算起）',
      index: '沿該維的索引（-1 表示最後一個）',
    },
  },
  IndexSelect: {
    description: '依給定順序沿某一維挑出多個索引',
    details:
      '包裝 `torch.index_select(tensor, dim, index)`。索引來自 `index` 埠（一維整數張量），' +
      '沒有連線時則讀 `indices` 參數，例如 `0,2,2`。形狀規則：第 `dim` 維變成 `len(index)`，' +
      '其他維度不變。索引可以重複；負數索引從尾端算起。',
    params: {
      dim: '沿著哪一維挑選',
      indices: '以逗號分隔的整數索引，沒有連接索引張量時使用',
    },
  },
  Gather: {
    description: '依索引張量沿某一維取出元素',
    details:
      '包裝 `torch.gather(tensor, dim, index)`：dim=1 時 `out[i][j] = tensor[i][index[i][j]]`。' +
      '形狀規則：輸出的形狀與 index 相同；index 的維度數與輸入相同，且在其他維度上不能比輸入大。' +
      '常見用法：取出每個目標類別的對數機率，`logp.gather(1, target.unsqueeze(1))`。',
    params: {
      dim: '沿著哪一維收集',
    },
  },
  Scatter: {
    description: '把 src 的值寫入副本中 index 指定的位置',
    details:
      '包裝 `torch.scatter(tensor, dim, index, src)`（reduce 為 `none`）與 `torch.scatter_add`' +
      '（reduce 為 `add`），是 Gather 的反向操作：dim=1 時 `out[i][index[i][j]] = src[i][j]`（或 `+=`）。' +
      '輸入本身不會被修改。形狀規則：輸出與輸入同形狀；index 與 src 的維度數相同，且 index 不大於 src（只用到 src 中 index 涵蓋的部分）。' +
      '使用 `none` 而索引重複時，哪一筆寫入會留下並不確定，所以 src 需要梯度時節點會拒絕；要把它們加總請用 `add`。' +
      '浮點數的 src 不會寫進整數張量。',
    params: {
      dim: '沿著哪一維寫入',
      reduce: 'none 直接覆寫，add 加到原有的值上',
    },
  },
  Flip: {
    description: '沿指定維度反轉元素順序',
    details:
      '包裝 `torch.flip(tensor, dims)`。形狀不變。對影像 (C, H, W) 而言，`dims=-1` 是水平翻轉，' +
      '`-2` 是垂直翻轉。與 numpy 不同，torch 會複製資料，而不是回傳視圖。',
    params: {
      dims: '要反轉的維度，以逗號分隔（例如 \'-1\' 或 \'0,1\'）',
    },
  },
  Roll: {
    description: '沿維度平移元素，超出尾端的會繞回開頭',
    details:
      '包裝 `torch.roll(tensor, shifts, dims)`。形狀不變；被推出尾端的元素會出現在開頭。' +
      '`shifts` 與 `dims` 是等長的逗號分隔清單（每一維一個位移量）。`dims` 留空時，' +
      '會把張量攤平後平移，再還原形狀。',
    params: {
      shifts: '每一維的位移量，以逗號分隔（負數往左移）',
      dims: '要平移的維度，以逗號分隔；留空則平移攤平後的張量',
    },
  },
  Expand: {
    description: '不複製資料，把大小為 1 的維度廣播成更大的尺寸',
    details:
      '包裝 `tensor.expand(*sizes)`。只有大小為 1 的維度能放大；`-1` 表示維持原大小。' +
      '`sizes` 可以比張量的維度多，多出的維度會加在最前面。結果是視圖，寫入它並不安全；' +
      '要真正複製資料，或要平鋪大小不是 1 的維度，請改用 Repeat。',
    params: {
      sizes: '每一維的目標大小，以逗號分隔；-1 表示維持原大小',
    },
  },
  Repeat: {
    description: '沿每一維重複張量，把它平鋪開來',
    details:
      '包裝 `tensor.repeat(*repeats)`（與 `torch.tile` 相同，但 `repeats` 必須涵蓋每一維）。' +
      '形狀規則：第 i 維變成 `size[i] * repeats[i]`；多出的前置項目會新增維度。資料會被複製。' +
      '若要 `repeat_interleave`（每個元素原地重複），不是這個節點。',
    params: {
      repeats: '每一維重複的次數，以逗號分隔',
    },
  },
  Pad: {
    description: '在張量最後幾個維度的周圍加上填充',
    details:
      '包裝 `torch.nn.functional.pad(tensor, pad, mode, value)`。`pad` 從「最後一維」開始成對列出：' +
      '`1,1` 讓最後一維左右各補 1，`1,1,2,2` 再讓前一維各補 2。形狀規則：每個被填充的維度增加 left + right。' +
      '`constant` 填入 `value`；`reflect` 以邊緣為鏡面反射（不重複邊緣），每個填充量都必須小於該維大小；' +
      '`replicate` 重複邊緣值；`circular` 繞回另一端。填充量為負數時改為裁切。三種非 constant 模式最多填充最後 3 維，' +
      '且張量前面還要多一到兩維（批次 / 通道）；reflect 與 replicate 不接受布林張量。',
    params: {
      pad: '從最後一維開始的 (左, 右) 填充量，例如 \'1,1,2,2\'',
      mode: '填充方式',
      value: 'constant 模式的填充值',
    },
  },
  Tril: {
    description: '保留矩陣的下三角，其餘歸零',
    details:
      '包裝 `torch.tril(tensor, diagonal)`，作用在最後兩維；形狀不變。所選對角線上方的元素變成 0。' +
      '全 1 矩陣取 `tril` 就是解碼器的因果遮罩（1 表示該 token 可以注意的位置）。',
    params: {
      diagonal: '0 為主對角線；正數往上移，負數往下移',
    },
  },
  Triu: {
    description: '保留矩陣的上三角，其餘歸零',
    details:
      '包裝 `torch.triu(tensor, diagonal)`，作用在最後兩維；形狀不變。所選對角線下方的元素變成 0。' +
      '全 1 矩陣以 diagonal=1 取 `triu`，標出的正是因果遮罩要擋住的未來位置。',
    params: {
      diagonal: '0 為主對角線；正數往上移，負數往下移',
    },
  },
  Cast: {
    description: '把張量轉成另一種資料型別，例如 int64 或 bool',
    details:
      '包裝 `tensor.to(dtype)`。形狀不變。浮點數轉整數會向零截斷；轉成 `bool` 時任何非零值都是 True。' +
      '梯度只會在浮點型別之間傳遞：轉成整數或 bool 後就與計算圖斷開。',
    params: {
      dtype: '目標資料型別',
    },
  },
  MoveDim: {
    description: '把某一維移到新位置',
    details:
      '包裝 `torch.movedim(tensor, source, destination)`。例如影像 (H, W, C) 搭配 source=-1、destination=0 ' +
      '會變成 (C, H, W)。其他維度保持原本的相對順序；要指定完整順序請改用 Permute。',
    params: {
      source: '要移動的維度',
      destination: '移動後的位置',
    },
  },
  Unflatten: {
    description: '把一個維度拆成多個，例如 784 拆成 28,28',
    details:
      '包裝 `torch.unflatten(tensor, dim, sizes)`，是 Flatten 的反向操作。`sizes` 的乘積必須等於 `dim` 的大小；' +
      '可以有一項寫 -1 讓它自動推算。例如 (B, 784) 搭配 dim=1、sizes=1,28,28 會得到 (B, 1, 28, 28)。' +
      '常見用法：拆出注意力頭，(B, T, C) 變成 (B, T, heads, C/heads)。',
    params: {
      dim: '要拆開的維度',
      sizes: '新的各維大小，以逗號分隔；可有一項為 -1',
    },
  },
  Sort: {
    description: '沿某一維排序，並給出每個值原本的位置',
    details:
      '包裝 `torch.sort(tensor, dim, descending, stable=True)`。兩個輸出都與輸入同形狀：`values` 沿 `dim` 排好序，' +
      '`indices`（int64）是每個值原本的位置，也就是 `torch.argsort`。相等的值保持原本的順序。',
    params: {
      dim: '沿著哪一維排序',
      descending: '由大到小',
    },
  },
  TopK: {
    description: '沿某一維取出最大（或最小）的 k 個值',
    details:
      '包裝 `torch.topk(tensor, k, dim, largest, sorted=True)`。形狀規則：第 `dim` 維變成 `k`，其他維度不變。' +
      '`indices`（int64）是沿 `dim` 的位置，可以直接接到 Gather。常見用法：top-5 準確率、top-k 取樣。',
    params: {
      k: '要保留幾個值',
      dim: '沿著哪一維搜尋',
      largest: '取最大值（關閉則取最小值）',
    },
  },
  Arange: {
    description: '依固定間距 step 遞增的一維張量',
    details:
      '包裝 `torch.arange(start, end, step)`。與 Python 的 `range` 一樣不含終點：start=0、end=5 得到 [0, 1, 2, 3, 4]。' +
      '形狀規則：共 `ceil((end - start) / step)` 個元素。`int64` 適合位置與索引（例如 Embedding 的輸入），' +
      '其他情況用 `float32`。選 int64 時，start、end、step 都必須是整數。想固定點數而非間距，請改用 Linspace。',
    params: {
      start: '第一個值',
      end: '終止值（不含）',
      step: '相鄰兩值的間距（負數表示遞減）',
      dtype: '元素型別',
    },
  },
  Linspace: {
    description: '頭尾都包含、等距分布的一維張量',
    details:
      '包裝 `torch.linspace(start, end, steps)`（float32）。與 Arange 不同，`start` 與 `end` 都包含在內，' +
      '而且由你決定點數：start=0、end=1、steps=5 得到 [0, 0.25, 0.5, 0.75, 1]。形狀：(steps,)。',
    params: {
      start: '第一個值',
      end: '最後一個值（包含）',
      steps: '點的數量',
    },
  },
  RandomTensor: {
    description: '隨機張量：均勻分布、常態分布或隨機整數',
    details:
      '`rand` 包裝 `torch.rand`（在 [low, high) 之間均勻分布；high - low 比 low 小很多時，float32 捨入可能剛好得到 high），`randn` 包裝 `torch.randn`（常態分布），' +
      '`randint` 包裝 `torch.randint(low, high)`（int64，不含 `high`）。`randn` 的值是 `mean + std * randn`，' +
      '其中 mean = `low`、std = `high`。亂數取自 torch 的全域產生器，與 TensorCreate 相同，' +
      '因此在圖的設定中指定 seed 後，每次執行都會得到相同的數字。',
    params: {
      shape: '形狀（逗號分隔整數，例如 \'2,3\'）',
      distribution: 'rand：均勻分布，randn：常態分布，randint：整數',
      low: 'rand/randint：最小值；randn：平均值',
      high: 'rand/randint：上界（不含）；randn：標準差',
    },
  },
  TensorLike: {
    description: '產生與輸入同形狀的新張量：全 0、全 1 或隨機',
    details:
      '包裝 `torch.zeros_like`、`ones_like` 與 `full_like`；`rand` 與 `randn` 的效果類似 `rand_like` 與 `randn_like`。只沿用輸入的形狀、' +
      '資料型別與裝置，不使用它的數值，結果也不會連到輸入的梯度。`rand` 與 `randn` 需要浮點數輸入；' +
      '它們用全域產生器在 CPU 上產生新的連續張量，再移到輸入的裝置，所以有 seed 的執行在任何裝置上都會重現相同結果。' +
      '輸入是整數或布林張量時，`full` 的 `value` 必須是整數（布林只能是 0 或 1）。',
    params: {
      fill: '要填入什麼',
      value: '填入值（用於 full）',
    },
  },
  OneHot: {
    description: '把類別索引轉成獨熱（one-hot）向量',
    details:
      '包裝 `torch.nn.functional.one_hot(index, num_classes)`，再轉成 float32，方便接到損失函數或矩陣乘法。' +
      '形狀規則：在最後新增一個大小為 `num_classes` 的維度，所以 (B,) 會變成 (B, num_classes)。' +
      '`num_classes=-1` 會用最大索引 + 1。輸入必須是 0..num_classes-1 之間的整數。',
    params: {
      num_classes: '類別數（-1：最大索引 + 1）',
    },
  },
  Detach: {
    description: '停止梯度：數值不變，但與自動微分斷開',
    details:
      '包裝 `tensor.detach()`。形狀、資料型別、裝置與數值都不變，且共用記憶體，但梯度不會從這裡往回傳。' +
      '適用於由模型算出的目標值（目標網路、損失中的 stop-gradient），或在繪圖 / 儲存張量之前使用。',
  },
  Clone: {
    description: '把張量複製到新的記憶體，保留梯度',
    details:
      '包裝 `tensor.clone(memory_format=torch.contiguous_format)`。複本的形狀、資料型別、裝置與數值都相同，但有自己的記憶體，改動其中一個不會影響另一個，' +
      '梯度也仍會傳回輸入。適合接在 Expand、Slice 或 Transpose 這類視圖之後，下一步需要獨立且連續的張量時使用。',
  },
  ToDevice: {
    description: '把張量移到 CPU 或 GPU',
    details:
      '包裝 `tensor.to(device)`。`auto` 表示本次執行所用的裝置（圖的裝置設定）；`cpu`、`cuda` 或 `mps` 則固定指定。' +
      '若選了這台機器沒有的裝置，會直接報錯並列出可用的裝置，而不是默默退回 CPU。數值、形狀與梯度都會一併保留。',
    params: {
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
    },
  },
  Unique: {
    description: '張量中不重複的值（已排序）與各自的次數',
    details:
      '包裝 `torch.unique(tensor, sorted=True, return_inverse=True, return_counts=True)`，作用在攤平後的張量上。' +
      '`values` 是排序好的一維張量；`counts[i]` 是 `values[i]` 出現的次數；`inverse` 與輸入同形狀，' +
      '記錄每個元素在 `values` 中的位置，所以 `values[inverse]` 可以還原輸入。不可微分。',
  },
  NonZero: {
    description: '非零（或為 True）元素的位置',
    details:
      '包裝 `torch.nonzero(tensor)`。形狀規則：輸出是形狀為 (count, ndim) 的 int64 張量，每個非零元素一列座標，' +
      '依列優先順序排列；沒有非零元素時是 (0, ndim)，純量則是 (1, 0) 或 (0, 0)。把 Compare 的結果接進來，就能找出條件成立的位置。不可微分。',
  },
  Bincount: {
    description: '計算每個整數 0、1、2…出現的次數',
    details:
      '包裝 `torch.bincount(tensor, minlength=minlength)`。輸入是非負整數的一維張量；輸出是一維張量，' +
      '長度為 `max(max(input) + 1, minlength)`，第 i 項是值 i 出現的次數。把 `minlength` 設成類別數，' +
      '從未出現的類別也會得到 0。常見用法：統計標籤張量中各類別的數量。',
    params: {
      minlength: '輸出的最短長度（例如類別數）',
    },
  },
  Add: {
    description: '兩個張量逐元素相加，支援廣播',
    params: {
      alpha: 'tensor_b 的倍數：a + alpha * b',
    },
  },
  Multiply: {
    description: '兩個張量逐元素相乘，支援廣播',
  },
  MaskedFill: {
    description: '把遮罩標記的位置換成常數，預設 $-\\infty$',
    details:
      '放在 Softmax 之前：因為 $e^{-\\infty} = 0$，被擋住的位置會拿到恰好 0 的機率，其餘位置重新正規化後加總仍為 1。' +
      '改在 softmax 之後才歸零，該列就不再加總為 1。每一列至少要留一個位置不遮：整列都是 $-\\infty$ 時，' +
      'softmax 會得到 NaN。輸入張量必須是浮點數。',
    params: {
      value: '填入被遮住位置的值。-inf 是注意力的標準做法（softmax 之後變成 0）；zero 與 custom 用於非注意力的遮罩，不會得到正確的注意力權重。',
      custom_value: '當 value 選 custom 時實際填入的數值。',
    },
  },
  MatMul: {
    description: '兩個張量的批次矩陣乘法',
    details: '行為同 torch.matmul：最後兩維做矩陣相乘，前面的維度會以批次方式廣播。兩個一維輸入則得到內積。',
  },
  Dot: {
    description: '兩個向量的內積（點積）',
    details: '包裝 torch.dot：兩個長度相同的一維張量得到零維張量 $\\sum_i a_i b_i$。矩陣或批次請用 MatMul。',
  },
  Outer: {
    description: '兩個向量的外積：每個 a_i 乘上每個 b_j',
    details: '包裝 torch.outer：長度 N 與長度 M 的一維張量得到 N x M 矩陣，第 [i, j] 項為 $a_i b_j$。',
  },
  Cross: {
    description: '沿某個維度計算三維向量的叉積',
    details: '包裝 torch.linalg.cross：兩個輸入在指定維度的大小都必須是 3，而且維度數必須相同；其他維度會廣播（大小為 1 的會延伸）。結果同時垂直於兩個輸入。',
    params: {
      dim: '存放向量、大小為 3 的維度',
    },
  },
  Kron: {
    description: '克羅內克積：由 a_ij 乘上 b 組成的區塊矩陣',
    details: '包裝 torch.kron：形狀 (m, n) 與 (p, q) 的矩陣得到 (m*p, n*q)，第 [i, j] 個區塊是 $a_{ij} B$。維度數不同時會在前面補 1。',
  },
  Einsum: {
    description: '對一到四個張量做愛因斯坦求和',
    details: '包裝 torch.einsum。equation 用字母標示每個輸入的維度，依連接埠的順序（tensor_a、tensor_b……），每個已連接的輸入各一組，以逗號分隔；' +
      '`->` 之後的字母是輸出的維度，沒出現在輸出的字母會被加總。`ij,jk->ik` 是矩陣乘法，`bij->bji` 是轉置，`ii->` 是跡，`i,j->ij` 是外積，`...ij,...jk->...ik` 是批次乘法。',
    params: {
      equation: '下標式，例如 ij,jk->ik（每個已連接的輸入一組）',
    },
  },
  Tensordot: {
    description: '對兩個張量指定的維度做乘積加總',
    details: '包裝 torch.tensordot。dims = N 時，a 的最後 N 維與 b 的前 N 維縮併，結果為 a 剩下的維度接上 b 剩下的維度。' +
      '設定 dims_a 與 dims_b（長度相同的清單）時改為縮併指定的維度，每一對大小必須相同，或其中一個為 1。兩個矩陣取 dims = 1 就是矩陣乘法。',
    params: {
      dims: 'a 的最後幾維與 b 的前幾維相接（設定 dims_a 時忽略）',
      dims_a: '要縮併的 a 的維度，例如 1,2',
      dims_b: '要縮併的 b 的維度，數量同 dims_a，例如 0,1',
    },
  },
  Norm: {
    description: '向量的長度或矩陣的大小',
    details: '向量模式包裝 torch.linalg.vector_norm，矩陣模式包裝 torch.linalg.matrix_norm。向量範數會移除 dim 指定的維度（keepdim 時保留為大小 1），dim 留空表示所有元素。' +
      '矩陣範數縮減最後兩維，或 dim 指定的兩維。fro 與 nuc 只用於矩陣，0（非零元素個數）只用於向量。全為零的向量其 2-範數的梯度是 0，不會是 NaN。',
    params: {
      kind: 'vector：對 dim 上的元素取範數；matrix：對二維切片取範數',
      ord: '範數的階數（custom 時使用 custom_ord）',
      custom_ord: 'ord 選 custom 時，向量 p-範數的 p',
      dim: '要縮減的維度（逗號分隔）；留空則為全部（向量）或最後兩維（矩陣）',
      keepdim: '是否把縮減的維度保留為大小 1',
    },
  },
  Trace: {
    description: '矩陣（或批次）主對角線的總和',
    details: '對最後兩維的對角線求和，等同 `torch.diagonal(x, dim1=-2, dim2=-1).sum(-1)`：(..., m, n) 得到 (...)。單一二維矩陣時結果同 torch.trace，而 torch.trace 本身不支援批次。整數輸入得到精確的整數總和。',
  },
  Diagonal: {
    description: '取出矩陣的對角線，或由向量建立對角矩陣',
    details: 'extract 模式包裝 `torch.diagonal(x, offset, dim1=-2, dim2=-1)`：(..., m, n) 得到 (..., k)，取主對角線往上 offset 條（負值往下）的對角線。' +
      'build 模式包裝 torch.diag_embed：(..., k) 得到 (..., k + |offset|, k + |offset|)，向量放在該對角線上，其餘為零。',
    params: {
      mode: 'extract：讀取矩陣的對角線；build：把向量放到對角線上',
      offset: '哪一條對角線：0 為主對角線，正值在上方，負值在下方',
    },
  },
  Inverse: {
    description: '方陣（或批次）的反矩陣或偽逆矩陣',
    details: 'inverse 模式包裝 torch.linalg.inv：輸入為 (..., n, n) 且必須可逆，奇異矩陣會停止執行並顯示說明。' +
      'pseudo 模式包裝 torch.linalg.pinv：任意 (..., m, n) 得到 (..., n, m)，奇異矩陣也可以。要解 A x = B 請改用 Solve，比乘上反矩陣更快也更精確。',
    params: {
      mode: 'inverse：可逆方陣的反矩陣；pseudo：Moore-Penrose 偽逆矩陣',
    },
  },
  Determinant: {
    description: '方陣（或批次）的行列式，可改取對數',
    details: '包裝 torch.linalg.det，輸入 (..., n, n)，輸出形狀為 (...)。開啟 log 時改用 torch.linalg.slogdet，' +
      '在 tensor 輸出 $\\log|\\det A|$，在行列式本身會溢位或下溢時仍保持有限。sign 一律由 slogdet 計算：實數矩陣為 -1、0 或 1，' +
      'det 下溢成 0 時仍然正確；複數矩陣為 $\\det A / |\\det A|$（長度為 1 的複數，或 0）。',
    params: {
      log: '改輸出 log|det|（以 slogdet 計算）而非 det',
    },
  },
  MatrixRank: {
    description: '矩陣中線性獨立的列數或欄數',
    details: '包裝 torch.linalg.matrix_rank，輸入 (..., m, n)，得到整數張量 (...)。秩是大於容許值的奇異值個數；' +
      'atol 與 rtol 都留 0 時使用 torch 的預設值（機器精度乘最大奇異值再乘 max(m, n)）。不可微分。輸入在 MPS 上時改在 CPU 計算。',
    params: {
      atol: '奇異值的絕對容許值（0 = torch 預設）',
      rtol: '相對於最大奇異值的容許值（0 = torch 預設）',
      hermitian: '輸入是對稱矩陣（較快，改用特徵值）',
    },
  },
  Solve: {
    description: '解線性方程組 A x = B，求 x',
    details: 'exact 模式包裝 torch.linalg.solve：A 為可逆的 (..., n, n)，B 為 (..., n, k) 或 (..., n)，x 的形狀同 B，批次維度會廣播；A 奇異時停止執行並顯示說明。' +
      'B 是一維，或形狀等於 A 去掉最後一維時，視為（一批）向量，規則與 torch 相同。' +
      'least_squares 模式以 SVD 為基礎的 gelsd 驅動程式包裝 torch.linalg.lstsq：A 為 (..., m, n)，B 為 (..., m, k) 或 (..., m)，x 為 (..., n, k)，' +
      '使 $\\|Ax - B\\|$ 最小，也適用於過定、欠定與秩不足的方程組。在 GPU 上，最小平方這一步改在 CPU 計算，因為 GPU 的驅動程式要求 A 滿秩。',
    params: {
      mode: 'exact：可逆方陣 A；least_squares：任意 A，使殘差最小',
    },
  },
  SVD: {
    description: '奇異值分解 A = U diag(S) Vh',
    details: '包裝 torch.linalg.svd，輸入 (..., m, n)，k = min(m, n)。精簡形式（full_matrices 關閉）：U (..., m, k)、S (..., k) 由大到小、Vh (..., k, n)。' +
      '完整形式：U (..., m, m)、Vh (..., n, n)。每個奇異向量只確定到正負號，比較時請比較重建結果而非各因子。輸入在 MPS 上時改在 CPU 計算。',
    params: {
      full_matrices: '回傳方形的 U 與 Vh，而非精簡形式',
    },
  },
  QR: {
    description: 'QR 分解 A = Q R，R 為上三角',
    details: '包裝 torch.linalg.qr，輸入 (..., m, n)，k = min(m, n)。reduced：Q (..., m, k)、R (..., k, n)；complete：Q (..., m, m)、R (..., m, n)。' +
      'Q 的各欄只確定到正負號。m > n 時 complete 模式沒有梯度。輸入在 MPS 上時改在 CPU 計算。',
    params: {
      mode: 'reduced：精簡的 Q；complete：方形的 Q',
    },
  },
  Cholesky: {
    description: 'Cholesky 分解因子 L，A = L L^H',
    details: '包裝 torch.linalg.cholesky，輸入為對稱（複數時為 Hermitian）矩陣 (..., n, n)，輸出同形狀的下三角矩陣，A = L L^H' +
      '（開啟 upper 時為上三角，A = U^H U）。L^H 是共軛轉置，實數矩陣就是 L^T。只讀取 A 中與因子相同的那個三角：預設讀下三角，開啟 upper 時讀上三角。' +
      '矩陣不是正定時會停止執行並顯示說明。輸入在 MPS 上時改在 CPU 計算。',
    params: {
      upper: '改回傳上三角因子 U 而非 L',
    },
  },
  Eigh: {
    description: '對稱矩陣的特徵值與特徵向量',
    details: '包裝 torch.linalg.eigh，輸入為對稱（Hermitian）矩陣 (..., n, n)：特徵值 (..., n) 由小到大，特徵向量 (..., n, n) 每一欄是一個特徵向量，' +
      '因此 A = V diag(w) V^H（V^H 是共軛轉置，實數矩陣就是 V^T）。只讀取 uplo 指定的三角。特徵向量只確定到正負號，複數輸入則只確定到一個複數相位。輸入在 MPS 上時改在 CPU 計算。',
    params: {
      uplo: '讀取輸入的哪個三角：L（下）或 U（上）',
    },
  },
  Cdist: {
    description: '兩組向量之間逐列的距離矩陣',
    details: '包裝 torch.cdist：x1 (..., P, D) 與 x2 (..., R, D) 得到 (..., P, R)，第 [i, j] 項為 p-範數距離 $\\|x1_i - x2_j\\|_p$。批次維度會廣播。p = 2 為歐氏距離，1 為曼哈頓距離。',
    params: {
      p: 'p-範數距離的階數（2 = 歐氏距離，1 = 曼哈頓距離）',
    },
  },
  PairwiseDistance: {
    description: '兩個張量中對應向量的 p-範數距離',
    details: '包裝 torch.nn.functional.pairwise_distance：沿最後一維計算 $\\|a_i - b_i + \\epsilon\\|_p$，並移除該維度（keepdim 時保留為大小 1）；其他維度會廣播。' +
      '要算一組每一列到另一組每一列的距離請用 Cdist。',
    params: {
      p: '範數的階數（2 = 歐氏距離，1 = 曼哈頓距離）',
      eps: '加到差值上的小數，避免範數為零',
      keepdim: '是否把向量維度保留為大小 1',
    },
  },
  PairedCosineSimilarity: {
    description: '兩個張量中對應向量的餘弦相似度',
    details: '包裝 torch.nn.functional.cosine_similarity：沿 dim 比較 a[i] 與 b[i]，$\\frac{a \\cdot b}{\\max(\\|a\\|, \\epsilon) \\max(\\|b\\|, \\epsilon)}$，並移除該維度；' +
      '其他維度會廣播，dim 以廣播後的形狀計算。float16 與 bfloat16 輸入改以 float32 計算再轉回。' +
      '要讓每個查詢對每個鍵計算相似度（檢索、top-k）請改用 LLM 類別的 CosineSimilarity 節點。',
    params: {
      dim: '存放每個向量的維度',
      eps: '每個向量範數的下限，須大於 0，讓零向量得到 0 而不是 NaN',
    },
  },
  LpNormalize: {
    description: '沿某個維度把向量縮放成單位長度',
    details: '包裝 torch.nn.functional.normalize：沿 dim 計算 $x / \\max(\\|x\\|_p, \\epsilon)$，形狀不變。p = 2 得到單位長度的列，常用於餘弦相似度之前。' +
      'float16 與 bfloat16 輸入改以 float32 計算再轉回，因為 eps 在 float16 會變成 0；eps 須大於 0。資料集的 Normalize 節點是另一種工具：它在表格資料上計算統計量（zscore、minmax 或 unit_norm），並輸出統計量給另一個分割重複使用。',
    params: {
      p: '範數的階數（2 = 歐氏長度）',
      dim: '存放每個向量的維度',
      eps: '範數的下限，須大於 0，讓全為零的向量維持為零而不是 NaN',
    },
  },
  Interpolate: {
    description: '把空間維度縮放到指定大小或倍率',
    details: '包裝 torch.nn.functional.interpolate。輸入為 (N, C, L)、(N, C, H, W) 或 (N, C, D, H, W)，只縮放前兩維之後的維度。' +
      'size（每個空間維度一個整數，或一個整數套用全部）與 scale_factor 擇一。linear、bilinear、bicubic、trilinear 分別需要 3、4、4、5 維輸入；' +
      'align_corners 只對這些模式有效。Upsample 是擴散模型用的固定倍率版本。',
    params: {
      size: '輸出的空間大小，例如 64,64（留空則用 scale_factor）',
      scale_factor: '每個空間維度的倍率（size 留空時使用）',
      mode: '重新取樣的方法',
      align_corners: '讓輸入與輸出的角落像素對齊（僅線性類模式）',
    },
  },
  FFT: {
    description: '沿一個維度做離散傅立葉轉換',
    details: '包裝 torch.fft.fft、ifft、rfft 或 irfft，沿 dim 計算。複數值分在不同埠：輸入為 tensor（實部）加上選用的 imag 埠，' +
      '輸出為 real、imag 與 magnitude（絕對值），全部是實數張量。n 個實數取樣做 rfft 得到 n // 2 + 1 個頻率；irfft 把它們轉回 n 個實數取樣（n 留空則為 2 * (m - 1)）。' +
      'n 會先把輸入補零或截斷。norm：backward 在反轉換乘 1/n，ortho 兩個方向都乘 1/sqrt(n)，forward 在正轉換乘 1/n。',
    params: {
      op: 'fft / ifft：複數到複數；rfft：實數到半頻譜；irfft：半頻譜到實數',
      dim: '要轉換的維度',
      n: '訊號長度：把輸入補零或截斷到 n（留空 = 不變；irfft 時為輸出長度）',
      norm: '1/n 的縮放放在哪個方向',
    },
  },
  Mean: {
    description: '沿一或多個維度取平均',
    params: {
      dim: '要縮減的維度（逗號分隔整數）；留空則對所有元素取平均',
      keepdim: '是否保留被縮減的維度',
    },
  },
  Softmax: {
    description: '沿指定維度把分數轉成加總為 1 的機率',
    details: '$\\text{softmax}(x_i) = \\frac{e^{x_i}}{\\sum_j e^{x_j}}$，計算時會先減去最大值，避免數值過大而溢位。' +
      '某個切片的分數全是 $-\\infty$（整列被遮住）時沒有最大值可減，結果會是 NaN。',
    params: {
      dim: '要套用 Softmax 的維度',
    },
  },
  Split: {
    description: '沿指定維度把張量切成數個區塊',
    details: '切法同 torch.chunk，維度長度無法整除時最後一塊會比較小，也可能切出的區塊比輸出連接埠還少。',
    params: {
      chunks: '要切分的區塊數',
      dim: '要切分的維度',
    },
  },
  Stack: {
    description: '沿新的維度把兩個張量疊起來',
    details: '兩個張量的形狀必須相同。',
    params: {
      dim: '要堆疊的維度',
    },
  },
  TensorCreate: {
    description: '依指定形狀建立張量：零、一、隨機值或常數',
    details: 'arange 只會用到 shape 的第一個數字，輸出一維浮點張量。',
    params: {
      shape: '張量形狀（逗號分隔整數）',
      fill: '填充方法',
      value: '填充值（僅 full 模式）',
      requires_grad: '張量是否需要梯度',
    },
  },
  Argmax: {
    description: '沿指定維度取最大值的索引',
    params: {
      dim: '沿哪一維取 argmax。分割輸出 (N,C,H,W) 取類別用 dim=1。',
      keepdim: '是否保留被取的那一維（長度變 1）。',
    },
    inputs: {
      tensor: '輸入張量（通常是 logits）。',
    },
    outputs: {
      tensor: 'argmax 後的索引張量（少掉被取的那一維）。',
    },
  },
  Subtract: {
    description: '兩個張量逐元素相減，支援廣播',
    details: '包裝 torch.sub(a, b, alpha=alpha)：計算 a - alpha * b。兩個形狀依 torch 規則廣播，輸出為廣播後的形狀。',
    params: {
      alpha: 'tensor_b 的倍數：a - alpha * b',
    },
    inputs: {
      tensor_a: '第一個張量',
      tensor_b: '第二個張量',
    },
    outputs: {
      tensor: 'a - alpha * b 的結果',
    },
  },
  Divide: {
    description: '兩個張量逐元素相除 a / b，支援廣播',
    details: '包裝 torch.div(a, b, rounding_mode=...)。rounding_mode 為 none 時是真除法，結果一定是浮點數，兩個整數張量也一樣（7 / 2 = 3.5）。floor 向下取整（同 Python 的 //），trunc 向零取整，兩者對整數輸入維持整數型別。形狀依 torch 規則廣播。floor 或 trunc 模式下，整數除以零會報錯；dtype 的最小整數除以 -1 也會報錯，因為商超出範圍。',
    params: {
      rounding_mode: 'none：真除法；floor：向下取整（//）；trunc：向零取整',
    },
    inputs: {
      tensor_a: '第一個張量',
      tensor_b: '第二個張量',
    },
    outputs: {
      tensor: 'a / b 的結果',
    },
  },
  Power: {
    description: '把每個元素取次方',
    details: '包裝 torch.pow(tensor, exponent)。有接 exponent 輸入時用它（張量，須能與底數廣播，逐元素計算）；沒接時用 exponent 參數，所有元素同一個指數。輸出為廣播後的形狀。整數底數配上小數或負數指數時改以 float32 計算，因為 torch 不接受整數的負整數次方。',
    params: {
      exponent: '沒有接 exponent 輸入時使用的指數',
    },
    inputs: {
      tensor: '底數張量',
      exponent: '指數張量（選用；接上後取代 exponent 參數）',
    },
    outputs: {
      tensor: 'tensor 的 exponent 次方',
    },
  },
  Maximum: {
    description: '兩個張量逐元素取較大者',
    details: '包裝 torch.maximum(a, b)：每個位置取兩個輸入中較大的值（有 NaN 時結果為 NaN）。形狀依 torch 規則廣播。要找單一張量內的最大值請用 Max 縮減節點。',
    inputs: {
      tensor_a: '第一個張量',
      tensor_b: '第二個張量',
    },
    outputs: {
      tensor: '逐元素最大值',
    },
  },
  Minimum: {
    description: '兩個張量逐元素取較小者',
    details: '包裝 torch.minimum(a, b)：每個位置取兩個輸入中較小的值（有 NaN 時結果為 NaN）。形狀依 torch 規則廣播。',
    inputs: {
      tensor_a: '第一個張量',
      tensor_b: '第二個張量',
    },
    outputs: {
      tensor: '逐元素最小值',
    },
  },
  Remainder: {
    description: 'a 除以 b 的逐元素餘數（同 Python 的 %）',
    details: '包裝 torch.remainder(a, b)：結果的正負號跟 b 相同，與 Python 的 % 一致（要 C 語言式的正負號，請在 PythonScript 節點用 torch.fmod）。形狀依 torch 規則廣播。整數輸入得到整數結果；整數除以零會報錯。',
    inputs: {
      tensor_a: '第一個張量',
      tensor_b: '第二個張量',
    },
    outputs: {
      tensor: 'a mod b',
    },
  },
  MathFunction: {
    description: '逐元素套用 sqrt、exp、log、sin 等函數',
    details: '呼叫 op 指定的 torch 函式（torch.sqrt、torch.exp、torch.log、torch.sin、torch.erf……）逐元素計算，輸出形狀與輸入相同。abs、neg、sign、square、floor、ceil、round 維持整數型別；其餘函數會把整數與布林輸入轉成 float32。超出定義域時依 torch 行為：負數的 sqrt 與 log 得到 NaN，log(0) 得到 -inf。',
    params: {
      op: '要逐元素套用的函數',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '每個元素套用 op 後的結果',
    },
  },
  Sqrt: {
    description: '每個元素的平方根',
    details: '包裝 torch.sqrt：輸出形狀與輸入相同；整數輸入轉成 float32，負數元素得到 NaN。',
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '每個元素的平方根',
    },
  },
  Exp: {
    description: 'e 的每個元素次方',
    details: '包裝 torch.exp：輸出形狀與輸入相同；整數輸入轉成 float32。float32 下輸入超過約 88 會溢位成 inf。',
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '每個元素的 exp',
    },
  },
  Log: {
    description: '每個元素的自然對數',
    details: '包裝 torch.log（以 e 為底）：輸出形狀與輸入相同；整數輸入轉成 float32。log(0) 為 -inf，負數元素得到 NaN。log2、log10、log1p 在 MathFunction 節點裡。',
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '每個元素的 log',
    },
  },
  Abs: {
    description: '每個元素的絕對值',
    details: '包裝 torch.abs：輸出形狀與輸入相同。整數維持整數，浮點數維持原型別；布林轉成 float32，複數則得到實數的大小（complex64 變成 float32，|3+4j| = 5）。',
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '每個元素的 abs',
    },
  },
  Clamp: {
    description: '把每個元素限制在 [min, max] 範圍內',
    details: '包裝 torch.clamp(tensor, min, max)。上下界都可以不設：關掉 use_min 或 use_max 就不限制那一側（只開 use_min 且 min=0 就像 ReLU）。輸出形狀與輸入相同。浮點張量維持原型別；整數或布林張量在上下界都是整數時輸出 int64，有小數的上下界則輸出 float32。min 大於 max 時所有元素都會變成 max，與 torch 相同。',
    params: {
      use_min: '套用下界',
      min: '下界',
      use_max: '套用上界',
      max: '上界',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '限制範圍後的張量',
    },
  },
  Sum: {
    description: '沿一或多個維度加總張量',
    details: '包裝 torch.sum(tensor, dim, keepdim)。指定的維度會被移除（keepdim 時保留成長度 1）；dim 留空則把所有元素加總成純量。布林與整數輸入加總為 int64，與 torch 相同。',
    params: {
      dim: '要縮減的維度（逗號分隔整數，例如 \'-1\' 或 \'2,3\'）；留空則加總所有元素',
      keepdim: '是否保留被縮減的維度',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '加總後的張量',
    },
  },
  Prod: {
    description: '沿一或多個維度把元素連乘',
    details: '包裝 torch.prod(tensor, dim, keepdim)，指定多個維度時逐一縮減。dim 留空則把所有元素連乘成純量。布林與整數輸入得到 int64，與 torch 相同。',
    params: {
      dim: '要縮減的維度（逗號分隔整數，例如 \'-1\' 或 \'2,3\'）；留空則連乘所有元素',
      keepdim: '是否保留被縮減的維度',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '乘積張量',
    },
  },
  Any: {
    description: '沿指定維度只要有一個元素為真（非零）就是 True',
    details: '包裝 torch.any(tensor, dim, keepdim)。接受任何型別（非零視為真），輸出一定是布林張量。dim 留空則檢查所有元素。',
    params: {
      dim: '要縮減的維度（逗號分隔整數，例如 \'-1\' 或 \'2,3\'）；留空則檢查所有元素',
      keepdim: '是否保留被縮減的維度',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '布林張量',
    },
  },
  All: {
    description: '沿指定維度所有元素都為真（非零）才是 True',
    details: '包裝 torch.all(tensor, dim, keepdim)。接受任何型別（非零視為真），輸出一定是布林張量。dim 留空則檢查所有元素。',
    params: {
      dim: '要縮減的維度（逗號分隔整數，例如 \'-1\' 或 \'2,3\'）；留空則檢查所有元素',
      keepdim: '是否保留被縮減的維度',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '布林張量',
    },
  },
  LogSumExp: {
    description: '沿維度算 log(sum(exp(x)))，不溢位',
    details: '包裝 torch.logsumexp(tensor, dim, keepdim)，會先減去最大值，大數值輸入也不會溢位。整數與布林輸入轉成 float32。dim 留空則縮減所有元素。',
    params: {
      dim: '要縮減的維度（逗號分隔整數，例如 \'-1\' 或 \'2,3\'）；留空則縮減所有元素',
      keepdim: '是否保留被縮減的維度',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '縮減後的張量',
    },
  },
  Max: {
    description: '沿指定維度取最大值，以及它的位置',
    details: '只指定一個 dim 時包裝 torch.max(tensor, dim, keepdim)，兩個輸出連接埠都有值：tensor 是最大值，indices 是它們在該維度上的索引（與 Argmax 相同）。指定多個 dim 時包裝 torch.amax，indices 為空（None）。dim 留空則對所有元素取最大值，indices 是攤平後的索引。布林與整數輸入維持原型別。兩個張量逐元素比較請用 Maximum。',
    params: {
      dim: '要縮減的維度（逗號分隔整數，例如 \'-1\' 或 \'2,3\'）；留空則對所有元素取最大值',
      keepdim: '是否保留被縮減的維度',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '最大值',
      indices: '最大值的索引（指定多個 dim 時為 None）',
    },
  },
  Min: {
    description: '沿指定維度取最小值，以及它的位置',
    details: '只指定一個 dim 時包裝 torch.min(tensor, dim, keepdim)，兩個輸出連接埠都有值：tensor 是最小值，indices 是它們在該維度上的索引（與 Argmin 相同）。指定多個 dim 時包裝 torch.amin，indices 為空（None）。dim 留空則對所有元素取最小值，indices 是攤平後的索引。布林與整數輸入維持原型別。兩個張量逐元素比較請用 Minimum。',
    params: {
      dim: '要縮減的維度（逗號分隔整數，例如 \'-1\' 或 \'2,3\'）；留空則對所有元素取最小值',
      keepdim: '是否保留被縮減的維度',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '最小值',
      indices: '最小值的索引（指定多個 dim 時為 None）',
    },
  },
  Std: {
    description: '沿一或多個維度計算標準差',
    details: '包裝 torch.std(tensor, dim, correction, keepdim)。離均差平方和除以 N - correction：correction 為 1（預設）是以 N - 1 為分母的樣本標準差（不偏變異數的平方根，本身仍略有偏差），0 是母體標準差（TensorStats 報的是母體）。指定的維度會被移除（keepdim 時保留成長度 1）；dim 留空則縮減所有元素。整數與布林輸入轉成 float32。每個切片的元素數不到 correction + 1 時直接報錯，而不是回傳 NaN。',
    params: {
      dim: '要縮減的維度（逗號分隔整數，例如 \'-1\' 或 \'2,3\'）；留空則縮減所有元素',
      keepdim: '是否保留被縮減的維度',
      correction: '除以 N - correction：1 為樣本（N - 1），0 為母體',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '標準差',
    },
  },
  Var: {
    description: '沿一或多個維度計算變異數',
    details: '包裝 torch.var(tensor, dim, correction, keepdim)。離均差平方和除以 N - correction：correction 為 1（預設）是不偏的樣本變異數，0 是母體變異數（TensorStats 報的是母體）。指定的維度會被移除（keepdim 時保留成長度 1）；dim 留空則縮減所有元素。整數與布林輸入轉成 float32。每個切片的元素數不到 correction + 1 時直接報錯，而不是回傳 NaN。',
    params: {
      dim: '要縮減的維度（逗號分隔整數，例如 \'-1\' 或 \'2,3\'）；留空則縮減所有元素',
      keepdim: '是否保留被縮減的維度',
      correction: '除以 N - correction：1 為不偏（樣本），0 為母體',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '變異數',
    },
  },
  CumSum: {
    description: '沿指定維度做累加',
    details: '包裝 torch.cumsum(tensor, dim)：第 i 個元素是該維度上第 0 到第 i 個元素的總和。輸出形狀與輸入相同。布林與整數輸入得到 int64，與 torch 相同。',
    params: {
      dim: '沿哪一維累積',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '累加結果，形狀與輸入相同',
    },
  },
  CumProd: {
    description: '沿指定維度做累乘',
    details: '包裝 torch.cumprod(tensor, dim)：第 i 個元素是該維度上第 0 到第 i 個元素的乘積。輸出形狀與輸入相同。布林與整數輸入得到 int64，與 torch 相同。',
    params: {
      dim: '沿哪一維累積',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '累乘結果，形狀與輸入相同',
    },
  },
  Argmin: {
    description: '沿指定維度取最小值的索引',
    details:
      '包裝 `torch.argmin(tensor, dim, keepdim)`。輸出是 int64 張量，記錄沿 `dim` 的位置；最小值出現不只一次時，回傳第一個位置。' +
      '該維會從形狀中移除，開啟 keepdim 時保留為長度 1。不可微分。要同時取得數值請用 Min。',
    params: {
      dim: '沿哪一維取 argmin（-1 = 最後一維）。要從 logits 取預測類別請用 Argmax：Argmin 取的是分數最低的類別。',
      keepdim: '是否保留被取的那一維（長度變 1）。',
    },
    inputs: {
      tensor: '輸入張量。',
    },
    outputs: {
      tensor: 'int64 的 argmin 索引；被取的那一維會移除（開啟 keepdim 時保留為長度 1）。',
    },
  },
  Compare: {
    description: '逐元素比較（==、>、<……），得到布林遮罩',
    details: '包裝 torch.eq、torch.ne、torch.gt、torch.ge、torch.lt 或 torch.le。有接 tensor_b 時以它為右側（形狀依 torch 規則廣播），否則用 value 參數這一個數字；與整數張量比較時會精確比較（單用 torch 會把大整數捨入成 float32）。輸出一定是廣播後形狀的布林張量，可接到 Where、MaskedFill 或 Any/All。不可微分。',
    params: {
      op: 'eq ==、ne !=、gt >、ge >=、lt <、le <=',
      value: '沒有接 tensor_b 時使用的右側數值',
    },
    inputs: {
      tensor_a: '左側',
      tensor_b: '右側（選用；接上後取代 value 參數）',
    },
    outputs: {
      tensor: '布林遮罩',
    },
  },
  Where: {
    description: '條件為真處取 a，其餘取 b',
    details: '包裝 torch.where(condition, a, b)。condition、a、b 依 torch 規則一起廣播，輸出為廣播後的形狀，型別為 a 與 b 提升後的型別。非布林的 condition 以非零為真。梯度會流向 a 與 b。',
    inputs: {
      condition: '布林遮罩（非零為真）',
      tensor_a: '條件為真時取的值',
      tensor_b: '條件為假時取的值',
    },
    outputs: {
      tensor: '選出的值',
    },
  },
  LogicalOp: {
    description: '用 and、or、xor、not 組合布林遮罩',
    details: '包裝 torch.logical_and、torch.logical_or、torch.logical_xor 與 torch.logical_not。接受任何型別（非零為真），輸出一定是布林張量。兩個形狀依 torch 規則廣播；not 只用 tensor_a。',
    params: {
      op: 'and、or、xor（兩個輸入）或 not（只用 tensor_a）',
    },
    inputs: {
      tensor_a: '第一個遮罩',
      tensor_b: '第二個遮罩（not 不需要）',
    },
    outputs: {
      tensor: '布林遮罩',
    },
  },
  IsFinite: {
    description: '標出哪些元素是有限值、NaN 或無限大',
    details: '依 check 包裝 torch.isfinite、torch.isnan 或 torch.isinf，輸出與輸入同形狀的布林張量。整數與布林張量永遠是有限值。接上 Any 可以檢查損失是否變成 NaN。',
    params: {
      check: 'finite：不是 NaN 也不是 inf；nan：是 NaN；inf：是 +inf 或 -inf',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '布林遮罩',
    },
  },
  NanToNum: {
    description: '把 NaN 與無限大換成一般數字',
    details: '包裝 torch.nan_to_num(tensor, nan, posinf, neginf)。NaN 換成 nan；開啟對應開關時 +inf 與 -inf 換成 posinf 與 neginf，否則換成該型別的最大與最小有限值，與 torch 相同。替換值必須在該型別的範圍內（float16 最大只到 65504）。輸出形狀與型別與輸入相同；未被替換的元素梯度照常流動。',
    params: {
      nan: '取代 NaN 的值',
      use_posinf: '以 posinf 取代 +inf（關閉時用型別的最大值）',
      posinf: '取代 +inf 的值',
      use_neginf: '以 neginf 取代 -inf（關閉時用型別的最小值）',
      neginf: '取代 -inf 的值',
    },
    inputs: {
      tensor: '輸入張量',
    },
    outputs: {
      tensor: '沒有 NaN 與 inf 的張量',
    },
  },
  LogSoftmax: {
    description: '沿指定維度計算 softmax 機率的對數，數值穩定',
    details: '包裝 torch.nn.functional.log_softmax：$x_i - \\log \\sum_j e^{x_j}$，會先減去最大值避免溢位。比 Softmax 後接 Log 更精確，也是 NLLLoss 要的輸入。輸出形狀與輸入相同；整數輸入轉成 float32。',
    params: {
      dim: '要套用 LogSoftmax 的維度',
    },
    inputs: {
      tensor: '輸入張量（logits）',
    },
    outputs: {
      tensor: '對數機率',
    },
  },
  ScalarMultiply: {
    description: '把張量的每個元素乘上一個常數',
    params: {
      scalar: '和輸入張量每個元素相乘的常數。',
    },
  },
  TensorStats: {
    description: '張量的形狀、最小、最大、平均、總和與標準差',
    details: '每項統計各有輸出連接埠，report 也會印進執行記錄；張量本身原樣傳出，可直接插在任何連線上。std 是母體標準差（除以 N）。float32 與 float64 輸入維持原本型別，與同一條連線上的 Mean 節點結果相同；' +
      '整數、布林與半精度輸入改以 float64 計算。precision 只影響 report 文字。',
    params: {
      precision: 'report 文字的小數位數（純量埠不四捨五入）',
    },
    inputs: {
      tensor: '要統計的張量',
    },
    outputs: {
      tensor: '輸入張量，原樣傳出',
      shape: '形狀文字，例如 (1, 2, 48, 48)',
      numel: '元素個數',
      min: '最小元素',
      max: '最大元素',
      mean: '所有元素的平均',
      sum: '所有元素的總和',
      std: '母體標準差（除以 N）',
      report: '以上全部合成一段文字',
    },
  },

  // ── Utility ──
  Print: {
    description: '把值印到主控台，並原樣傳出',
    params: {
      label: '標籤前綴',
    },
  },
  PythonScript: {
    description: '在畫布上寫 Python，回傳以連接埠為鍵的字典',
    details:
      '腳本要定義 run(inputs, params)；回傳的不是字典時視為 out1。只能碰 collections、itertools、' +
      'json、math、numpy、re、statistics、torch，限制的是能匯入哪些函式庫，不是它們能做什麼：這是防護欄，不是沙箱，' +
      '程式碼以你的權限在 CodefyUI 行程內執行，只執行你信任的腳本。此節點不快取，每次都重新執行。' +
      '輸入張量與產生它的節點共用同一塊記憶體，所以原地修改（x += 1、x[0] = 0、x.add_(1)）會報錯；' +
      '請建立新張量（x = x + 1，或先 x = x.clone()）。',
    params: {
      code: '定義 run(inputs, params) 的 Python 原始碼。每次編輯都會依 Tier-0 政策檢查。',
      input_ports: '輸入連接埠 in1..inN 的數量（1..8）',
      output_ports: '輸出連接埠 out1..outN 的數量（1..8）',
      input_types: '每個輸入連接埠的資料型別，以逗號分隔。列得比連接埠少時，最後一項會沿用到其餘連接埠。',
      output_types: '每個輸出連接埠的資料型別，以逗號分隔。ANY 可接到任何地方；填入實際型別則可讓流程驗證器替你檢查連線。',
    },
  },
  Reshape: {
    description: '將張量重塑為指定形狀',
    params: {
      shape: '目標形狀，以逗號分隔的整數（例如 \'-1,784\'）',
    },
  },
  Concat: {
    description: '沿指定維度串接兩個張量',
    params: {
      dim: '串接的維度',
    },
  },
  Visualize: {
    description: '把資料畫成折線、直方圖、熱圖或影像',
    details:
      '圖由 matplotlib 繪製。line 遇到 K 不超過 12 的二維 [K, N] 輸入時，每一列畫成一條序列並附圖例（series 0 到 series K-1），' +
      '其他多維資料則和 histogram 一樣先攤平成一條曲線。heatmap 會把一維輸入摺成方形格子，' +
      'image 則把 (N, C, H, W) 或 (N, H, W) 批次排成網格。',
    params: {
      title: '圖表標題',
      plot_type: '要生成的圖表類型',
    },
    inputs: {
      data: '要視覺化的資料（張量、清單或 numpy 陣列）。畫 line 時，K ≤ 12 的 [K, N] 張量每一列各是一條序列。',
    },
  },

  Identity: {
    description: '原封不動地輸出輸入',
    details:
      '底層是 nn.Identity：輸出就是輸入，形狀與數值都不變。可當作佔位層，例如在 SequentialModel 中不改接線就關掉一個區塊。',
    params: {},
  },
  Flatten: {
    description: '從 start_dim 起把張量的維度攤平',
    details: '底層是 nn.Flatten，從 start_dim 到最後一維全部合併成一維。',
    params: {
      start_dim: '開始攤平的維度',
    },
  },
  Linear: {
    description: '全連接層：$y = xW^T + b$',
    details: '底層是 nn.Linear，也叫密集（dense）層。in_features 必須等於輸入張量的最後一維。',
    params: {
      in_features: '輸入特徵大小',
      out_features: '輸出特徵大小',
    },
  },
  SequentialModel: {
    description: '在架構編輯器裡組出網路',
    details:
      '在節點上點兩下可編輯層的連線圖。它是 DAG，除了直線堆疊，也支援分支與合併（Add、Concat、Multiply、Subtract、' +
      'Mean、Stack）；建出的模組可接到 Optimizer 與 TrainingLoop。',
    params: {
      layers: '層定義的 JSON 陣列',
    },
  },
  Embedding: {
    description: '把整數索引對應到可訓練權重矩陣 $W$ 的列',
    details:
      '底層是 nn.Embedding，即 $E[i] = W[i, :]$，這張表會跟著整張圖一起訓練。padding_idx 小於 0 ' +
      '代表不設填充列。要用 GloVe 這類預訓練詞向量請改用 LLM 分類下的 WordVector 節點。',
    params: {
      num_embeddings: '詞彙表大小',
      embedding_dim: '每個嵌入向量的維度',
      padding_idx: '填充 token 的索引（-1 表示無）',
    },
  },

  TextInput: {
    description: '輸入一段文字，輸出給任何 STRING 輸入連接埠',
    params: {
      value: '多行文字。可以拖曳文字方塊右下角調整大小。',
    },
  },
  DecisionBoundary: {
    description: '把訓練好的分類器 2D 決策區域上色，並疊上訓練點',
    details:
      'model 要接 Classifier 節點的輸出：節點會在涵蓋 x_train 的密集格點上呼叫 predict()，而且只支援 2D 特徵。' +
      'grid_steps 越大邊界越平滑也越慢；show_support_vectors 只在 model 是 SVM 時有效。',
    params: {
      grid_steps: '每軸鋪幾格（越大邊界越平滑、越慢）。',
      show_support_vectors: '標出支援向量（只有 SVM 的 model 帶這個資訊；其他分類器會自動忽略）。',
      title: '圖標題。',
    },
    inputs: {
      model: 'Classifier 節點輸出的模型（訓練好的分類器）。',
      x_train: '訓練特徵 [N, 2]（決定繪圖範圍、疊點；只支援 2D）。',
      y_train: '訓練標籤（長度 N，給疊點上色）。',
    },
    outputs: {
      image: 'base64 編碼的 PNG 決策邊界圖。',
    },
  },
  ScatterPlot2D: {
    description: '把 (N, 2) 的點畫成散點圖，依標籤上色',
    details: '沒有接 labels 時，所有點都畫成同一個顏色。',
    params: {
      title: '圖標題。',
    },
    inputs: {
      points: '2D 點，形狀 [N, 2]。',
      labels: '每點的類別標籤（長度 N）；沒接就全部畫成同一色。',
    },
    outputs: {
      image: 'base64 編碼的 PNG 散點圖。',
    },
  },

  // ── LLM ──
  Tokenizer: {
    description: '把文字切成 token，並輸出 ids 與字元位移',
    details:
      '不同家族用不同演算法：BPE（GPT）、WordPiece（BERT）、SentencePiece（Llama、T5），' +
      '同一段文字會被切成不同的樣子。cl100k_base、o200k_base、p50k_base 與 gpt2 來自 tiktoken，' +
      'BPE 表第一次載入後留在本機；其餘三個從 HuggingFace 下載 tokenizer.json。',
    params: {
      family: 'Tokenizer 家族。tiktoken 可完全離線使用 cl100k/o200k/p50k/gpt2；其餘會在第一次使用時從 HuggingFace 下載 tokenizer.json。',
      text: '要切分的文字。當沒有 `text` 輸入連線時使用此欄位。',
      show_special_tokens: '是否輸出 tokenizer 的特殊 token（BOS/EOS/CLS/SEP/...）。',
    },
  },
  WordVector: {
    description: '為每個輸入單字查一條向量，並回報查到的字',
    details:
      '預訓練向量會把語意相近的字放在一起，所以 $king - man + woman \\approx queen$。demo-16d ' +
      '是離線隨附的 59 字手工詞彙表，類比精確成立；glove-50d 是 word-vectors 套件包裡的 40 萬字 GloVe 表，' +
      '只能近似；sentence-transformer 後端（sentence-embeddings 套件包）把每個字交給現代編碼器，' +
      '單字結果更雜亂。',
    params: {
      backend: '向量來源。灰掉的選項需要先到套件中心安裝對應的套件包；執行圖時絕不會自動下載。',
      words: '以空白或逗號分隔的單字列表。當沒有 `tokens` 輸入連線時使用此欄位。',
      normalize: '對每個向量做 L2 正規化。下游若要用點積計算餘弦相似度，請開啟此選項。',
      keep_oov: '對詞彙表外的字輸出零向量，而不是直接略過。只對表格型後端（demo-16d、glove-50d）有意義；句子模型會為每個字都算出向量。',
    },
  },
  EmbeddingScatter: {
    description: '把 [N, D] 嵌入張量投影成 [N, 2] 座標',
    details: 'PCA 取變異數最大的方向，線性、結果固定、快。t-SNE 保留原空間中的鄰近關係，群聚通常更緊，但每個種子的版面都不同。座標會縮放到 [-1, 1]。',
    params: {
      method: 'PCA：線性、決定性、快。t-SNE：非線性、保留局部鄰域結構。',
      perplexity: '只在 t-SNE 使用：局部親和模型的鄰域大小。',
      seed: '隨機種子（給 t-SNE）。同樣的種子會得到一樣的版面。',
    },
  },
  CosineSimilarity: {
    description: '每個 query 對 key 的相似度與 top-k',
    details:
      '輸入若已是單位向量，結果就是內積；否則會先正規化。top-k 是每個 query 各自取。exclude_self_words ' +
      '會把指定的標籤排除在 top-k 之外，做類比時才不會撈回輸入的那幾個字。',
    params: {
      top_k: '每個 query 要回傳的最相似 key 數量。',
      exclude_self_words:
        '要從 top-k 排除的標籤（以逗號分隔）。在類比示範中很有用：設成「king,man,woman」 可以讓 top-1 直接顯示 queen。',
    },
  },
  PositionalEncoding: {
    description: '把位置資訊加到嵌入上，並輸出位置編碼',
    details:
      'sinusoidal 就是 Vaswani et al. (2017) 的公式 $PE(pos, 2i) = \\sin(pos / ' +
      '10000^{2i/d})$，無狀態、結果固定；learnable 回傳的是種子決定的亂數樣式，不是訓練出來的。序列長度超過 ' +
      'max_len 會報錯。',
    params: {
      mode: 'sinusoidal = Vaswani 公式；learnable = 種子可控的隨機初始化。',
      max_len: '支援的最大序列長度。輸入超過此值會直接報錯。',
      seed: 'learnable 模式的隨機種子。sinusoidal 會忽略此值。',
      batch_first: '三維輸入時，設為 True 代表排列是 (batch, seq, D)，和 RNN 節點的預設相同。關閉時是 (seq, batch, D)，也就是 torch transformer 的預設，既有的圖都依這個排列建立。二維輸入不論設定都是 [seq, D]。',
    },
  },
  AttentionMask: {
    description: '布林遮罩 [seq, seq]，True 表示被擋',
    details:
      'causal 擋掉嚴格在未來的位置，也就是 GPT 式 decoder 的樣式；padding 擋掉 token 等於 pad_token ' +
      '的整欄。序列長度取自 tokens 清單，或 tensor 輸入的第 0 維，所以 tensor 必須是序列在前' +
      '（[seq] 或 [seq, d]）；批次在前的 [B, seq, d] 會得到 [B, B] 的遮罩，請先取出單一序列。下游的注意力節點以 ' +
      'scores.masked_fill(mask, -inf) 使用它。',
    params: {
      mode: 'causal：擋掉嚴格未來的位置（decoder 風格）。padding：擋掉值與 pad_token 相同的欄位。',
      pad_token: '視為填充的 token 字串，只在 padding 模式下使用。',
    },
  },
  AttentionHeatmap: {
    description: '原樣轉送注意力權重，或只取其中一個 head',
    details:
      '節點卡片會把權重畫成熱圖。接受 [seq, seq]、[H, seq, seq] 或 [B, H, seq, seq]；' +
      'head_index 為 -1 時保留所有 head 並排顯示，設為非負數則取出其中一個。labels 會原樣轉送，供座標軸標註。',
    params: {
      head_index: '若權重是 per-head 形式（[H,seq,seq] 或 [B,H,seq,seq]），可指定顯示哪一個 head。-1 代表保留全部 head 並排顯示。',
      colormap: '熱圖視覺化用的色階（僅前端使用，後端會忽略）。',
    },
  },
  CausalLMModel: {
    description: 'GPT 式純解碼器：下個 token logits',
    details:
      '跟其他模型一樣接到 Optimizer 與 TrainingLoop，損失函數用 LMCrossEntropyLoss。預設值會建出約 ' +
      '204M 參數的模型；把 d_model 與 n_layers 調小，筆電才訓練得動。改動任何結構參數都會丟棄已儲存的權重。',
    params: {
      vocab_size: '模型認得幾種不同的 token。必須與輸入的 tokenizer 一致，50257 是 GPT-2 的詞彙量，257 是 LMTokenizer 的位元組編碼。',
      d_model: '殘差流的寬度：每個 token 穿過整個網路時所攜帶的向量大小。必須能被 n_heads 整除。',
      n_layers: '堆疊幾層 Transformer 區塊。深度決定了模型能做幾步推理，成本隨層數線性增加。',
      n_heads: '每一層的寬度要切給幾個注意力頭。頭越多、同時追蹤的關係越多，但每個 head 的子空間就越窄（寬度為 d_model / n_heads）。',
      d_ff: '每個區塊內部 MLP 的隱藏層寬度，慣例是 d_model 的 4 倍。模型有三分之二的參數集中在這裡。',
      max_seq_len: '模型有位置資訊可用的最長序列長度（單位：token）。超過長度的批次會直接報錯而不是截斷；生成時會以這個大小滑動視窗。',
      tie_embeddings: '讓輸入的嵌入層與輸出層共用同一個矩陣。小模型的標準作法：可以省下 vocab_size x d_model 個參數，而且通常還會更好。',
      positional: '模型如何知道一個 token 在什麼位置。learned = 每個位置一個訓練出來的向量（GPT-2）；sinusoidal = 固定的 sin/cos 表（Vaswani et al.）；rope = 依位置旋轉 query 與 key（Llama），對更長的文字外推得最好。',
      norm: '每個子層前面的正規化層。rmsnorm 少了減平均與偏置，稍微便宜一點，也是現代開源模型的選擇。',
      activation: 'MLP 的非線性函數。gelu 是 transformer 的預設；silu（又叫 swish）是 Llama 的選擇；relu 最便宜。',
      dropout: '訓練時被歸零的活化值比例（0 = 關閉）。大語料預訓練通常關著；在小資料集上微調時再調高。',
      gradient_checkpointing: '反向傳播時重新計算每個區塊，而不是把活化值存下來：記憶體省很多，時間多花約 30%。當一個批次放不進顯卡記憶體時再開啟。',
      init_std: '權重初始化所用常態分布的標準差。0.02 是 GPT-2 的值；寫回 residual stream 的那幾個投影層還會再除以 sqrt(2 x n_layers)。',
      seed: '權重初始化的隨機種子。同樣的種子會得到同樣的起始模型，兩次跑的差別就只有你改掉的部分。',
      n_kv_heads: 'Grouped-query attention 的 key/value 頭數。0 = 與 n_heads 相同（標準多頭注意力）；較少時一組 query 頭共享一個 K/V 頭（GQA），1 就是 multi-query attention。必須能整除 n_heads。',
      qk_norm: '在注意力點積前對每個頭的 query 與 key 做 RMS 正規化，高學習率訓練的標準穩定手段。',
      bias: '注意力與 MLP 投影層的偏置項。關閉即 Llama 式無偏置線性層；參數量會有可量測的變化。',
    },
  },
  LMCrossEntropyLoss: {
    description: '每個 token 位置的平均交叉熵',
    details:
      '它會把 (batch, seq_len, vocab_size) 的 logits 與 (batch, seq_len) 的 token ' +
      'ids 攤平對齊，所以 CausalLMModel 能直接接上 TrainingLoop 的 loss_fn。等於 ' +
      'ignore_index（預設 -100）的目標不計損失、也不產生梯度。',
    params: {
      ignore_index: '這個 target id 不會產生任何損失與梯度。可以用在 padding，或指令資料中屬於提示（prompt）的那一半。-100 是各家工具共通的慣例。',
      label_smoothing: '把一小部分機率質量分給其他 token，讓「答對但過度自信」也要付一點代價（0 = 關閉，0.1 是常見值）。',
    },
  },
  LMTokenizer: {
    description: '可重用 tokenizer：文字與 token 互轉',
    details:
      '接到 LMTokenizedDataset 可把語料打包成訓練區塊，接到生成節點則讓它們使用與訓練時相同的 token ids。gpt2 ' +
      '的 50257 個 token 是最小的 BPE 詞彙表；cl100k_base 與 o200k_base 每個 token 塞得下更多文字，' +
      '但輸出層要更寬。每種 BPE 編碼只會下載一次對照表，之後就能離線使用。byte 使用 256 個 UTF-8 位元組值加上' +
      '一個文字結束 id（共 257 個）。char 從 corpus 輸入的文字建立詞彙表：每個不同的字元一個 id，再加上文字結束與未知字元 id。',
    params: {
      encoding:
        '要使用哪一套詞彙表。gpt2（50257 個 token）是最小的 BPE 詞彙表；cl100k_base（GPT-3.5/4）與 o200k_base（GPT-4o）能用同樣的 token 數塞進更多文字，但輸出層也要寬得多。byte：257 個 id（256 個位元組值 + 文字結束）。char：corpus 輸入中每個字元一個 id，再加上文字結束與未知字元。',
    },
  },
  TextCorpusDataset: {
    description: '從 HuggingFace 或 .txt 載入文字列',
    details:
      '這些列沒有標籤，DataLoader 無法直接批次化：請把 dataset 接到 LMTokenizedDataset，由它切成預測下一個 ' +
      'token 的訓練區塊。預設的 repo 是 roneneldan/TinyStories，約 200 萬篇簡單的童話故事。',
    params: {
      source: '文字的來源：HuggingFace Hub 上已發布的資料集，或這台機器上的 .txt 檔。',
      dataset_name:
        'HuggingFace Hub 的 repo id。TinyStories 大約有 200 萬篇簡單的兒童故事，小到訓練得動，也淺到可以直接用肉眼判斷輸出好不好。',
      subset: '多組態（multi-config）資料集要用的組態名稱，例如 wikitext-103-raw-v1（留空 = 該資料集的預設組態）。',
      split: '要載入哪一個 split：train/test/validation，或 HF 的切片語法（例如 train[:5000]）。',
      text_column: '存放文件文字的欄位名稱。慣例是 text；若填錯，錯誤訊息會列出實際有哪些欄位。',
      cache_dir: '覆寫 HuggingFace 下載快取的位置（留空 = HF 預設，通常是 ~/.cache/huggingface）。',
      local_path:
        '要讀取的文字檔。可以從下拉選單挑選已上傳的檔案，或直接輸入路徑（絕對路徑，或相對於後端工作目錄；在專案模式下相對路徑會相對於專案目錄解析）。',
      split_lines:
        '把每一行當成一份獨立文件，而不是把整個檔案讀成一份。每行一句／一筆的檔案請打開；散文請關著，因為換段落並不代表換文件。',
      max_rows:
        '最多保留幾份文件（0 = 全部）。Hub 來源會把它轉成 split 切片，所以其餘資料根本不會下載，這是在大語料上試跑整張圖最快的方式。',
    },
  },
  LMTokenizedDataset: {
    description: '把文字列 tokenize 後切成固定長度的訓練區塊',
    details:
      '文件間用 end-of-text token 串接，再把 token 流切成 (input_ids, labels) 配對，labels ' +
      '是 input_ids 往左位移一格，也就是預測下一個 token。輸出接到 DataLoader。打包好的 token 存進磁碟快取，' +
      '只有第一次要花時間 tokenize；這份快取不會自動清除，要清請用 `cdui cache prune`。',
    params: {
      seq_len:
        '每個訓練區塊有幾個 token，也就是模型學習時看到的上下文長度。不能超過模型的 max_seq_len。越長，attention 的記憶體成本以平方成長。',
      append_eos:
        '在每份文件後面加上 end-of-text token。建議保持開啟：少了它，模型會學到一個故事會直接接到下一個故事，生成時也永遠不會停。',
      max_tokens: '取到這麼多 token 就停（0 = 整份語料）。這是讓一個 epoch 能在一堂課內跑完最快的手段。',
      cache: '把打包好的 token 存到磁碟，語料與設定沒變時就直接重用。若你正在原地編輯語料檔，請關掉。',
      cache_dir:
        '存放 token 快取檔的子目錄（留空 = 資料目錄下的共用快取）。語料、tokenizer、seq_len、append_eos、max_tokens 每換一種組合就多一個檔案，每個 token 佔 8 bytes，一億 token 的語料每個檔案約 800 MB，而且不會自動刪除。用 `cdui cache list` 看有哪些，用 `cdui cache prune` 清掉。',
    },
  },
  DataMixDataset: {
    description: '混合 2-6 個語料：依比例、依權重排序或依序串接',
    details:
      'ratio 讓權重決定各語料在輸出中的占比：輸出 total_rows 列（0 = 各語料列數總和），依權重分配；' +
      '分到的列數多於語料本身時會重複列，少於時取種子化的子集，最後依種子打亂順序。interleave 會把每個語料的每一列恰好用一次，' +
      '所以輸出占比等於各語料的大小，權重只決定各語料在順序中的分布（某個語料抽完後就不再被抽，其餘權重重新正規化）。' +
      'concat 則是 corpus_1 全部跑完再接 corpus_2。混合只記錄（來源, 列號）索引，逐列惰性讀取。輸入接 TextCorpusDataset ' +
      '的輸出，結果餵給 LMTokenizedDataset。',
    params: {
      sources: '這顆節點有幾個語料輸入連接埠。',
      weights: '逗號分隔的權重，每個來源一個（會正規化；concat 不使用）。留空：平均權重。ratio：各來源在輸出中的占比。interleave：只影響順序；每一列都只用一次，所以輸出占比等於各語料的大小。',
      mode: 'ratio：輸出 total_rows 列，依權重分配，必要時重複或抽樣，順序由種子決定。interleave：每一列用一次，權重決定種子化順序中的分布。concat：corpus_1 全部、再 corpus_2……，適合有順序的課程。',
      total_rows: '只用於 ratio 模式：輸出的列數。0 = 各語料列數總和。',
      seed: '混合的種子（interleave 的順序、ratio 抽哪些列與順序）。相同種子與輸入會重現同一個混合。',
    },
  },
  PerplexityEvaluate: {
    description: '用沒看過的文字評估模型：損失與 perplexity',
    details:
      'perplexity 就是 $\\exp(\\text{val\\_loss})$，大致可讀成模型每一步在幾個機率相當的 token 之間猶豫，' +
      '所以在 50257 個 token 的詞彙表上亂猜就是 50257。這個平均是「每個 token」的，而且綁定這份資料集與這套 ' +
      'tokenizer，只有用同樣方式量出來的數字才能互相比較。標籤為 -100 的位置會跳過。',
    params: {
      batch_size: '一次計分幾個區塊。它不會改變結果（平均是以 token 數加權，而不是以批次數加權），只影響速度與記憶體。',
      max_batches: '跑到這麼多批次就停（0 = 整份資料集）。適合上課時快速估一下；實際量了多少可以看 `tokens` 輸出。',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
      precision: '前向傳播使用的混合精度。在 Ampere 之後的顯卡上，bf16 大約可以省下一半的活化值記憶體，長上下文往往得靠它才量得動；損失本身仍然以 fp32 累加。裝置若無法支援所選精度，會退回 fp32 並在 log 中說明。',
    },
  },
  TextGenerate: {
    description: '用訓練好的模型接續提示文字，逐 token 輸出',
    details:
      'temperature、top_k、top_p 決定寫出來的東西有多敢冒險：temperature 設 0 時每次都取機率最高的 ' +
      'token，調高則是拿連貫性換多樣性。遇到 end-of-text token 或達到 max_new_tokens 就停。' +
      'tokenizer 必須跟訓練時用的是同一個。',
    params: {
      prompt: '要接續的文字。當沒有 `prompt` 輸入連線時使用此欄位。提示文字的風格越接近訓練資料，小模型的表現越好。',
      max_new_tokens: '最多生成幾個 token。每一個都要對「目前已經寫出來的全部內容」重新跑一次前向傳播，所以這是決定本節點要跑多久的旋鈕。',
      temperature: '取樣前先把分數除以這個值：小於 1 會讓分布更尖銳，大於 1 會更平坦。0 = greedy，永遠取單一最可能的 token，結果可重現但容易繞圈打轉。',
      top_k: '只從分數最高的 k 個 token 中取樣（0 = 關閉）。這是避免某個五萬分之一的 token 把整句話帶偏的手段。',
      top_p: 'Nucleus 取樣：從機率最高的 token 開始累加，直到總和達到 p，就只從這些 token 取樣（1 = 關閉）。與 top_k 不同的是這個切點會自動調整，模型有把握時就窄，沒把握時就寬。',
      seed: '取樣所用的隨機種子。同樣的種子加上同樣的模型，在任何裝置上都會得到同樣的文字，所以比較兩個 temperature 時，差異就只來自 temperature。',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
    },
  },
  TextEmbedding: {
    description: '用預訓練的句子編碼器把每段文字變成一條稠密向量',
    details:
      '意思相同的文字會得到方向相同的向量，cosine 接近 1 就是判準。需要套件中心的 sentence-embeddings 套件包；' +
      '四個模型都不大（2200 萬到 1.18 億參數），純 CPU 也跑得動。texts（切塊後的清單）與 text（單一字串）只能接其中一個，' +
      '兩個都接會報錯。',
    params: {
      model: 'all-MiniLM-L6-v2：最小、英文。paraphrase-multilingual-MiniLM-L12-v2：支援 50 多種語言（含繁體中文），不需要前綴。bge-small-zh-v1.5：中文專用。multilingual-e5-small：檢索效果最好，但需要 "query: " / "passage: " 前綴（見 prefix）。',
      text: '沒有任何輸入連線時使用的備用文字。',
      split_lines: '把文字輸入的每一個非空白行當成一段獨立的文字。若要讓一整份多行文件變成一條向量，請關閉。',
      prefix: '編碼前加在每段文字前面的字串。multilingual-e5 訓練時問題用 "query: "、文件用 "passage: "；其他模型會忽略它。',
      normalize: 'L2 正規化，讓下游的點積等於 cosine similarity。',
      batch_size: '一次前向傳播處理幾段文字。只影響速度與記憶體。',
      max_seq_length: '每段文字的 token 上限（0 = 模型自己的預設：paraphrase-multilingual 128、all-MiniLM 256、bge/e5 512）。超過的部分會被截掉，切塊時請把長度控制在範圍內。',
      label_chars: 'labels 輸出中每段文字保留的字元數。',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
    },
  },
  DocumentLoader: {
    description: '從資料夾或上傳檔讀入 .txt 與 .md，附上來源',
    details:
      '每份文件輸出成 {text, source}，來源會一路帶到 TextChunker 與最後的引用標註。內附的 ' +
      'data/samples/rag 資料夾放了五篇關於 CodefyUI 與機器學習基礎的中英雙語短文，RAG 範例不必設定就能跑。RAG ' +
      '鏈從這裡開始：DocumentLoader → TextChunker → TextEmbedding → VectorStore。',
    params: {
      source: '文件來源：一個資料夾，或一個你上傳的檔案。',
      directory: '放 .txt/.md 檔的資料夾。相對路徑先以後端工作目錄解析，再以 CodefyUI 後端資料夾解析（所以內附範例在任何目錄下都找得到）；專案模式下相對路徑必須留在專案目錄內。',
      recursive: '也讀取子資料夾。',
      file: '你用旁邊按鈕上傳的 .txt 檔。',
      max_docs: '最多保留這麼多份文件，依檔名排序（0 = 全部）。',
    },
  },
  TextChunker: {
    description: '把文件切成有重疊的小塊',
    details:
      'characters 以固定字數切窗，與語言無關，中文沒有空格也適用；sentences 與 paragraphs 保留自然邊界，' +
      '再把它們塞滿到 chunk_size。chunk_overlap 只用於 characters，讓被切斷的句子在下一塊裡仍然完整。' +
      '每一塊都會記下自己的來源；檢索以塊為單位而不是整份檔案。',
    params: {
      strategy: 'characters：固定長度的字元視窗。sentences：以句號、問號、驚嘆號切句再打包。paragraphs：以空行切段再打包。',
      chunk_size: '每一塊的字元數（所有策略共用的上限）。',
      chunk_overlap: '相鄰兩塊共享的字元數，讓被切在中間的句子至少會完整出現在其中一塊；必須小於 chunk_size。',
      min_chunk_chars: '最後一塊若短於這個長度，就併進前一塊。合併後的最後一塊最多可能超過 chunk_size 達 min_chunk_chars - 1 個字元。',
    },
  },
  VectorStore: {
    description: '把各塊的嵌入向量與文字打包成可搜尋的索引',
    details:
      '索引就是一個 [N, D] 矩陣加上 N 段文字，預設度量是 cosine，每列都存成單位長度，所以搜尋只是一次矩陣乘法。index ' +
      '接到 Retriever。它只存在記憶體裡，重新執行時會從快取的嵌入在幾毫秒內重建。',
    params: {
      metric: 'cosine 忽略向量長度，是句子嵌入訓練時所用的度量；dot 是原始內積，給長度本身有意義的嵌入用。',
      normalize: '把每列存成單位長度（此時 cosine 等於 dot）。metric 為 dot 時忽略。',
    },
  },
  Retriever: {
    description: '從索引中取出與問題向量最相似的 top_k 塊文字',
    details:
      '它用一次矩陣乘法為索引裡的每一塊評分，留下 top_k，再丟掉低於 min_score 的，最後把文字交給 PromptBuilder。' +
      '留意分數：最高分只有 0.3 左右，通常代表語料裡沒有答案。問題向量必須來自與索引相同的嵌入模型。',
    params: {
      top_k: '要撈回幾塊。',
      min_score: '低於這個分數的結果會被丟掉（cosine 的範圍是 -1 到 1；dot 索引可用任意值）。0 表示全部保留；用 e5/MiniLM 時 0.3 到 0.5 是合理的門檻。',
    },
  },
  PromptBuilder: {
    description: '把撈回的文字塊與問題填進提示詞模板',
    details:
      '預設模板會要求模型只依據那段內容作答。模板必須包含 {context} 與 {question}；想寫多行模板，把 TextInput ' +
      '接到 template 輸入。number_contexts 會在每塊文字前標上 [1]、[2]，接上 sources ' +
      '後會在括號裡附上出處。',
    params: {
      template: '含 {context} 與 {question} 兩個佔位符的模板。連了 template 輸入時以輸入為準。',
      separator: '各塊文字之間的分隔：blank_line 空一行、newline 換行、rule 一條分隔線。',
      number_contexts: '在每一塊前面加上 [1]、[2]...，接了 sources 時也附上來源檔名。',
      max_context_chars: '把合併後的內容區塊截到這個字元數（0 = 不限制）。小型本機模型超過幾千字就會明顯變慢。',
    },
  },
  HFTextGenerate: {
    description: '用本機的指令微調模型回答提示詞',
    details:
      '模型是 rag 套件包裡的 Qwen2.5-0.5B-Instruct（Apache-2.0，約 1 GB），對話模板會自動套用。' +
      '節點會逐個 token 回報進度；筆電 CPU 大約每秒幾個 token，GPU 快很多。若要用畫布上訓練出來的模型接續文字，請改用 ' +
      'TextGenerate；這裡載入的是預訓練權重，聽從指令作答。',
    params: {
      model: '要載入的模型。灰掉的選項需要先到套件中心安裝 rag 套件包。',
      prompt: '當沒有 `prompt` 輸入連線時使用的提示詞。',
      system_prompt: '放在使用者訊息前面的系統指令。留空就用模型內建的預設系統提示。',
      max_new_tokens: '最多生成幾個 token；決定本節點要跑多久。',
      temperature: '取樣前先把分數除以這個值：0 = greedy（永遠取最可能的 token，可重現）；越高越有變化。',
      top_p: 'Nucleus 取樣：只從累積機率達到 p 的最可能 token 中取樣（1 = 關閉）。',
      top_k: '只從分數最高的 k 個 token 中取樣（0 = 關閉）。',
      seed: '取樣的隨機種子。同樣的種子與模型會得到同樣的答案。',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
      dtype: '權重精度。auto 在 CUDA 上用 bfloat16/float16、在 CPU 與 MPS 上用 float32。',
    },
  },
  LLMChat: {
    description: '把文字、影像或陣列送給聊天 LLM，輸出它的回覆',
    details:
      '可用的供應商有 ChatGPT API、Codex、Claude API，以及本機 Ollama（走它的 OpenAI 相容 /v1 端點）' +
      '。API 金鑰只存在於本次工作階段：存檔時會被清掉，建議改用 OPENAI_API_KEY 或 ANTHROPIC_API_KEY ' +
      '環境變數。',
    params: {
      provider: '要呼叫的 LLM 後端。Ollama 走它的 OpenAI 相容 /v1 端點。',
      model: '模型 ID，例如 gpt-5.2、claude-sonnet-4-6 或 llama3.2。',
      prompt: '使用者提示。接進來的文字、陣列或影像會附加在這段提示後面。',
      system_prompt: '在使用者提示之前送出的系統指示。',
      openai_api_key: 'OpenAI API 金鑰。只存在於本次工作階段：存檔時會被清掉，不會寫入磁碟。建議改用 OPENAI_API_KEY 或 CODEFYUI_OPENAI_API_KEY。',
      anthropic_api_key: 'Anthropic API 金鑰。只存在於本次工作階段：存檔時會被清掉，不會寫入磁碟。建議改用 ANTHROPIC_API_KEY 或 CODEFYUI_ANTHROPIC_API_KEY。',
      ollama_base_url: 'Ollama 的 OpenAI 相容端點基底 URL。',
      max_tokens: '輸出 token 的上限。',
      temperature: '取樣溫度。',
    },
  },

  // ── Diffusion ──
  GaussianNoise: {
    description: '依指定形狀取樣獨立同分布的高斯噪聲',
    details:
      '$\\epsilon \\sim \\mathcal{N}(\\mu, \\sigma^2)$，由 mean、std 決定，seed ' +
      '相同就會得到相同的噪聲。把張量接到 shape_ref 時，噪聲會跟隨該張量的形狀與裝置，shape 參數則不再使用。',
    params: {
      shape: '逗號分隔的維度，例：「1,3,32,32」。當 shape_ref 沒接時才會用。',
      mean: '高斯分布的平均值，預設 0（標準常態）。',
      std: '標準差，預設 1（標準常態）。',
      seed: '隨機種子；同樣的種子會得到相同的噪聲。',
    },
  },
  Lerp: {
    description: '以 alpha 混合兩個張量',
    details: 'alpha 預設讀參數，接上 alpha 輸入時改用輸入值，可以是純量或任何能廣播的張量；輸出形狀由廣播決定。',
    params: {
      alpha: '內插權重（0..1）。只在沒接 alpha 輸入時才會用此參數。',
    },
  },
  TimestepEmbedding: {
    description: '把時間步 $t$ 編碼成條件向量',
    details:
      '先做 Vaswani 式的正弦頻率編碼（範圍由 max_period 控制），再接 Linear→SiLU→Linear，這是 DDPM ' +
      '的標準配方。輸出形狀為 [B, embed_dim]；sin 與 cos 各佔一半，所以 embed_dim 必須是偶數。',
    params: {
      embed_dim: '時間向量的維度，必須是偶數（sin/cos 各半）。',
      max_period: '頻率組中最大的週期，控制能分辨多少個不同的時間步。',
      seed: '投影層初始化的隨機種子。',
    },
  },
  Upsample: {
    description: '依倍率縮放空間維度，沒有可學習權重',
    details:
      '縮放由 F.interpolate 完成：mode 可選 nearest、bilinear 或 area，scale_factor 預設 ' +
      '2.0，小於 1 時會改為縮小。前兩軸是 batch 與 channel：[N, C, L]、[N, C, H, W] 或 ' +
      '[N, C, D, H, W]，bilinear 會沿每個空間軸混合（一軸時為 linear、三軸時為 trilinear）。' +
      '單張影像 (C, H, W) 要先加上 batch 軸（Unsqueeze dim 0），否則 channel 會被當成 batch。' +
      '若需要可學習的上採樣核，請改用 ConvTranspose2d。',
    params: {
      mode: '插值方式。nearest=直接複製像素、bilinear=雙線性平滑（1 或 3 個空間軸時為 linear 或 trilinear）、area=平均（適合做 downsample）。',
      scale_factor: '空間維度的縮放倍數。2.0 放大兩倍、0.5 縮成一半。',
    },
  },
  DiffusionUNet: {
    description: '玩具版噪聲預測 U-Net，輸出與輸入同形狀的噪聲',
    details:
      '先經過 stem 卷積，接著依 channel_mult 每層一個時間條件 ResBlock，下採樣到瓶頸後再帶著 skip ' +
      '連接上採樣回來。輸入的高與寬必須能被 2^(層數-1) 整除，num_groups 也必須整除每層的通道數。把 model 接給 ' +
      'DDPMSampler 即可跑反向擴散。',
    params: {
      in_channels: '噪聲輸入的通道數（RGB 為 3，常見 SD latent 為 4）。',
      base_channels: '經過 stem 後的通道數。每一層會以對應的 channel_mult 倍率相乘。',
      channel_mult: '每一層的通道倍率，以逗號分隔；長度決定深度（下行區塊數 + bottleneck）。',
      time_emb_dim: '時間步嵌入的維度，必須是偶數。',
      num_groups: '每個 ResBlock 內部 GroupNorm 的分組數，必須能整除所有層的通道數。',
      seed: '所有權重初始化的隨機種子。',
    },
  },
  DDPMSampler: {
    description: '執行反向 DDPM 迴圈，將噪聲張量去噪成影像',
    details:
      '每一步呼叫 `model(x_t, t)` 預測噪聲，再套用 DDPM 更新公式；schedule 可選原始的 linear 或 ' +
      'cosine。整個迴圈在節點內部執行，圖因此維持無環，每步加入的高斯噪聲由 seed 決定。' +
      'DiffusionTrainingLoop 訓練出的模型會帶著訓練時的排程；取樣器會使用該排程，並在自身的排程參數不同時記錄警告，列出這些參數。' +
      '預設值與 DiffusionTrainingLoop 相同。',
    params: {
      num_steps: '反向 diffusion 的步數。必須等於訓練時的 num_timesteps；DiffusionTrainingLoop 訓練出的模型會覆蓋此值。',
      schedule: '噪聲排程。linear 是原版 DDPM；cosine（Nichol & Dhariwal 2021）在接近資料的區域噪聲增加得更慢。',
      beta_start: '線性排程的起始 variance。cosine 模式會忽略此值。',
      beta_end: '線性排程的結束 variance。cosine 模式會忽略此值。',
      seed: '取樣時每一步加入的高斯噪聲 z 所使用的種子。',
    },
  },
  DiffusionTrainingLoop: {
    description: '訓練 U-Net 預測加入的雜訊（DDPM）',
    details:
      '每一步取一張乾淨影像、隨機挑一個時間步加上雜訊，再用預測雜訊與實際雜訊的 MSE 更新權重，輸出訓練後的模型與每輪 loss。' +
      '這裡設定的雜訊排程（schedule、num_timesteps、beta_start、beta_end）會記錄在訓練後的模型上，' +
      'DDPMSampler 會用它取樣，並在自身參數不同時發出警告。',
    params: {
      epochs: '訓練幾輪。',
      batch_size: '每批幾張圖。',
      lr: '學習率（Adam）。',
      num_timesteps: '擴散總步數 T。要和取樣的 DDPMSampler 的 num_steps 一致。',
      schedule: '雜訊排程。要和 DDPMSampler 一致。linear + beta_end=0.05 在小 T 下既能噪滿又穩定。',
      beta_start: 'linear 排程起始 beta（要和 DDPMSampler 一致）。',
      beta_end: 'linear 排程結束 beta（要和 DDPMSampler 一致）。',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
      seed: '亂數種子（決定批次順序，以及每步挑的時間步與加的雜訊）。',
    },
    inputs: {
      model: '會去雜訊的 U-Net（如 DiffusionUNet），forward 吃 (x, t) 吐預測雜訊。',
      dataset: '乾淨影像資料集（如 SyntheticShapes），每筆 (影像, 標籤)，標籤會被忽略。',
    },
    outputs: {
      model: '訓練好的去雜訊模型。',
      losses: '每個 epoch 的平均訓練 loss。',
    },
  },

  // ── VLA ──
  PushWorldEnv: {
    description: '2D 推物環境，指令指定 puck 與目標',
    details:
      '輸出回合工廠給 PushWorldDemos 與 VLARollout 依種子建立回合，畫面尺寸要與 VLAModel 的 ' +
      'image_size 一致。n_distractors 為 1 以上時會多出干擾 puck 與第二個目標，指令成為判斷目標的唯一依據。以純 ' +
      'torch 重現 PushT 的精神，不需安裝模擬器。',
    params: {
      image_size: '渲染畫面邊長（像素，正方形）；96 對齊 PushT 慣例',
      n_distractors: '目標 puck 之外的干擾 puck 數；0 時語言只是裝飾，≥1 時指令是唯一的目標線索',
      max_steps: '單回合步數上限；腳本專家平均約 23 步，VLARollout 評估時可另設預算',
    },
  },
  PushWorldDemos: {
    description: '執行腳本專家的回合，輸出行為複製樣本',
    details:
      '樣本是 ((影像, 指令位元組, 動作區塊), 動作區塊)：動作區塊也放在輸入裡，flow matching 才能在 forward ' +
      '內對它加噪。demo_noise 是 DART 式擾動：執行帶噪動作、但記錄專家動作，藉此產生回復狀態；holdout_episodes ' +
      '以不重疊的種子另收一份，demo_video 可接 VideoWrite。',
    params: {
      episodes: '訓練回合數（每回合約 25 個樣本；600 回合約 1.5 萬樣本、約 0.4 GB）',
      chunk: '每個樣本的動作數（動作區塊長度 H，須與 VLAModel 的 chunk 一致）；超過回合結尾時重複最後一個動作',
      demo_noise: 'DART 擾動強度：每步以 1/2 機率對執行動作加 N(0, noise)，標註仍為專家動作；實測關掉會讓閉環成功率崩潰（4% vs 24%）',
      holdout_episodes: '驗證回合數（獨立種子流，與訓練集永不重疊；0 = 空）',
      video_episodes: '錄進 demo_video 的回合數（0 = 不錄）',
      seed: '基礎種子；同種子同參數可完全重現資料集',
    },
  },

  VLAModel: {
    description: '迷你視覺-語言-動作策略：由影像與指令預測一段動作',
    details:
      'head_type 在 flow_matching（pi0/SmolVLA 路線：對動作區塊加噪、學習速度場、推論時 Euler 積分）與 ' +
      'regression（直接預測、用 MSE）之間切換，其餘設定相同。配對的 loss_fn 由輸出連接埠提供，與 model 一起接到 ' +
      'TrainingLoop。chunk、image_size 需與 demos 和 env 節點一致，預設約 3.2M 參數。',
    params: {
      head_type: 'flow_matching：pi0/SmolVLA 式速度場 + Euler 取樣。regression：直接預測區塊、MSE。loss_fn 輸出自動跟隨此選擇',
      d_model: '所有 token 流的寬度（須能被 n_heads 整除）',
      n_layers: '主幹深度（作用在 [視覺; 文字] token 上）',
      n_heads: '注意力頭數（主幹與 expert 共用）',
      expert_layers: '動作 expert 深度（區塊 query 自注意 + 對主幹交叉注意）',
      chunk: '每次預測的動作數（區塊視野 H），須與 PushWorldDemos 的 chunk 一致',
      image_size: '輸入畫面邊長，須與 PushWorldEnv 的 image_size 一致',
      vision_stem: 'conv：三層 stride-2 3x3 卷積。patchify：經典 ViT stem。1200 回合／45 epochs 預算下的控制 A/B 量到 patchify 領先（成功率 0.85 vs 0.45，同資料同 seed），與 NeurIPS 2021 的 conv-stem 結論及本節點早先的混淆筆記相反；2400／110 完整預算目前只跑過 conv（0.97）。這顆旋鈕存在的目的就是把這件事定案',
      patch_size: '僅 patchify stem：方形 patch 邊長',
      action_dim: '動作向量寬度（PushWorld 為 2：dx, dy）',
      max_text_len: '指令長度（位元組），須與資料集編碼一致（PushWorldDemos 用 48）',
      flow_steps: '僅 flow_matching：推論時的 Euler 積分步數（SmolVLA 用 10）。屬執行期旋鈕，修改不會丟棄已儲存權重',
      flow_time_dist: '僅 flow_matching：訓練取樣流時間 t 的分布。beta 偏重雜訊較大的一端（pi0 式）。執行期旋鈕，不影響已儲存權重',
      dropout: '主幹與 expert 全程的 dropout',
      seed: '權重初始化種子',
    },
  },
  VLARollout: {
    description: '閉環評估：成功率、平均步數與影片',
    details:
      '策略每次預測一個動作區塊，只執行其中 execute_k 步就重新規劃，即所謂的後退視野（receding horizon）；把 ' +
      'execute_k 調到接近區塊長度，量到的就是開環的誤差累積。instruction_mode=swapped 改用干擾 puck ' +
      '的顏色下指令，不看語言的策略成績不會改變。frames 會記錄回合畫面，成功鑲綠邊、逾時鑲紅邊。',
    params: {
      episodes: '評估回合數（種子流與訓練資料不相交）',
      execute_k: '每個預測區塊執行幾步後重新規劃（後退視野）。同一策略實測：2 -> 46%、4 -> 34%、整塊 8 -> 20%，往區塊長度調大即可研究 open-loop 誤差累積',
      max_steps: '單回合步數預算（覆蓋 env 設定）。學到的策略比腳本專家慢，預算太緊會把控制誤差記成逾時',
      instruction_mode: 'normal：回合真實指令。swapped：改講干擾 puck 的顏色，語言接地消融。只看畫面的策略兩者同分；讀語言的策略在 swapped 下崩潰',
      record_episodes: '錄進 frames 的前 N 個回合（0 = 不錄）',
      seed: '評估種子（回合種子取自與 PushWorldDemos 預設不相交的偏移流；同一種子也固定 flow head 的取樣噪聲）',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
    },
  },
  VLAActionEval: {
    description: '在保留樣本上比較預測動作與專家動作的均方誤差',
    details:
      '請接 PushWorldDemos 的 holdout 輸出；max_samples 限制樣本數，seed 固定 flow head ' +
      '的取樣噪聲。這是開環量測，誤差低但 VLARollout 成功率低時，通常代表誤差累積。',
    params: {
      max_samples: '最多評估的樣本數',
      batch_size: '推論批次大小',
      seed: '固定 flow head 的取樣噪聲讓數字可重現（regression 不受影響）',
      device: '此節點的裝置。auto 跟隨這次執行的裝置。送到 worker 且拿到多個裝置的執行，會依列出的順序把它們看成 cuda:0..N-1，所以可以用這個位置把節點固定在其中任一個。',
    },
  },

  // ── Plugins ──
  // The first-party packs that ship from this repo. Keyed by the QUALIFIED node
  // name the registry serves (`edu:Classifier`), which is what `tn` looks up;
  // a pack that is not installed simply never reaches these lines. A
  // third-party plugin has no way to add translations of its own yet, so its
  // nodes read in English whatever the locale.
  'deep:Edu-CrossAttention': {
    description: '多頭注意力：query 關注 context',
    details:
      '$Q$ 取自 `query`，$K$、$V$ 取自 `context`。`query` 與 `context` 的序列長度不必相同，' +
      '所以輸出形狀跟隨 `query`，權重則是長方形的 [H, Q_seq, K_seq]。可選的 [Q_seq, K_seq] ' +
      '布林遮罩會擋住指定位置，True 代表擋住。',
  },
  'deep:Edu-MultiHeadAttention': {
    description: '多頭自注意力，輸出 [H, seq, seq] 權重',
    details:
      'embed_dim 會平分給 num_heads 個頭，每個頭各自做縮放點積注意力，再把串接後的結果經 $W_o$ 混合。`causal` ' +
      '會擋住每個位置右側的內容，可選的 [seq, seq] 遮罩與它以 OR 合併。',
  },
  'deep:Edu-Patchify': {
    description: '影像切成 P×P 區塊，輸出 [B,N,C·P·P]',
    details:
      'H 與 W 都必須能被 patch_size 整除。第二個輸出是區塊格點數 [grid_h, grid_w]；把 `flatten` ' +
      '關掉則每個區塊保留 [C, P, P] 形狀，而不是壓成一條向量。verbose 模式會逐步記錄 unfold → permute → ' +
      'flatten 這條把影像變成 token 序列的過程。',
  },
  'deep:Edu-ResBlock': {
    description: '兩段 GN→SiLU→Conv，加回 skip 路徑',
    details:
      '擴散模型 U-Net 的基本組成單元。把 `TimestepEmbedding` 接到 `time_emb`，' +
      '兩個卷積之間就會加入時間步投影；不接就是一般的 ResNet 區塊。GroupNorm 的 `groups` 必須同時整除 ' +
      'in_channels 與 out_channels；兩者不同時，skip 路徑會補一個 1×1 卷積。',
  },
  'deep:Edu-SelfAttention': {
    description: '單頭自注意力，輸出 [seq, seq] 注意力權重',
    details:
      'Q、K、V 由三個 Linear 投影而來，分數為 $QK^T/\\sqrt{d}$，對分數取 softmax 得到權重，輸出則是權重乘上 ' +
      'V。分數在 softmax 前會先除以 `temperature`：小於 1 會讓分布更尖銳，大於 1 更平坦。`causal` ' +
      '會擋住每個位置右側的內容，可選的 [seq, seq] 遮罩與它以 OR 合併。',
  },
  'edu:ActivationLayer': {
    description: '往正在組裝的網路尾端加一個活化函數',
    details:
      '`function` 可選 relu、tanh、sigmoid、identity。identity 完全不加非線性，整疊 FFNLayer ' +
      '會塌回單一個線性映射。`model` 輸入必須接上，這顆要放在 FFNLayer 後面。',
  },
  'edu:AdvancedClassifier': {
    description: '以 SVM、決策樹或隨機森林分類 x_query',
    details:
      '`kind` 可選 SVM（kernel 為 rbf、linear 或 poly）、Decision Tree（`max_depth`，0 ' +
      '代表不限）或 Random Forest（`n_estimators`），三者都來自 scikit-learn。`model` 輸出可接到 ' +
      'DecisionBoundary，SVM 的 model 還帶著支援向量座標。決策樹與隨機森林固定使用 random_state=0，' +
      '所以改變執行的 seed 不會改變它們。',
  },
  'edu:Classifier': {
    description: '以 KNN、線性或邏輯斯分類 x_query',
    details:
      '`kind` 可選 knn（`n_neighbors`）、logistic 或 linear，三者底層都是 scikit-learn。' +
      'linear 是對 one-hot 標籤做最小平方再取 argmax，所以它的 `probabilities` 是回歸分數而不是機率。' +
      '`model` 輸出可接到 DecisionBoundary。',
  },
  'edu:FFNLayer': {
    description: '往正在組裝的網路尾端加一個全連接層',
    details:
      '每接一顆就往尾端加一個 `nn.Linear(in_features, out_features)`。輸入維度會從上一層推得，' +
      '所以只有鏈上第一顆會用到 `in_features`。每層參數量 = out_features × in_features + ' +
      'out_features。跟 ActivationLayer 交錯串成 MLP，鏈的尾端接 TrainAndEvaluate。',
  },
  'edu:FilterRows': {
    description: '只保留 2D 表格中指定欄位通過比較的列',
    details:
      '用 `column_name` 選欄時需要連上 `columns` 輸入，或改用 `column_index` 指定位置。除了篩選後的表，' +
      '還會輸出布林的列遮罩與通過的列數。verbose 模式會逐一記錄取欄、與門檻比較、計數、索引四個步驟。',
  },
  'edu:SentenceEmbedding': {
    description: '把文字的語意編碼成一條 (d,) 向量',
    details:
      '意思接近的句子，向量方向也接近。底層是 model2vec 靜態嵌入：純 CPU 的查表加平均，模型與結果都會在行程內快取。`model` ' +
      '可選多語言模型（支援中文與跨語言比較）或更小的純英文模型；第一次使用會下載權重。把兩條向量接給 CosineSimilarity ' +
      '就能量兩句話意思有多接近。',
  },
  'edu:SlidingWindow2D': {
    description: '把 kernel 在影像上滑動，每個位置做加權加總',
    details:
      '吃 (C, H, W) 影像，單通道 (H, W) 也接，每個通道套用同一個 kernel。`preset` 提供四個 3×3 ' +
      'kernel（模糊、邊緣偵測、銳化、垂直邊緣），或切到 Custom 自填 N×N 數字；padding=0 時邊長各縮 k-1。運算是 ' +
      'cross-correlation，kernel 不會翻轉。',
  },
  'edu:TrainAndEvaluate': {
    description: '訓練堆好的網路，再預測 x_query 標籤',
    details:
      '尾端會自動補上一個壓到類別數的線性輸出層，再以 cross-entropy 與 Adam 訓練 `epochs` 輪、學習率為 `lr`。' +
      '除了 predictions，還會輸出可接 DecisionBoundary 的 `model` 與每輪的 `losses`。',
  },
  'foundations:Edu-ColumnStats': {
    description: '每欄的平均、標準差、最小值、最大值與列數',
    details:
      '標準差預設是母體標準差（除以 N）；勾選 unbiased 改成除以 N−1 的樣本標準差（只有一列時為 NaN）。' +
      'float64 與整數表格以 float64 計算。開啟「顯示內部步驟」後，還會記錄每個中間步驟：' +
      '欄總和、除以列數、平方差、開根號，檢視器就能看到每個統計量是怎麼算出來的。',
  },
  'foundations:Edu-FFN': {
    description: '兩層線性層夾一個活化函數，另外輸出隱藏層活化值',
    details:
      '權重由 seed 初始化，同一個 seed 得到同一組權重。預設維度很小：embed_dim 8、hidden_dim 16；實務上 ' +
      'hidden_dim 通常是 embed_dim 的 4 倍。',
  },
  'foundations:Edu-KNN': {
    description: '由最近的 k 個訓練點多數決，輸出預測標籤',
    details:
      '距離對每個訓練點逐一計算，成本隨 N_train × N_query 成長；資料量大時改用有樹狀索引的 KNN 節點。度量可選 ' +
      'euclidean、manhattan 或 cosine（1 − cos），k 會被限制在訓練集大小內。投票平手時，取平手標籤中' +
      '最近一票所屬的標籤（scikit-learn 則取最小的標籤）。另外會輸出每筆查詢的前 k 個距離與鄰居索引。',
  },
  'foundations:Edu-LinearRegression': {
    description: '以封閉解或梯度下降擬合 $y=Xw+b$',
    details:
      'closed_form 解正規方程 $w = (X^T X + \\lambda I)^{-1} X^T y$，欄位共線時退回最小範數的最小平方解；' +
      'gradient_descent 用 lr 跑 epochs 次迭代。兩種解法都最小化 ' +
      '$\\lVert Xw + b - y \\rVert^2 + \\lambda \\lVert w \\rVert^2$（即 sklearn `Ridge(alpha=λ)`），' +
      'λ = regularization，只懲罰權重；梯度下降用的是同一損失除以列數，最小值點相同。',
  },
  'foundations:Edu-LogisticRegression': {
    description: '以梯度下降訓練 softmax，輸出標籤與機率',
    details:
      '損失函數是各列交叉熵的平均加上 $\\lambda \\lVert W \\rVert^2$，λ = regularization，只懲罰權重、不含 bias；' +
      '兩類時等同 sklearn `LogisticRegression(C=1/(λN))`。二元問題走同一條兩欄 softmax，等價於 sigmoid 形式。' +
      '預測標籤是字串；classes 輸出對應 weights 的欄位順序，標籤全是數字時依數值排序。',
  },
  'foundations:Edu-TokenEmbedding': {
    description: '以固定種子的向量表，把 token 列表轉成向量',
    details:
      '輸入可以是 tokens（字串）或 token_ids（整數）。hash 用穩定雜湊把任何 token 映到某一列；ordinal ' +
      '依首次出現順序配號，並從 vocab 輸出對照；vocab_size 至少要等於不重複 token 的數量。向量表隨機、由 seed 固定且不會被訓練；需要可學習的查表請用 Utility 的 ' +
      'Embedding 節點。',
  },
  'rl:Edu-PolicyGradient': {
    description: '一次 REINFORCE 步驟的損失與每個中間量',
    details:
      'probs = softmax(logits / temperature)，在實際採取的動作上取值再取 log，loss = ' +
      '-mean(log_probs · advantages)；baseline 設 mean 會減掉批次平均獎勵，設 none ' +
      '則直接用原始獎勵當優勢。不會呼叫 backward()，那一步由 BackwardOnce 負責。',
  },
  'stats:Stats-ChartView': {
    description: '把圖表資料或表格畫成長條、折線、散佈或熱圖',
    details:
      'auto 沿用傳入圖表原本的類型；表格有 row_labels 時畫長條圖，沒有就畫折線圖。熱圖與其他類型之間不做轉換，而是在圖上加註，' +
      '不讓整次執行失敗。columns_filter 決定要畫哪些欄位：散佈圖取前兩欄，長條圖取第一欄。',
  },
  'stats:Stats-ConfusionMatrix': {
    description: '真實類別對預測類別的計數，另輸出正確率與熱圖',
    details:
      '列是真實類別、欄是預測類別，與 sklearn 的 confusion_matrix 一致。normalize 可除以真實列（對角線即 ' +
      'recall）、預測欄（precision）或總數，0/0 一律當 0。兩個輸入都接受標籤列表、1D 類別索引張量，或取每列 argmax ' +
      '的 2D 分數矩陣。accuracy 計入所有樣本，包含不在 class_names 裡的類別。',
  },
  'stats:Stats-Correlation': {
    description: 'Pearson 或 Spearman 相關矩陣',
    details:
      'drop_nan 開啟時（同 pandas 預設），每一對只取兩欄都有值的列，一個缺值不會縮短其他配對；關閉則讓 NaN 傳播。' +
      'Spearman 是對平均排名做 Pearson，同分共用排名。熱圖固定在 -1..1，不隨資料伸縮；常數欄的結果是 NaN。' +
      '與 pandas 相同，開啟 drop_nan 時 ±Inf 也會和 NaN 一起排除。',
  },
  'stats:Stats-Describe': {
    description: '每欄的筆數、平均、標準差、最小值、百分位數與最大值',
    details:
      '列名與順序沿用 pandas 的 describe()，std 是樣本標準差（ddof=1）。NaN 視為缺值，±Inf 則是有效值，含 ' +
      'inf 的欄位平均也是 inf。axis 可改成逐列描述或把整張表當成一條序列；percentiles 只回報指定的那幾個，' +
      '不會自動補上中位數。',
  },
  'stats:Stats-GroupByAggregate': {
    description: '每組一列，欄位取平均、總和、計數、極值或標準差',
    details:
      '分組可接每列一個標籤的 keys（例如 CSVReader 的 labels），或用 group_by 指定表格自己的欄位；兩者都有時以 ' +
      'group_by 為準，被分組的欄位不再參與彙總。agg_overrides 以 column=agg 指定個別例外。NaN 照 ' +
      'pandas 跳過，count 算有值的筆數，每組列數看 counts 輸出。分組鍵缺值的列不屬於任何組，筆數會寫在記錄中。',
  },
  'stats:Stats-Histogram': {
    description: '把張量分箱計數，另輸出長條圖',
    details:
      '每列是 bin_start、bin_end 與 count；開啟 density 時第三欄改成機率密度，樣本數不同的分布才能互相比較。' +
      'range_mode 設為 manual 可固定分箱範圍，讓連續幾次執行對得起來。非有限值（NaN、±Inf）在分箱前剔除，數量從 ' +
      'dropped 輸出；超出手動範圍的值不列入計數，圖表與記錄會註明筆數。',
  },
  'stats:Stats-Percentile': {
    description: '任意組百分位數，可取整個張量、逐欄或逐列',
    details:
      'q 是以逗號分隔的 0-100 百分位數，會排序並去重。內插是線性，與 np.percentile、DataFrame.quantile ' +
      '相同，但 NaN 逐條序列跳過，行為接近 np.nanpercentile。axis 選 all 得到 1D 結果，選 columns 或 ' +
      'rows 則是 [q, series] 表格。',
  },
  'stats:Stats-TableView': {
    description: '把表格排版成對齊的文字，含欄位名稱與列標籤',
    details:
      'max_rows 限制顯示的列數，結尾會有一行交代少了幾列；設為 0 則全部顯示。precision 決定非整數的小數位數；' +
      '同一份文字也會從 text 輸出連接埠傳出。',
  },

  // ── Eval pack (plugin) ──
  'eval:Eval-BatchInference': {
    description: '分批讓模型跑完評估集，輸出預測表',
    details:
      'classification 取分類模型 logits 的 argmax，並用模型的 id2label 命名；vqa 對一張影像與一個問題做同樣的事' +
      '（資料集需設定 `image_field`）；generation 由因果語言模型生成 max_new_tokens 個 token，可用貪婪解碼，或以 `seed` ' +
      '為每筆資料各自建立的本地亂數產生器抽樣，抽樣設定取自此節點，或在 generation_config=model 時取自模型自己的 ' +
      'generation_config。每列記錄 id、input、' +
      'input_hash、raw_answer、正規化後的 answer、label、status（ok、error 或 cancelled）與 error。在批次之間按停止，' +
      '已完成的列維持 ok，其餘標成 cancelled；某一筆出錯只會把那一筆標成 error，其他照常完成。`label_map` 在正規化前' +
      '先改名原始答案（LABEL_0=negative）。表格的 meta 記錄兩邊的 revision、實際生效的設定、seed 與資料集的 sha256。',
    params: {
      task: 'auto 沿用 Eval-HFModelLoader 記錄的任務。',
      batch_size: '每批筆數；進度回報與停止檢查都在批次之間。',
      normalize: '比較前如何正規化原始答案與標籤。',
      label_map: '先改名原始答案，例如 LABEL_0=negative, LABEL_1=positive。',
      max_new_tokens: '每筆要生成的 token 數（僅 generation）。',
      generation_config:
        'node：使用下方此節點的抽樣設定。model：do_sample、temperature、top_p、top_k 與 repetition_penalty 取自模型的 generation_config（僅 generation）。',
      do_sample: '改用抽樣而非貪婪解碼（僅 generation）。',
      temperature: '抽樣溫度（generation 且開啟 do_sample）。',
      top_p: 'nucleus 抽樣的機率總量（generation 且開啟 do_sample）。',
      repetition_penalty: '對已出現在提示或答案中的 token 施加懲罰，算法與 transformers 相同；1.0 為關閉（generation，貪婪或抽樣皆適用）。',
      seed: '抽樣用的種子；每筆資料有自己的產生器。',
      max_length: '輸入截斷到這麼多個 token（classification、vqa；vqa 的上限為模型的 max_position_embeddings）。',
      top_k: '每列保留幾個排序後的標籤，供 Eval-TopKAccuracy 使用（classification、vqa）。',
    },
    inputs: {
      model: '來自 Eval-HFModelLoader 的模型。',
      processor: '來自 Eval-HFProcessorLoader 的 tokenizer。',
      dataset: '來自 Eval-JSONLDataset 或 Eval-PromptTemplate 的評估資料集。',
    },
    outputs: {
      predictions: '預測表：每筆一列，含狀態與來源資訊。',
      answers: 'ok 且有標籤的列的正規化答案，依表格順序。',
      labels: '同一批列的標籤，與 `answers` 對齊。',
    },
  },
  'eval:Eval-BLEU': {
    description: '答案對標籤的語料層級 BLEU',
    details:
      '0 到 100 的語料層級 BLEU，算法與 sacrebleu 的 corpus_bleu 相同，每筆一個參考答案：所有計入列的 1 到 4-gram ' +
      '合併計算，再乘上長度懲罰並套用所選的平滑方法。答案與標籤是 Eval-BatchInference 正規化後的版本；它的預設 ' +
      'normalize=strip_lower 會把兩者轉成小寫，所以預設是不分大小寫的 BLEU（sacrebleu 的 case:lc），' +
      'normalize=strip 或 none 則保留大小寫（case:mixed）。tokenize 的 13a 是 sacrebleu 的預設；中文請用 zh 或 char。' +
      '略過 error、cancelled 與沒有標籤的列。metrics 表格的 meta 記錄 sacrebleu 的 signature 與 n-gram 計數。',
    params: {
      tokenize: '13a：sacrebleu 的預設。zh：把中文字逐字切開。char：每個字元一個 token。none：只依空白切分。',
      smooth_method: 'sacrebleu 對沒有任何相符 n-gram 的階數所用的平滑方法；預設為 exp。',
      metric_name: '記錄成 run metric 時的名稱；留空用指標本身的名稱。A、B 兩次執行請取不同名稱。',
      step: '記錄 run metric 時的 step。',
    },
    inputs: {
      predictions: '來自 Eval-BatchInference 的預測表。',
    },
    outputs: {
      value: '計入列上的指標值。',
      table: '一列的 [1, 3] 表格：指標值、計入列數、略過列數。',
      columns: '`table` 的欄位名稱。',
      row_labels: '這一列量測的執行：model@revision。',
      metrics: '同一列的紀錄表，meta 記錄產生此指標的節點。',
    },
  },
  'eval:Eval-CompareRuns': {
    description: '依 id 逐筆比較兩張預測表的 A/B 差異',
    details:
      '以 `key_column` 對齊，絕不依列的位置。遇到重複的 key、兩邊 key 集合不同、同一個 key 的輸入雜湊不同（要刻意比較兩種' +
      ' prompt 時請關閉 `require_same_input`），或同一個 key 的標籤不同，都會拒絕並列出最先出問題的幾筆。兩邊都有回答的' +
      '項目才會比較，其餘仍留在差異表中並保留狀態。輸出逐筆差異、結果表（都對、只有 A 對、只有 B 對、都錯，可接 ' +
      'Stats-ChartView）、一致率，以及 A 的答案對 B 的答案的一致性矩陣。',
    params: {
      key_column: '兩張表對齊用的欄位。',
      require_same_input: '同一筆在兩次執行的輸入雜湊不同時拒絕比較。',
      max_rows: '記錄中印出的差異列數，不一致的排在前面；0 代表全部。',
    },
    inputs: {
      table_a: 'A 執行的預測表。',
      table_b: 'B 執行的預測表。',
    },
    outputs: {
      diff: '逐筆紀錄表：id、answer_a、answer_b、label、agree、a_correct、b_correct 與兩邊狀態。',
      diff_table: '[items, 3] 的 agree / a_correct / b_correct（1 或 0），未比較的為 NaN。',
      diff_columns: '`diff_table` 的欄位名稱。',
      diff_ids: '項目 id，即 `diff_table` 的列標籤。',
      summary_table: '[4, 2] 都對、只有 A、只有 B、都錯的筆數與比例。',
      summary_columns: '`summary_table` 的欄位名稱：count、share。',
      summary_rows: '`summary_table` 的列標籤。',
      agreement: 'A 與 B 給出相同答案的比較項目比例。',
      summary: '一致率、各結果筆數、正確率與兩次執行的來源資訊。',
      chart: '一致性矩陣：列是 A 的答案、欄是 B 的答案。',
    },
  },
  'eval:Eval-ExactMatch': {
    description: 'ok 列中答案與標籤完全相同的比例',
    details:
      '比較正規化後的答案與標籤，等同 sklearn 的 accuracy_score。狀態為 error 或 cancelled 的列、沒有標籤的列都會略過，' +
      '並計入 `skipped`，不會被算成答錯。數值也會以 `metric_name` 記錄為 run metric。',
    params: {
      metric_name: '記錄成 run metric 時的名稱；留空用指標本身的名稱。A、B 兩次執行請取不同名稱。',
      step: '記錄 run metric 時的 step。',
    },
    inputs: {
      predictions: '來自 Eval-BatchInference 的預測表。',
    },
    outputs: {
      value: '計入列上的指標值。',
      table: '一列的 [1, 3] 表格：指標值、計入列數、略過列數。',
      columns: '`table` 的欄位名稱。',
      row_labels: '這一列量測的執行：model@revision。',
      metrics: '同一列的紀錄表，meta 記錄產生此指標的節點。',
    },
  },
  'eval:Eval-F1Score': {
    description: '答案對標籤的 micro 或 macro F1',
    details:
      'macro 是在答案或標籤中出現過的每個類別各自算 F1 再平均，少數類別和多數類別一樣重要；micro 把所有判斷合併計算，' +
      '單一標籤分類時等於 exact match。沒有任何真實或預測樣本的類別記為 0，與 sklearn 的 f1_score 相同。' +
      '略過 error、cancelled 與沒有標籤的列。',
    params: {
      average: 'macro：各類別 F1 的平均。micro：所有判斷合併計算的 F1。',
      metric_name: '記錄成 run metric 時的名稱；留空用指標本身的名稱。A、B 兩次執行請取不同名稱。',
      step: '記錄 run metric 時的 step。',
    },
    inputs: {
      predictions: '來自 Eval-BatchInference 的預測表。',
    },
    outputs: {
      value: '計入列上的指標值。',
      table: '一列的 [1, 3] 表格：指標值、計入列數、略過列數。',
      columns: '`table` 的欄位名稱。',
      row_labels: '這一列量測的執行：model@revision。',
      metrics: '同一列的紀錄表，meta 記錄產生此指標的節點。',
    },
  },
  'eval:Eval-HFModelLoader': {
    description: 'Hugging Face 模型，鎖定其 commit',
    details:
      '`revision`（分支、tag 或 commit，預設 main）會在載入前解析成 commit sha：能連上 Hub 時向 Hub 查詢，否則使用快取中' +
      '已有的快照，並記錄來源。遵守 HF_HUB_OFFLINE=1：不會下載任何東西，未快取的模型會直接報錯。本機目錄以其中檔案的 ' +
      'sha256 作為識別。下載存放在 CodefyUI 自己位於使用者資料夾下的快取。`task` 為 auto 時讀取設定中的架構：' +
      '...ForSequenceClassification 為 classification，因果語言模型為 generation，ViltForQuestionAnswering 為 vqa' +
      '（針對一張影像與一個問題，從模型的答案詞表中選出答案）。需要 transformers 套件，安裝此外掛時會一併安裝。',
    params: {
      model_id: 'Hugging Face Hub 的 id（org/name）或本機模型目錄。',
      revision: '分支、tag 或 commit sha，載入前會解析成 commit sha。',
      task: 'classification（取標籤的 argmax）、generation（因果語言模型）或 vqa（影像加問題）；auto 讀取設定判斷。',
      dtype: '權重要轉成的精度；auto 保留 checkpoint 原本的精度。',
      device: 'auto 跟隨這次執行的裝置。',
    },
    outputs: {
      model: '載入後的模型，處於 eval 模式，並帶著來源資訊。',
      provenance: 'model_id、要求的與解析出的 revision、解析方式、task、dtype、device。',
    },
  },
  'eval:Eval-HFProcessorLoader': {
    description: '與模型同一 commit 的 tokenizer',
    details:
      '接上 Eval-HFModelLoader 的模型，並把 `model_id` 與 `revision` 留空：processor 就會從模型自己的 repository、' +
      '在模型解析出的同一個 commit 載入。填入其他 `model_id` 則改載那個 repository，以同樣方式解析。若填入的 `revision` ' +
      '讓模型自己的 repository 解析到另一個 commit，會被拒絕。`kind` 為 tokenizer 時載入 AutoTokenizer；auto 載入 ' +
      'AutoProcessor（影像與多模態 processor），vqa 模型需要後者。',
    params: {
      model_id: '留空則跟隨接上的模型；否則填 Hub id 或本機目錄。',
      revision: '留空則跟隨接上模型的 commit（或 main）。',
      kind: 'tokenizer：AutoTokenizer。auto：AutoProcessor。',
    },
    inputs: {
      model: '來自 Eval-HFModelLoader 的模型，跟隨它的 repository 與 commit。',
    },
    outputs: {
      processor: 'tokenizer 或 processor，帶著來源資訊。',
      provenance: 'processor id、要求的與解析出的 revision，以及解析方式。',
    },
  },
  'eval:Eval-JSONLDataset': {
    description: '把 JSONL 檔讀成含 id 與內容雜湊的評估集',
    details:
      '每行讀一個 JSON 物件。`input_field` 是模型看到的文字，`label_field` 是預期答案（每列可有可無），`id_field` ' +
      '是穩定的項目 id；檔案沒有 id 時用 `line-N`。重複的 id、空白輸入與格式錯誤的行都會被拒絕並指出行號。資料集帶著自己的' +
      '識別（路徑、檔案的 sha256 與列數）進入由它產生的每一張預測表。以 `eval:` 開頭的路徑指向此外掛內附的檔案，例如 ' +
      '`eval:samples/sst2-mini-20.jsonl`。`image_field` 指定存放影像路徑的欄位（相對於 JSONL 檔所在的資料夾），' +
      '供 VQA 使用；每張影像的雜湊都會加入該項目的識別。',
    params: {
      path: 'JSONL 檔。可選上傳的檔案、相對於後端工作目錄的路徑，或用 `eval:samples/...` 指向此外掛內附的檔案。',
      input_field: '存放模型輸入文字的欄位。',
      label_field: '存放預期答案的欄位；沒有這個欄位的列就沒有標籤。',
      id_field: '存放穩定項目 id 的欄位；缺少時用 line-N。',
      image_field: '存放影像路徑的欄位，相對於 JSONL 檔所在的資料夾（VQA）。留空則不讀影像。',
      limit: '只用前 N 筆；0 代表全部。',
    },
    outputs: {
      dataset: '評估資料集：含 id、input、label 的項目，以及檔案的識別資訊。',
      labels: '每筆項目的標籤，依檔案順序（沒有標籤的為 None）。',
    },
  },
  'eval:Eval-PromptTemplate': {
    description: '用文字範本改寫每筆評估項目的輸入',
    details:
      '`{input}` 是項目目前的輸入；`{name}` 是原始 JSONL 紀錄的該欄位。要輸出大括號本身請寫 `{{` 與 `}}`。' +
      '套用後的文字取代原本的輸入，範本的文字與 sha256 也會加入資料集的識別。用到標籤欄位的範本會被拒絕：那等於把答案給模型看。',
    params: {
      template: '範本文字。{input} 是項目的輸入；{欄位} 是紀錄中的任一欄位。',
    },
    inputs: {
      dataset: '來自 Eval-JSONLDataset 的評估資料集。',
    },
    outputs: {
      dataset: '同樣的項目，輸入換成套用範本後的文字。',
    },
  },
  'eval:Eval-ROUGE-L': {
    description: '答案對標籤的平均 ROUGE-L',
    details:
      'ROUGE-L 以答案與標籤 token 的最長共同子序列為每一列評分，算法與 rouge-score 的 RougeScorer([\'rougeL\']) ' +
      '不做詞幹化時相同，結果是計入列的平均（0 到 1）。tokenize 的 rouge 是 rouge-score 的 tokenizer：轉小寫，a-z 與 ' +
      '0-9 以外的字元都當作分隔，因此沒有 ASCII 字母或數字的文字（例如中文）沒有任何 token，得分為 0；這類文字請用 char。' +
      '兩邊任一邊沒有 token 的列得 0。略過 error、cancelled 與沒有標籤的列。',
    params: {
      measure: 'fmeasure、precision（答案中落在 LCS 的比例）或 recall（標籤中落在 LCS 的比例）。',
      tokenize: 'rouge：rouge-score 的 tokenizer（僅 ASCII）。char：逐字元。whitespace：依空白切分。',
      metric_name: '記錄成 run metric 時的名稱；留空用指標本身的名稱。A、B 兩次執行請取不同名稱。',
      step: '記錄 run metric 時的 step。',
    },
    inputs: {
      predictions: '來自 Eval-BatchInference 的預測表。',
    },
    outputs: {
      value: '計入列上的指標值。',
      table: '一列的 [1, 3] 表格：指標值、計入列數、略過列數。',
      columns: '`table` 的欄位名稱。',
      row_labels: '這一列量測的執行：model@revision。',
      metrics: '同一列的紀錄表，meta 記錄產生此指標的節點。',
    },
  },
  'eval:Eval-TopKAccuracy': {
    description: 'ok 列中標籤落在前 k 個答案內的比例',
    details:
      '讀取 Eval-BatchInference 在 classification 模式下存在 `topk` 欄的排序候選（最多五個，最可能的在前）。沒有候選的列' +
      '（generation 的列）會略過，不算答錯。k = 1 時等於 exact match。分數沒有平手時與 sklearn 的 top_k_accuracy_score 一致。',
    params: {
      k: '標籤可以落在前幾個答案之內。',
      metric_name: '記錄成 run metric 時的名稱；留空用指標本身的名稱。A、B 兩次執行請取不同名稱。',
      step: '記錄 run metric 時的 step。',
    },
    inputs: {
      predictions: '來自 Eval-BatchInference 的預測表。',
    },
    outputs: {
      value: '計入列上的指標值。',
      table: '一列的 [1, 3] 表格：指標值、計入列數、略過列數。',
      columns: '`table` 的欄位名稱。',
      row_labels: '這一列量測的執行：model@revision。',
      metrics: '同一列的紀錄表，meta 記錄產生此指標的節點。',
    },
  },

  // ── Custom ──
  AddScalar: {
    description: '將純量值加到張量上（自訂節點範例）',
    params: {
      value: '要加的純量值',
    },
  },
};

export default zhTW;
