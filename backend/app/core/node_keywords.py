"""Search aliases for the built-in nodes that predate ``BaseNode.KEYWORDS``.

The palette's search ranks these as names (``frontend/src/utils/nodeSearch.ts``):
the torch function or module a node wraps, the abbreviations people type,
the numpy or everyday name where it differs and the usual Traditional
Chinese term. They live in one table, rather than in each node's file, so the
whole set reads and reviews in one place; a node written after the table
declares ``KEYWORDS`` on its class instead, and the two are merged.

Every key must be a registered built-in node and every built-in node needs at
least one entry: ``tests/test_node_keywords.py`` checks both.
"""

from __future__ import annotations

from typing import Any

NODE_KEYWORDS: dict[str, tuple[str, ...]] = {
    # Classical
    "Accuracy": ("accuracy_score", "acc", "metric", "準確率"),
    "DecisionTreeClassifier": ("decision tree", "cart", "sklearn.tree", "決策樹"),
    "KNN": ("k nearest neighbors", "KNeighborsClassifier", "nearest neighbour", "最近鄰"),
    "LinearRegression": ("least squares", "ols", "sklearn.linear_model", "線性迴歸"),
    "LogisticRegression": ("logit", "softmax regression", "sklearn.linear_model", "邏輯迴歸"),
    "MLPClassifier": ("mlp", "neural network classifier", "sklearn.neural_network", "多層感知器"),
    "RandomForestClassifier": ("random forest", "ensemble", "bagging", "隨機森林"),
    "RegressionMetrics": ("mse", "mae", "r2", "r squared", "迴歸指標"),
    "SVMClassifier": ("svm", "svc", "support vector machine", "支持向量機"),
    # CNN
    "Activation": (
        "relu", "F.relu", "nn.ReLU", "gelu", "sigmoid", "tanh", "leaky relu",
        "silu", "swish", "elu", "nonlinearity", "激活函數", "啟動函數",
    ),
    "AdaptiveAvgPool2d": ("nn.AdaptiveAvgPool2d", "global average pooling", "gap", "自適應平均池化"),
    "AvgPool2d": ("nn.AvgPool2d", "F.avg_pool2d", "average pooling", "avgpool", "平均池化"),
    "BatchNorm2d": ("nn.BatchNorm2d", "bn", "batchnorm", "batch normalization", "norm layer", "批次正規化"),
    "Conv1d": ("nn.Conv1d", "F.conv1d", "conv", "convolution", "temporal convolution", "一維卷積", "卷積"),
    "Conv2d": ("nn.Conv2d", "F.conv2d", "conv", "convolution", "cnn", "卷積", "卷積層"),
    "Conv2dExplicit": ("F.conv2d", "kernel", "filter", "sobel", "edge detection", "卷積核"),
    "ConvTranspose2d": (
        "nn.ConvTranspose2d", "deconv", "deconvolution", "transposed convolution",
        "upconv", "轉置卷積", "反卷積",
    ),
    "Dropout": ("nn.Dropout", "F.dropout", "regularization", "丟棄層"),
    "MaxPool2d": ("nn.MaxPool2d", "F.max_pool2d", "max pooling", "maxpool", "pool", "最大池化", "池化"),
    # Control and data flow
    "Map": ("for each", "loop", "foreach", "迭代"),
    "Reduce": ("aggregate", "fold", "sum", "彙總"),
    "Start": ("entry", "trigger", "begin", "開始"),
    "Switch": ("select", "multiplexer", "mux", "if", "切換"),
    # Data
    "CSVReader": ("csv", "pandas.read_csv", "read_csv", "table", "讀取 CSV"),
    "ColorJitter": ("transforms.ColorJitter", "brightness", "contrast", "augmentation", "色彩抖動"),
    "ColumnSelector": ("columns", "select columns", "feature selection", "選擇欄位"),
    "ComposeTransform": ("transforms.Compose", "compose", "pipeline", "組合轉換"),
    "DataLoader": ("torch.utils.data.DataLoader", "batch", "batches", "loader", "資料載入器"),
    "Dataset": ("torchvision.datasets", "mnist", "cifar10", "fashion mnist", "資料集"),
    "DatasetBatch": ("batch", "next(iter(loader))", "sample batch", "批次"),
    "DatasetSplit": ("random_split", "train val split", "validation split", "資料分割"),
    "HuggingFaceDataset": ("hf", "datasets", "load_dataset", "hugging face", "資料集"),
    "ImageFolderDataset": ("ImageFolder", "torchvision.datasets.ImageFolder", "custom images", "影像資料夾"),
    "KFoldSplit": ("kfold", "cross validation", "cv", "交叉驗證"),
    "KaggleDataset": ("kaggle", "download dataset", "資料集"),
    "Normalize": ("standardize", "z-score", "F.normalize", "正規化"),
    "NormalizeTransform": ("transforms.Normalize", "mean std", "standardize", "標準化"),
    "RandAugment": ("transforms.RandAugment", "augmentation", "autoaugment", "資料增強"),
    "RandomCrop": ("transforms.RandomCrop", "crop", "augmentation", "隨機裁切"),
    "RandomHorizontalFlip": ("transforms.RandomHorizontalFlip", "flip", "mirror", "augmentation", "水平翻轉"),
    "RandomRotation": ("transforms.RandomRotation", "rotate", "augmentation", "隨機旋轉"),
    "ResizeTransform": ("transforms.Resize", "resize", "scale image", "調整大小"),
    "RowSelector": ("rows", "select rows", "index", "選擇列"),
    "SyntheticDataset": ("make_moons", "make_circles", "toy dataset", "blobs", "合成資料"),
    "SyntheticSegmentation": ("segmentation", "masks", "toy dataset", "影像分割"),
    "SyntheticSequence": ("sequence", "toy dataset", "序列資料"),
    "SyntheticShapes": ("shapes", "toy images", "toy dataset", "合成影像"),
    "TensorDataset": ("torch.utils.data.TensorDataset", "dataset from tensors", "資料集"),
    "TensorInput": ("torch.tensor", "tensor literal", "arange", "張量輸入"),
    "TextInput": ("string", "text", "prompt", "文字輸入"),
    "ToTensorTransform": ("transforms.ToTensor", "to tensor", "pil to tensor", "轉張量"),
    "TrainTestSplit": ("train_test_split", "sklearn.model_selection", "holdout", "訓練測試分割"),
    "Transform": ("transforms", "preprocessing", "預處理"),
    # Diffusion
    "DDPMSampler": ("ddpm", "reverse diffusion", "sampling", "擴散採樣"),
    "DiffusionTrainingLoop": ("ddpm", "noise prediction", "train diffusion", "擴散訓練"),
    "DiffusionUNet": ("unet", "u-net", "denoiser", "擴散模型"),
    "GaussianNoise": ("torch.randn", "randn", "normal noise", "高斯雜訊"),
    "Lerp": ("torch.lerp", "interpolate", "blend", "mix", "線性插值"),
    "TimestepEmbedding": ("sinusoidal embedding", "time embedding", "時間步嵌入"),
    "Upsample": ("nn.Upsample", "F.interpolate", "interpolate", "upscale", "上採樣"),
    # IO
    "CheckpointLoader": ("torch.load", "load checkpoint", "resume", "載入檢查點"),
    "CheckpointSaver": ("torch.save", "save checkpoint", "儲存檢查點"),
    "FileReader": ("open", "read file", "讀取檔案"),
    "GraphInput": ("input", "parameter", "argument", "圖輸入"),
    "GraphOutput": ("output", "return", "result", "圖輸出"),
    "ImageBatchReader": ("images", "read directory", "load images", "讀取影像"),
    "ImageReader": ("PIL.Image.open", "load image", "read image", "讀取影像"),
    "ImageWriter": ("save image", "torchvision.utils.save_image", "png", "儲存影像"),
    "Inference": ("predict", "model.eval", "torch.no_grad", "forward", "推論"),
    "ModelLoader": ("torch.load", "load_state_dict", "load weights", "載入模型"),
    "ModelSaver": ("torch.save", "state_dict", "save weights", "儲存模型"),
    "VideoLoad": ("torchvision.io.read_video", "read video", "frames", "讀取影片"),
    "VideoWrite": ("write video", "mp4", "gif", "儲存影片"),
    # LLM
    "AttentionHeatmap": ("attention map", "attention weights", "注意力熱圖"),
    "AttentionMask": ("causal mask", "triu", "look-ahead mask", "注意力遮罩"),
    "CausalLMModel": ("gpt", "decoder-only", "language model", "lm", "語言模型"),
    "CosineSimilarity": ("F.cosine_similarity", "cosine", "similarity", "餘弦相似度"),
    "DataMixDataset": ("data mix", "mixture", "corpus mix", "資料混合"),
    "DocumentLoader": ("load documents", "rag", "txt", "markdown", "文件載入"),
    "EmbeddingScatter": ("pca", "t-sne", "tsne", "umap", "embedding plot", "降維"),
    "HFTextGenerate": ("hugging face", "generate", "transformers", "llm", "文字生成"),
    "LLMChat": ("chat", "gpt", "openai", "claude", "llm", "聊天"),
    "LMCrossEntropyLoss": ("cross entropy", "ce", "xent", "next token loss", "語言模型損失"),
    "LMTokenizedDataset": ("tokenized dataset", "blocks", "lm dataset", "分詞資料集"),
    "LMTokenizer": ("bpe", "tokenizer", "encode decode", "分詞器"),
    "PerplexityEvaluate": ("perplexity", "ppl", "eval lm", "困惑度"),
    "PositionalEncoding": ("sinusoidal", "position embedding", "pos enc", "位置編碼"),
    "PromptBuilder": ("prompt template", "rag", "template", "提示詞"),
    "Retriever": ("rag", "top-k", "search", "vector search", "檢索"),
    "TextChunker": ("chunk", "split text", "rag", "文字切塊"),
    "TextCorpusDataset": ("corpus", "text dataset", "語料庫"),
    "TextEmbedding": ("sentence embedding", "sentence-transformers", "encoder", "文字嵌入"),
    "TextGenerate": ("generate", "sampling", "greedy", "文字生成"),
    "Tokenizer": ("tokenize", "tokens", "分詞"),
    "VectorStore": ("faiss", "index", "vector database", "rag", "向量資料庫"),
    "WordVector": ("word2vec", "glove", "word embedding", "詞向量"),
    # Normalization
    "BatchNorm1d": ("nn.BatchNorm1d", "bn", "batchnorm", "batch normalization", "norm layer", "批次正規化"),
    "GroupNorm": ("nn.GroupNorm", "gn", "group normalization", "norm layer", "群組正規化"),
    "InstanceNorm2d": ("nn.InstanceNorm2d", "instance normalization", "norm layer", "實例正規化"),
    "LayerNorm": ("nn.LayerNorm", "F.layer_norm", "ln", "layer normalization", "norm layer", "層正規化"),
    # RL
    "BradleyTerryLoss": ("preference loss", "reward modeling", "rlhf", "偏好損失"),
    "BradleyTerryTrain": ("reward model training", "rlhf", "preference", "獎勵模型訓練"),
    "DQN": ("deep q network", "q-learning", "q network", "深度 Q 網路"),
    "Discount": ("discounted return", "gamma", "returns", "折扣回報"),
    "EnvWrapper": ("gym", "gymnasium", "environment", "env", "環境"),
    "GridWorldEnv": ("grid world", "gridworld", "environment", "網格世界"),
    "GroupRelativeAdvantage": ("grpo", "advantage", "baseline", "優勢函數"),
    "KLDivergence": ("F.kl_div", "kl", "kl div", "relative entropy", "KL 散度"),
    "PPO": ("actor critic", "proximal policy optimization", "policy", "近端策略優化"),
    "PPOClipObjective": ("ppo clip", "clipped surrogate", "ratio", "裁剪目標"),
    "PolicyRollout": ("rollout", "episodes", "trajectory", "策略執行"),
    "PreferenceDataset": ("preference pairs", "rlhf", "chosen rejected", "偏好資料集"),
    "RLTrainingLoop": ("reinforce", "policy gradient", "rl train", "強化學習訓練"),
    "RewardModel": ("reward head", "rlhf", "獎勵模型"),
    # RNN
    "GRU": ("nn.GRU", "gated recurrent unit", "rnn", "recurrent", "門控循環單元"),
    "LSTM": ("nn.LSTM", "long short-term memory", "rnn", "recurrent", "長短期記憶"),
    "RNNCell": ("nn.RNNCell", "rnn", "recurrent", "elman", "循環神經網路"),
    # Tensor operations
    "Add": ("torch.add", "add", "plus", "sum", "+", "加法"),
    "Argmax": ("torch.argmax", "argmax", "max index", "最大值索引"),
    "MaskedFill": ("torch.masked_fill", "masked_fill", "where", "遮罩填充"),
    "MatMul": ("torch.matmul", "matmul", "@", "mm", "bmm", "dot", "matrix multiply", "矩陣乘法"),
    "Mean": ("torch.mean", "mean", "average", "avg", "平均"),
    "Multiply": ("torch.mul", "mul", "times", "hadamard", "elementwise product", "*", "乘法"),
    "Permute": ("torch.permute", "permute", "transpose", "swap dims", "np.transpose", "轉置"),
    "ScalarMultiply": ("torch.mul", "scale", "times constant", "純量乘法"),
    "Softmax": ("torch.softmax", "F.softmax", "nn.Softmax", "probabilities", "歸一化指數"),
    "Split": ("torch.split", "torch.chunk", "chunk", "np.split", "分割"),
    "Squeeze": ("torch.squeeze", "squeeze", "remove dim", "壓縮維度"),
    "Stack": ("torch.stack", "stack", "np.stack", "堆疊"),
    "TensorCreate": ("torch.zeros", "torch.ones", "torch.rand", "torch.full", "zeros", "ones", "建立張量"),
    "TensorStats": ("min", "max", "std", "shape", "summary", "統計"),
    "Unsqueeze": ("torch.unsqueeze", "unsqueeze", "expand_dims", "np.expand_dims", "add dim", "增加維度"),
    # Training
    "BackwardOnce": ("loss.backward", "backward", "backprop", "autograd", "反向傳播"),
    "EvaluateModel": ("evaluate", "test accuracy", "validation", "評估模型"),
    "FreezeParameters": ("requires_grad", "freeze", "fine-tune", "凍結參數"),
    "LRScheduler": (
        "lr", "learning rate", "scheduler", "torch.optim.lr_scheduler", "StepLR",
        "CosineAnnealingLR", "warmup", "學習率排程",
    ),
    "Loss": (
        "loss function", "criterion", "cross entropy", "CrossEntropyLoss", "nn.CrossEntropyLoss",
        "F.cross_entropy", "ce", "xent", "mse", "MSELoss", "bce", "nll", "損失函數",
    ),
    "Optimizer": (
        "torch.optim", "adam", "adamw", "sgd", "rmsprop", "optim", "最佳化器", "優化器",
    ),
    "SequentialModel": ("nn.Sequential", "sequential", "model", "network", "architecture", "模型"),
    "TrainingLoop": ("train", "fit", "epochs", "training", "訓練迴圈"),
    # Transformer
    "MoELayer": ("mixture of experts", "moe", "experts", "router", "混合專家"),
    "MultiHeadAttention": (
        "nn.MultiheadAttention", "mha", "attention", "self attention", "F.scaled_dot_product_attention",
        "注意力", "多頭注意力",
    ),
    "TransformerDecoder": ("nn.TransformerDecoder", "decoder", "cross attention", "transformer", "解碼器"),
    "TransformerEncoder": ("nn.TransformerEncoder", "encoder", "bert", "transformer", "編碼器"),
    # Utility
    "Concat": ("torch.cat", "cat", "torch.concat", "concatenate", "np.concatenate", "join", "串接"),
    "DecisionBoundary": ("decision regions", "classifier plot", "決策邊界"),
    "Embedding": ("nn.Embedding", "lookup table", "embed", "嵌入"),
    "Flatten": ("torch.flatten", "nn.Flatten", "flatten", "ravel", "展平"),
    "Linear": (
        "nn.Linear", "F.linear", "fc", "dense", "fully connected", "affine", "mlp", "全連接層", "線性層",
    ),
    "Print": ("print", "log", "debug", "console", "印出"),
    "PythonScript": ("python", "code", "script", "custom", "lambda", "程式碼"),
    "Reshape": ("torch.reshape", "view", "Tensor.view", "reshape", "np.reshape", "重塑"),
    "ScatterPlot2D": ("scatter", "plot", "plt.scatter", "散佈圖"),
    "Visualize": ("plot", "matplotlib", "histogram", "heatmap", "chart", "視覺化"),
    # VLA
    "PushWorldDemos": ("behavior cloning", "expert demos", "demonstrations", "示範資料"),
    "PushWorldEnv": ("push world", "environment", "robot", "推動環境"),
    "VLAActionEval": ("action eval", "behavior cloning eval", "動作評估"),
    "VLAModel": ("vision language action", "vla", "policy", "robot policy", "視覺語言動作模型"),
    "VLARollout": ("closed loop", "rollout", "success rate", "閉環評估"),
}


def node_keywords_for(qualified_name: str, cls: Any) -> list[str]:
    """The node's own ``KEYWORDS`` then the table's, without duplicates.

    Only a built-in node reads the table (a plugin's ``edu:Linear`` is not
    ``Linear``); ``getattr`` for the same reason the definition reads
    ``REQUIRES_PACK`` that way: a registry entry that never inherited
    ``BaseNode`` still lists.
    """
    own = getattr(cls, "KEYWORDS", ()) or ()
    table = NODE_KEYWORDS.get(qualified_name, ()) if ":" not in qualified_name else ()
    seen: set[str] = set()
    merged: list[str] = []
    for word in (*own, *table):
        if isinstance(word, str) and word.strip() and word not in seen:
            seen.add(word)
            merged.append(word)
    return merged
