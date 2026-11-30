/**
 * Traditional Chinese for the presets the backend ships (#684), keyed by
 * `preset_name`.
 *
 * The key is the preset's handle -- the palette's drag payload, a saved graph
 * and the Presets tab all key on it -- so it stays English. `name` is only
 * what the palette and quick search display, with the English beside it. A preset with no entry here, one a
 * user saved or a plugin ships, shows its own description.
 */
const zhTW: Record<string, { name?: string; description?: string }> = {
  'LSTM Sequence': {
    name: 'LSTM 序列模型',
    description: 'LSTM 層後接活化函數。適合文字分類、時間序列等序列建模任務。',
  },
  'Simple CNN Classifier': {
    name: '簡單 CNN 分類器',
    description:
      '基本的 CNN 分類器：Conv2d -> ReLU -> MaxPool2d -> Conv2d -> ReLU -> MaxPool2d。適合 MNIST 這類影像分類任務。',
  },
  'Training Pipeline': {
    name: '訓練流程',
    description:
      '完整的訓練流程：Dataset -> DataLoader -> Loss -> Optimizer -> TrainingLoop。接上模型即可開始訓練。',
  },
};

export default zhTW;
