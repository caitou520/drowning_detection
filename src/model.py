import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops

class DrowningDetector(nn.Cell):
    """溺水检测模型：LSTM处理时序关键点"""
    def __init__(self, input_dim=34, hidden_dim=64, num_layers=2, num_classes=3, seq_len=30):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        
        # LSTM时序特征提取（batch_first=True：输入形状为[batch, seq_len, input_dim]）
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.5,  # 防止过拟合
            bidirectional=False  # 单向LSTM足够捕捉时序
        )
        
        # 分类头（从LSTM最后一步输出映射到3类）
        self.classifier = nn.SequentialCell([
            nn.Dense(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Dense(32, num_classes)
        ])
    
    def construct(self, x):
        """前向传播：x → LSTM → 分类"""
        # x: [batch, seq_len, input_dim] → LSTM输出: [batch, seq_len, hidden_dim]
        lstm_out, _ = self.lstm(x)
        # 取最后一步输出（时序特征的最终表示）
        last_step_out = lstm_out[:, -1, :]  # [batch, hidden_dim]
        # 分类预测
        logits = self.classifier(last_step_out)  # [batch, num_classes]
        return logits

# 注意：以下函数需要正确缩进
def get_loss_and_optimizer(model, lr=1e-3):
    """配置损失函数（交叉熵）和优化器（Adam）"""
    # 交叉熵损失（适配多分类，自动处理one-hot标签）
    loss_fn = nn.CrossEntropyLoss(
        weight=ms.Tensor([1.0, 1.2, 1.5], ms.float32)  # 溺水样本权重更高（重点关注）
    )
    
    # Adam优化器（带权重衰减防止过拟合）
    optimizer = nn.Adam(
        params=model.trainable_params(),
        learning_rate=lr,
        weight_decay=1e-4  # L2正则化
    )
    
    return loss_fn, optimizer

# 测试模型结构
if __name__ == "__main__":
    model = DrowningDetector()
    dummy_input = ms.Tensor(np.random.randn(8, 30, 34), ms.float32)  # 模拟批次数据
    output = model(dummy_input)
    print("模型输出形状:", output.shape)  # 预期: (8, 3) → (批次, 类别数)