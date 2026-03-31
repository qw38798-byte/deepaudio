# minimal_distributed_test.py
import os
os.environ["NCCL_DEBUG"] = "INFO"  # 告诉 NCCL 把详细过程打印出来
os.environ["NCCL_P2P_DISABLE"] = "1"
# ... 你的其他代码
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy

# 设置浮点精度（可选，加速训练）
torch.set_float32_matmul_precision('medium')

class SimpleModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(28*28, 10)  # 类似MNIST输入输出

    def forward(self, x):
        return self.linear(x.view(x.size(0), -1))

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        self.log('train_loss', loss, sync_dist=True)  # 跨进程同步日志
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)

def generate_random_dataset(num_samples=256, batch_size=32):
    """生成随机数据模拟MNIST"""
    X = torch.randn(num_samples, 28, 28)
    y = torch.randint(0, 10, (num_samples,))
    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size)

if __name__ == '__main__':
    # 关键：必须放在 __main__ 中，避免子进程递归执行
    model = SimpleModel()
    train_loader = generate_random_dataset()

    # 分布式配置
    trainer = pl.Trainer(
        accelerator='gpu',          # 使用GPU
        devices=2,                  # 使用2块GPU（可修改）
        # strategy=DDPStrategy(process_group_backend='gloo'),  # 关键参数
        max_epochs=2,                # 仅跑2个epoch测试
        log_every_n_steps=1,         # 每个step都打印日志
        enable_progress_bar=True,     # 显示进度条
    )

    trainer.fit(model, train_loader)