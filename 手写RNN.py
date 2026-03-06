# 导入PyTorch核心库，提供张量运算和深度学习的基础功能
import torch
# 导入PyTorch的神经网络模块，包含构建网络所需的层和激活函数等
import torch.nn as nn
# 导入PyTorch的优化器模块，用于模型训练时更新参数
import torch.optim as optim

# 定义一个简单的循环神经网络(RNN)类，继承自nn.Module（所有PyTorch网络的基类）
class SimpleRNN(nn.Module):
    # 初始化函数，定义网络的层和参数
    # input_size: 输入特征维度，默认10；hidden_size: 隐藏层维度，默认64；output_size: 输出维度，默认5
    def __init__(self, input_size=10, hidden_size=64, output_size=5):
        # 调用父类nn.Module的初始化函数，必须执行
        super(SimpleRNN, self).__init__()
        # 将隐藏层维度保存为类的属性，方便后续forward函数使用
        self.hidden_size = hidden_size

        # 1. 定义输入到隐藏层的线性变换层
        # 作用：替代RNN公式中的 W_xh（输入到隐藏层的权重） + b_h（隐藏层偏置）的一部分
        # 输入维度input_size，输出维度hidden_size，默认包含偏置项(bias=True)
        self.i2h = nn.Linear(input_size, hidden_size)

        # 2. 定义隐藏层到隐藏层的线性变换层
        # 作用：替代RNN公式中的 W_hh（隐藏层到自身的权重） + b_h（隐藏层偏置）的另一部分
        # 输入输出维度均为hidden_size，默认包含偏置项
        self.h2h = nn.Linear(hidden_size, hidden_size)

        # 3. 定义隐藏层到输出层的线性变换层
        # 作用：替代RNN公式中的 W_hy（隐藏层到输出层的权重） + b_y（输出层偏置）
        # 输入维度hidden_size，输出维度output_size，默认包含偏置项
        self.h2o = nn.Linear(hidden_size, output_size)

        # 注意：nn.Linear层默认设置bias=True，会自动学习偏置参数，因此无需单独定义b_h和b_y

    # 前向传播函数，定义RNN的计算逻辑，是模型的核心
    # 参数x: 输入张量，形状为 (batch_size, seq_len, input_size)
    #   - batch_size: 批次大小（一次处理的样本数）
    #   - seq_len: 序列长度（每个样本的时间步数量）
    #   - input_size: 每个时间步的输入特征维度
    # 返回output: 输出张量，形状为 (batch_size, seq_len, output_size)
    def forward(self, x):
        """
        参数:
        x (tensor): 输入数据，形状为 (batch_size, seq_len, input_size)

        返回:
        output (tensor): 输出数据，形状为 (batch_size, seq_len, output_size)
        """
        # 获取输入张量的维度信息：batch_size(批次大小)、seq_len(序列长度)、最后一维用_忽略（即input_size）
        batch_size, seq_len, _ = x.size()

        # 初始化隐藏状态h_0，形状为 (batch_size, hidden_size)，初始值全为0
        # .to(x.device)：确保隐藏状态和输入数据在同一计算设备（CPU/GPU），避免设备不匹配报错
        hidden = torch.zeros(batch_size, self.hidden_size).to(x.device)

        # 创建空列表，用于存储每个时间步的输出结果
        outputs = []

        # 遍历每个时间步t，逐个处理序列中的输入
        for t in range(seq_len):
            # 提取第t个时间步的输入，形状为 (batch_size, input_size)
            # x[:, t, :]：所有样本、第t个时间步、所有输入特征
            x_t = x[:, t, :]

            # 计算当前时间步的隐藏状态h_t
            # RNN核心公式：h_t = tanh(W_ih * x_t + b_ih + W_hh * h_{t-1} + b_hh)
            # self.i2h(x_t)：计算 W_ih*x_t + b_ih
            # self.h2h(hidden)：计算 W_hh*h_{t-1} + b_hh（hidden是上一时间步的隐藏状态）
            # torch.tanh()：应用tanh激活函数，将隐藏状态限制在(-1, 1)之间
            hidden = torch.tanh(self.i2h(x_t) + self.h2h(hidden))

            # 计算当前时间步的输出y_t
            # 公式：y_t = W_ho * h_t + b_ho
            # self.h2o(hidden)：用当前隐藏状态h_t计算输出，形状为 (batch_size, output_size)
            output_t = self.h2o(hidden)

            # 将当前时间步的输出添加到outputs列表中
            outputs.append(output_t)

        # 将列表中的各时间步输出拼接成张量，dim=1指定在序列长度维度拼接
        # 拼接后形状为 (batch_size, seq_len, output_size)，与输入的序列维度对应
        outputs = torch.stack(outputs, dim=1)
        # 返回最终的输出张量
        return outputs

# 实例化SimpleRNN模型，使用默认参数(input_size=10, hidden_size=64, output_size=5)
model=SimpleRNN()
# 生成随机输入张量，模拟真实数据
# torch.randn()：生成标准正态分布的随机数，形状为 (64, 20, 10)
#   - 64: batch_size，一次处理64个样本
#   - 20: seq_len，每个样本有20个时间步
#   - 10: input_size，每个时间步有10个输入特征
x=torch.randn(64, 20, 10)
# 调用模型前向传播，输出结果并打印其形状，验证输出维度是否符合预期
# 预期输出形状：(64, 20, 5) → (batch_size, seq_len, output_size)
print(model(x).shape)