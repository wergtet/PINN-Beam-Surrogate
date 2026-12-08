# PINN for Euler-Bernoulli Beam vs ANSYS FEM

## 📌 项目简介 (Overview)
本项目基于 **物理信息神经网络 (PINN)** 与 **DeepXDE/PyTorch** 框架，构建了悬臂梁变形的代理模型，并与传统有限元软件（ANSYS Mechanical）的仿真结果进行了基准对比。

项目旨在验证 PINN 在结合物理规律（PDE）与少量离散数据（FEM节点）时，重构连续位移场的高效性与准确性。

## 📊 结果展示 (Results)
下图为 PINN 预测的连续挠度曲线与 ANSYS 提取的离散节点数据的完美拟合：
![PINN vs ANSYS](result_comparison.png)

## ⚙️ 技术栈 (Tech Stack)
*   **科学计算**：Python (NumPy, Pandas)
*   **深度学习**：PyTorch, DeepXDE
*   **有限元分析**：ANSYS Mechanical (2D 静力学, Path 后处理)
*   **可视化**：Matplotlib

## 🚀 核心难点与解决方案 (Key Challenges)
1.  **物理先验与数据的冲突**：初始无量纲方程常数导致物理残差与观测数据产生较大偏差。通过理论推导真实梁的刚度 (EI) 与载荷 (q)，精准修正 PDE 常数。
2.  **联合损失平衡**：引入 `loss_weights` 动态加权策略，提升观测数据的惩罚权重，解决物理残差与数据冲突问题，使网络完美收敛。
3.  **数据管道清洗**：使用 Pandas 处理 ANSYS 导出的非标准 CSV，完成格式清洗与无量纲化归一，防止梯度爆炸。

## 💻 运行方式 (How to Run)
1. 克隆仓库：`git clone https://github.com/你的用户名/PINN-Beam-Surrogate.git`
2. 安装依赖：`pip install deepxde pandas matplotlib torch`
3. 运行脚本：`python pinn_beam.py`

## 👤 作者 (Author)
*   **姓名**：彭于晏
*   **求职意向**：AI 仿真算法工程师 / CAE 软件二次开发
