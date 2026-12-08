import deepxde as dde
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ================= 1. 读取并处理真实 ANSYS 数据 =================
print("正在读取 ANSYS 数据...")
csv_filename = 'ansys_data.csv' # 确保你的文件名和这个一致

try:
    df = pd.read_csv(csv_filename, header=None) 
    
    # 根据你的截图：从第二行开始抓取 B 列 (index 1) 和 C 列 (index 2)
    x_real = df.iloc[1:, 1].astype(float).values  
    y_real = df.iloc[1:, 2].astype(float).values  
    
    print(f"成功读取 {len(x_real)} 个数据点。")
    print(f"X 范围: {x_real.min()} 到 {x_real.max()} mm")
    print(f"Y 范围: {y_real.min()} 到 {y_real.max()} mm")
    
except Exception as e:
    print(f"❌ 读取文件出错！错误信息：{e}")
    exit()

# 归一化
L_scale = x_real.max() if x_real.max() > 0 else 1000.0
y_scale = 0.01 

fem_x = (x_real / L_scale).reshape(-1, 1)
fem_y_normalized = (y_real / y_scale).reshape(-1, 1)

# ================= 2. 定义 PINN 物理模型 =================
geom = dde.geometry.Interval(0, 1)

def pde(x, y):
    dy_xx = dde.grad.hessian(y, x)      
    dy_xxxx = dde.grad.hessian(dy_xx, x) 
    # 修改点 1：把 1.0 改成 6.0，对应你真实的物理弯曲程度
    return dy_xxxx + 6.0 

# 边界条件
def boundary_l(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0], 0)
def boundary_r(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0], 1)

bc1 = dde.icbc.DirichletBC(geom, lambda x: 0, boundary_l)      
bc2 = dde.icbc.NeumannBC(geom, lambda x: 0, boundary_l)        
bc3 = dde.icbc.OperatorBC(geom, lambda x, y, _: dde.grad.hessian(y, x), boundary_r) 
bc4 = dde.icbc.OperatorBC(geom, lambda x, y, _: dde.grad.jacobian(dde.grad.hessian(y, x), x), boundary_r) 

# 观测点约束
observe_bc = dde.icbc.PointSetBC(fem_x, fem_y_normalized, component=0)

data = dde.data.PDE(
    geom, pde, [bc1, bc2, bc3, bc4, observe_bc],
    num_domain=50, num_boundary=2, num_test=100
)

# ================= 3. 构建网络并训练 =================
net = dde.nn.FNN([1] + [20] * 3 + [1], "tanh", "Glorot uniform")
model = dde.Model(data, net)

# 修改点 2：增加了 loss_weights，让网络稍微更重视你的数据点 [PDE, 边1, 边2, 边3, 边4, 数据]
model.compile("adam", lr=0.001, loss_weights=[1, 1, 1, 1, 1, 10])

print("开始训练 PINN 模型 (约需 30-60 秒)...")
model.train(iterations=10000)

# ================= 4. 预测与绘图 =================
print("训练完成，正在生成对比图...")
x_test = np.linspace(0, 1, 200).reshape(-1, 1)
y_pred_normalized = model.predict(x_test)

y_pred_real = y_pred_normalized * y_scale

plt.figure(figsize=(10, 6))
plt.plot(x_test * L_scale, y_pred_real, 'g--', label='PINN Prediction', linewidth=2.5)
plt.scatter(x_real, y_real, color='red', label='ANSYS FEM Data (Truth)', zorder=5, s=30)

plt.xlabel('Position x (mm)', fontsize=12)
plt.ylabel('Displacement u_y (mm)', fontsize=12)
plt.title('PINN vs ANSYS FEM Data (Cantilever Beam)', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()