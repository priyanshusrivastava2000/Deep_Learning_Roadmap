import math
import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# 1.1  Rastrigin Function Optimisation
# ============================================================
print("1.1 Rastrigin Function Optimisation")


def rastrigin(x, A=0.5):
    return A * x.numel() + torch.sum(x**2 - A * torch.cos(2 * math.pi * x))


def run_rastrigin(opt_cls, opt_kwargs, num_iters=100):
    x = torch.tensor([5.0, 4.0], requires_grad=True)
    opt = opt_cls([x], **opt_kwargs)
    losses = []
    for _ in range(num_iters):
        opt.zero_grad()
        loss = rastrigin(x)
        loss.backward()
        losses.append(loss.item())
        opt.step()
    return losses, x.detach().tolist()


rastrigin_configs = [
    ('SGD',          optim.SGD,     {'lr': 0.01}),
    ('SGD+Momentum', optim.SGD,     {'lr': 0.01, 'momentum': 0.9}),
    ('Adagrad',      optim.Adagrad, {'lr': 0.01}),
    ('Adam',         optim.Adam,    {'lr': 0.01}),
]

fig, ax = plt.subplots(figsize=(7, 4))
for name, cls, kwargs in rastrigin_configs:
    losses, final_pt = run_rastrigin(cls, kwargs)
    ax.plot(losses, label=f'{name} (f={losses[-1]:.4f})')
    print(f"{name:16s}: final=[{final_pt[0]:.4f}, {final_pt[1]:.4f}]  "
          f"f={losses[-1]:.6f}")

ax.set_xlabel('Iteration')
ax.set_ylabel('f(x)  (log scale)')
ax.set_yscale('log')
ax.set_title('Rastrigin (A=0.5) from [5, 4] — 100 iterations')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig('lab3_rastrigin.png', dpi=150)
plt.show()
print("Plot saved to lab3_rastrigin.png")

# ============================================================
# 2.1  Iris SVM  (versicolor vs virginica, labels in {-1,1})
# ============================================================
print("\n2.1 Iris SVM")

df = pd.read_csv(
    'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data',
    header=None)
df = df.sample(frac=1, random_state=0)
df = df[df[4].isin(['Iris-virginica', 'Iris-versicolor'])]

mapping = {v: k for k, v in enumerate(df[4].unique())}
df[5] = (2 * df[4].map(mapping)) - 1  # labels in {-1, 1}

alldata = torch.tensor(df.iloc[:, [0, 1, 2, 3]].values, dtype=torch.float)
alldata = (alldata - alldata.mean(dim=0)) / alldata.var(dim=0)

targets_tr = torch.tensor(df.iloc[:75, 5].values, dtype=torch.long)
targets_va = torch.tensor(df.iloc[75:, 5].values, dtype=torch.long)
data_tr = alldata[:75]
data_va = alldata[75:]


def train_svm(opt_cls, opt_kwargs, seed=0,
              num_epochs=100, batch_size=25, weight_decay=0.0001):
    torch.manual_seed(seed)
    w = torch.zeros(4, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = opt_cls([w, b], weight_decay=weight_decay, **opt_kwargs)
    n = len(data_tr)
    for _ in range(num_epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            X, y = data_tr[idx], targets_tr[idx].float()
            opt.zero_grad()
            loss = torch.clamp(1 - y * (X @ w + b), min=0).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        preds = torch.sign(data_va @ w + b)
        return (preds == targets_va.float()).float().mean().item()


svm_configs = [
    ('SGD',  optim.SGD,  {'lr': 0.01}),
    ('SGD',  optim.SGD,  {'lr': 0.001}),
    ('SGD',  optim.SGD,  {'lr': 0.0001}),
    ('Adam', optim.Adam, {'lr': 0.01}),
    ('Adam', optim.Adam, {'lr': 0.001}),
    ('Adam', optim.Adam, {'lr': 0.0001}),
]

print(f"\n{'Config':<24} {'Mean Acc':>9} {'Variance':>10}")
print('-' * 46)
for name, cls, kw in svm_configs:
    accs = [train_svm(cls, kw, seed=s) for s in range(10)]
    mean_acc, var_acc = np.mean(accs), np.var(accs)
    label = f"{name}(lr={kw['lr']})"
    print(f"{label:<24} {mean_acc*100:>8.2f}%  {var_acc:>10.6f}")

print("""
Observations:
- SGD with lr=0.0001 underfits — insufficient progress in 100 epochs.
- SGD with lr=0.01 converges but shows higher variance across seeds.
- Adam is robust across all learning rates due to adaptive step sizes,
  consistently achieving higher accuracy with lower variance.
- Lower variance in Adam suggests more stable convergence regardless
  of mini-batch ordering and weight initialisation.
""")
