import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ---- Data ----
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_data = datasets.MNIST('./data', train=True,  download=True, transform=transform)
test_data  = datasets.MNIST('./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=256, shuffle=True)
test_loader  = DataLoader(test_data,  batch_size=1000, shuffle=False)

# ---- Model ----
class MLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 10)
        )
    def forward(self, x):
        return self.net(x)

# ---- Train / Eval ----
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += logits.argmax(1).eq(y).sum().item()
        n += len(y)
    return total_loss / n, correct / n

@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        correct += logits.argmax(1).eq(y).sum().item()
        n += len(y)
    return total_loss / n, correct / n

# ---- Experiment ----
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
criterion = nn.CrossEntropyLoss()

hidden_sizes = [16, 128, 1024, 8192, 65536]
num_epochs   = 20
results      = {}

for h in hidden_sizes:
    params = 784 * h + h + h * 10 + 10
    print(f"\nh={h:6d}  ({params:,} parameters)")
    model = MLP(h).to(device)
    opt   = optim.Adam(model.parameters(), lr=1e-3)
    tr_losses, te_losses, tr_accs, te_accs = [], [], [], []

    for epoch in range(1, num_epochs + 1):
        trl, tra = train_epoch(model, train_loader, criterion, opt, device)
        tel, tea = eval_epoch(model,  test_loader,  criterion,     device)
        tr_losses.append(trl); te_losses.append(tel)
        tr_accs.append(tra);   te_accs.append(tea)
        print(f"  ep{epoch:2d}: train {tra*100:.2f}%/{trl:.4f}  "
              f"test {tea*100:.2f}%/{tel:.4f}")

    results[h] = (tr_losses, te_losses, tr_accs, te_accs)
    print(f"  Final train={tra*100:.2f}%  test={tea*100:.2f}%  "
          f"gap={( tra - tea)*100:.2f}pp")

# ---- Plot ----
colours = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
eps = range(1, num_epochs + 1)

for (h, (trl, tel, tra, tea)), col in zip(results.items(), colours):
    lbl = f'h={h}'
    ax1.plot(eps, trl, '-',  color=col, label=f'{lbl} train')
    ax1.plot(eps, tel, '--', color=col, label=f'{lbl} test')
    ax2.plot(eps, [a * 100 for a in tra], '-',  color=col, label=f'{lbl} train')
    ax2.plot(eps, [a * 100 for a in tea], '--', color=col, label=f'{lbl} test')

ax1.set_xlabel('Epoch'); ax1.set_ylabel('Cross-entropy loss')
ax1.set_title('Loss vs Epoch'); ax1.legend(fontsize=6, ncol=2)
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Accuracy vs Epoch'); ax2.legend(fontsize=6, ncol=2)

plt.tight_layout()
plt.savefig('lab4_mnist_curves.png', dpi=150)
plt.show()
print("Plot saved to lab4_mnist_curves.png")
