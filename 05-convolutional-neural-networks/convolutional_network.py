import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ---- Dataset ----
class MyDataset(Dataset):
    def __init__(self, size=5000, dim=40, random_offset=0):
        super().__init__()
        self.size = size
        self.dim = dim
        self.random_offset = random_offset

    def __getitem__(self, index):
        if index >= len(self):
            raise IndexError('{} index out of range'.format(self.__class__.__name__))
        rng_state = torch.get_rng_state()
        torch.manual_seed(index + self.random_offset)
        while True:
            img = torch.zeros(self.dim, self.dim)
            dx = torch.randint(-10, 10, (1,), dtype=torch.float)
            dy = torch.randint(-10, 10, (1,), dtype=torch.float)
            c  = torch.randint(-20, 20, (1,), dtype=torch.float)
            params = torch.cat((dy / dx, c))
            xy = torch.randint(0, img.shape[1], (20, 2), dtype=torch.float)
            xy[:, 1] = xy[:, 0] * params[0] + params[1]
            xy.round_()
            xy = xy[xy[:, 1] > 0]
            xy = xy[xy[:, 1] < self.dim]
            xy = xy[xy[:, 0] < self.dim]
            for i in range(xy.shape[0]):
                x, y = xy[i][0], self.dim - xy[i][1]
                img[int(y), int(x)] = 1
            if img.sum() > 2:
                break
        torch.set_rng_state(rng_state)
        return img.unsqueeze(0), params

    def __len__(self):
        return self.size

train_data = MyDataset()
val_data   = MyDataset(size=500, random_offset=33333)
test_data  = MyDataset(size=500, random_offset=99999)

train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
val_loader   = DataLoader(val_data,   batch_size=128, shuffle=False)
test_loader  = DataLoader(test_data,  batch_size=128, shuffle=False)

device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
criterion = nn.MSELoss()

def train_epoch(model, loader, optimizer):
    model.train()
    total, n = 0.0, 0
    for imgs, params in loader:
        imgs, params = imgs.to(device), params.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), params)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(imgs)
        n += len(imgs)
    return total / n

@torch.no_grad()
def eval_loss(model, loader):
    model.eval()
    total, n = 0.0, 0
    for imgs, params in loader:
        imgs, params = imgs.to(device), params.to(device)
        total += criterion(model(imgs), params).item() * len(imgs)
        n += len(imgs)
    return total / n

def run_training(model, tag, epochs=100):
    opt = optim.Adam(model.parameters())
    for epoch in range(1, epochs + 1):
        trl = train_epoch(model, train_loader, opt)
        if epoch % 10 == 0:
            vl = eval_loss(model, val_loader)
            print(f"  ep{epoch:3d}: train={trl:.4f}  val={vl:.4f}")
    test_l = eval_loss(model, test_loader)
    print(f"{tag}  =>  final test MSE: {test_l:.4f}\n")
    return test_l

# ============================================================
# Section 1.1 — Simple CNN Baseline
# ============================================================
class CNN1(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 48, 3, stride=1, padding=1),  # 48x40x40
            nn.ReLU(),
            nn.Flatten(),                               # 76,800
            nn.Linear(48 * 40 * 40, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )
    def forward(self, x): return self.net(x)

print("=== 1.1: Simple CNN Baseline ===")
test1 = run_training(CNN1().to(device), "CNN1")

# ============================================================
# Section 2.1 — CNN with Global Max Pooling
# ============================================================
class CNN2(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 48, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(48, 48, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d(1),   # 48x1x1
            nn.Flatten(),              # 48
            nn.Linear(48, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )
    def forward(self, x): return self.net(x)

print("=== 2.1: CNN with Global Max Pooling ===")
test2 = run_training(CNN2().to(device), "CNN2")

# ============================================================
# Section 3.1 — CNN with Coordinate Channels (CoordConv)
# ============================================================
class CNN3(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 48, 3, stride=1, padding=1),  # 3 input channels
            nn.ReLU(),
            nn.Conv2d(48, 48, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Linear(48, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        idxx = torch.repeat_interleave(
            torch.arange(-20, 20, dtype=torch.float).unsqueeze(0) / 40.0,
            repeats=40, dim=0).to(x.device)
        idxy = idxx.clone().t()
        idx  = torch.stack([idxx, idxy]).unsqueeze(0)
        idx  = torch.repeat_interleave(idx, repeats=x.shape[0], dim=0)
        x    = torch.cat([x, idx], dim=1)
        return self.net(x)

print("=== 3.1: CNN with Coordinate Channels ===")
test3 = run_training(CNN3().to(device), "CNN3")

print("Summary")
print(f"  CNN1 (baseline):    test MSE = {test1:.4f}")
print(f"  CNN2 (global pool): test MSE = {test2:.4f}")
print(f"  CNN3 (coord chan.): test MSE = {test3:.4f}")
