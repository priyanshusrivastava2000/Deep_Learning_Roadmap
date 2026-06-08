import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
from torchvision.datasets.utils import download_url
import random
import io
import matplotlib.pyplot as plt

torch.manual_seed(0)

# ---- Dataset ----
class CodeDataset(Dataset):
    def __init__(self):
        download_url('https://github.com/ecs-vlc/COMP6248/raw/master/exercises/lab7/dataset.txt',
                     '.', 'dataset.txt', None)
        with io.open('dataset.txt', 'r') as f:
            self.data = f.readlines()

        self.PAD = '_'; self.SOS = '^'; self.EOS = '$'
        self.PAD_IDX = 0

        self.alphabet = list('_^$abcdefghijklmnopqrstuvwxyz ')
        self.alphabet_indices = {c: i for i, c in enumerate(self.alphabet)}
        self.indices_alphabet = {i: c for i, c in enumerate(self.alphabet)}

        self.morsebet = '_^$.- /'
        self.morse_indices = {c: i for i, c in enumerate(self.morsebet)}
        self.indices_morse = {i: c for i, c in enumerate(self.morsebet)}

    def encode_alpha(self, inp):
        x = torch.zeros(len(inp), dtype=torch.long)
        for t, char in enumerate(inp):
            x[t] = self.alphabet_indices[char]
        return x

    def decode_alpha(self, ten):
        return ''.join(self.indices_alphabet[v.item()] for v in ten.view(-1))

    def encode_morse(self, inp):
        x = torch.zeros(len(inp), dtype=torch.long)
        for t, char in enumerate(inp):
            x[t] = self.morse_indices[char]
        return x

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        inp, out = self.data[i].strip().split('|')
        x = self.encode_morse(inp)
        y = self.encode_alpha(out[::-1])
        return x, y

def pad_collate(batch):
    data = pad_sequence([item[0] for item in batch])
    targets = pad_sequence([item[1] for item in batch])
    return data, targets

ds = CodeDataset()
tr, va = random_split(ds, [len(ds) - len(ds) // 3, len(ds) // 3])
trainloader = DataLoader(tr, batch_size=1024, shuffle=True,  collate_fn=pad_collate)
valloader   = DataLoader(va, batch_size=1024, shuffle=False, collate_fn=pad_collate)

# ---- Model ----
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.LSTM(emb_dim, hid_dim)

    def forward(self, src):
        embedded = self.embedding(src)          # [src_len, batch, emb_dim]
        _, (hidden, cell) = self.rnn(embedded)  # ignore sequence outputs
        return hidden, cell

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim):
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.LSTM(emb_dim, hid_dim)
        self.fc_out = nn.Linear(hid_dim, output_dim)

    def forward(self, input, hidden, cell):
        input = input.unsqueeze(0)
        embedded = self.embedding(input)
        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        prediction = self.fc_out(output.squeeze(0))
        return prediction, hidden, cell

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, trg=None, teacher_forcing_ratio=0.5, maxlen=5, padding_idx=0):
        batch_size = src.shape[1]
        trg_len = trg.shape[0] if trg is not None else maxlen
        outputs = torch.zeros(trg_len, batch_size, self.decoder.output_dim).to(src.device)
        hidden, cell = self.encoder(src)
        input = torch.zeros(batch_size, dtype=torch.long, device=src.device)
        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(input, hidden, cell)
            outputs[t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input = trg[t] if (teacher_force and trg is not None) else top1
        return outputs

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

enc   = Encoder(len(ds.morsebet), 128, 256)
dec   = Decoder(len(ds.alphabet), 128, 256)
model = Seq2Seq(enc, dec).to(device)

# ---- Training ----
criterion = nn.CrossEntropyLoss(ignore_index=ds.PAD_IDX)
optimizer = optim.Adam(model.parameters())

train_losses, val_losses = [], []

for epoch in range(1, 11):
    # train
    model.train()
    total, n = 0.0, 0
    for x, y in trainloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(x, y, padding_idx=ds.PAD_IDX)
        pred_dim = pred.shape[-1]
        loss = criterion(pred[1:].view(-1, pred_dim), y[1:].view(-1))
        loss.backward()
        optimizer.step()
        total += loss.item() * x.shape[1]; n += x.shape[1]
    train_losses.append(total / n)

    # validate
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in valloader:
            x, y = x.to(device), y.to(device)
            pred = model(x, y, teacher_forcing_ratio=0, padding_idx=ds.PAD_IDX)
            pred_dim = pred.shape[-1]
            loss = criterion(pred[1:].view(-1, pred_dim), y[1:].view(-1))
            total += loss.item() * x.shape[1]; n += x.shape[1]
    val_losses.append(total / n)
    print(f"Epoch {epoch:2d}  train={train_losses[-1]:.4f}  val={val_losses[-1]:.4f}")

# ---- Loss curves ----
plt.figure(figsize=(6, 4))
plt.plot(range(1, 11), train_losses, label='Train')
plt.plot(range(1, 11), val_losses,   label='Val')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.title('Seq2Seq Training Loss (Morse → English)')
plt.legend(); plt.tight_layout()
plt.savefig('lab7_loss_curves.png', dpi=150)
plt.show()
print("Saved lab7_loss_curves.png")

# ---- Decode ----
model.eval()
pred_dim = len(ds.alphabet)

def decode(code):
    out = ''
    for chunk in code.split('-'):
        num = ds.encode_morse('^-' + chunk + '-$').unsqueeze(1).to(device)
        pred = model(num, maxlen=2)
        pred = pred[1:].view(-1, pred_dim).argmax(-1)
        out += ds.decode_alpha(pred.cpu())
    return out

print("\n--- Decode examples ---")
examples = [
    '.... . .-.. .-.. ---',          # hello
    '.-- --- .-. .-.. -.. / ... . -.-. .-. . -',  # world secret
    '... --- ...',                   # sos
]
for ex in examples:
    print(f"  Morse: {ex}")
    print(f"  Decoded: {decode(ex)}\n")
