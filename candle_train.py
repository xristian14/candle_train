import os, glob, zipfile, time
import struct
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from numba import njit, prange

# ---------------- НАСТРОЙКИ ----------------
SYMBOL = "BTCUSDT"
RAW_DIR = rf"E:\BinanceData\{SYMBOL}_aggTrades"
TMP_DIR = rf"E:\BinanceData\tmp"
K = 20                  # примеров на направление, всего 2K = 40 на свечу
VAL_FROM = "2026-01"    # месяцы >= этого идут в проверку (по времени)
MAX_CANDLES = None      # для пробы: 20000 (свечей на месяц). None = все
SEED = 42
EPOCHS = 200
BATCH = 131072
LR = 5e-3

os.makedirs(TMP_DIR, exist_ok=True)


# ---------------- СВЕЧИ И МЕТКИ ----------------
@njit(parallel=True, cache=True)
def build(prices, starts, ends, e_n, x_n):
    """
    prices[starts[i]:ends[i]] - реальные сделки свечи i по порядку.
    e_n, x_n - цена входа и выхода в долях диапазона свечи (0 = low, 1 = high).
    Метка y = 1, если после входа (пересечение e) цена пересекла x.
    Лонг: x > e, шорт: x < e (это задано при генерации пар).
    """
    nC, k = e_n.shape
    y = np.zeros((nC, k), np.uint8)
    o = np.empty(nC, np.float32)
    c = np.empty(nC, np.float32)
    rng = np.empty(nC, np.float64)
    for ci in prange(nC):
        s = starts[ci]
        t = ends[ci]
        lo = prices[s]
        hi = prices[s]
        for i in range(s, t):
            p = prices[i]
            if p < lo:
                lo = p
            if p > hi:
                hi = p
        r = hi - lo
        rng[ci] = r
        if r <= 0.0:
            o[ci] = 0.5
            c[ci] = 0.5
            continue
        o[ci] = (prices[s] - lo) / r
        c[ci] = (prices[t - 1] - lo) / r
        for j in range(k):
            e = lo + e_n[ci, j] * r
            x = lo + x_n[ci, j] * r
            entered = False
            prev = prices[s]
            for i in range(s + 1, t):
                p = prices[i]
                if not entered:
                    if (prev - e) * (p - e) < 0.0:       # цена пересекла e: вход
                        entered = True
                        # оба уровня внутри одного отрезка между сделками:
                        # порядок определяется направлением движения
                        if (prev - x) * (p - x) < 0.0:
                            if (p > prev) == (e < x):    # e пройден раньше x
                                y[ci, j] = 1
                                break
                else:
                    if (prev - x) * (p - x) < 0.0:       # цена пересекла x: выход
                        y[ci, j] = 1
                        break
                prev = p
    return o, c, rng, y


def load_prices(zip_path):
    """Читает из zip цены и время сделок (в порядке времени)."""
    with zipfile.ZipFile(zip_path) as zf:
        name = zf.namelist()[0]
        zf.extract(name, TMP_DIR)
    csv_path = os.path.join(TMP_DIR, name)
    with open(csv_path, "r") as f:
        has_header = "agg_trade_id" in f.readline()
    df = pl.read_csv(csv_path, has_header=has_header, columns=[1, 5])
    df.columns = ["price", "time"]
    df = df.with_columns(pl.col("price").cast(pl.Float64),
                         pl.col("time").cast(pl.Int64))
    os.remove(csv_path)
    return df["price"].to_numpy(), df["time"].to_numpy()


def month_rows(zip_path, gen):
    prices, times = load_prices(zip_path)

    # границы 3-минутных свечей в общем массиве цен
    cid = times // 180_000
    cuts = np.flatnonzero(np.diff(cid)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [len(prices)]))
    if MAX_CANDLES:
        starts, ends = starts[:MAX_CANDLES], ends[:MAX_CANDLES]
    nC = len(starts)

    # пара (вход, выход) равномерно по допустимой области
    u = gen.uniform(0.001, 0.999, (nC, 2 * K, 2))
    lo_p = u.min(axis=2)
    hi_p = u.max(axis=2)

    e_n = np.empty((nC, 2 * K))
    x_n = np.empty((nC, 2 * K))

    # Лонг: выход выше входа
    e_n[:, :K] = lo_p[:, :K]
    x_n[:, :K] = hi_p[:, :K]

    # Шорт: выход ниже входа
    e_n[:, K:] = hi_p[:, K:]
    x_n[:, K:] = lo_p[:, K:]
    d = np.concatenate([np.zeros(K, np.float32), np.ones(K, np.float32)])

    o, c, rng, y = build(prices, starts, ends, e_n, x_n)
    ok = rng > 0
    n = int(ok.sum())

    # строки: o, c, e, x, d, |x-e|, y
    arr = np.empty((n * 2 * K, 7), np.float32)
    arr[:, 0] = np.repeat(o[ok], 2 * K)
    arr[:, 1] = np.repeat(c[ok], 2 * K)
    arr[:, 2] = e_n[ok].ravel()
    arr[:, 3] = x_n[ok].ravel()
    arr[:, 4] = np.tile(d, n)
    arr[:, 5] = np.abs(arr[:, 3] - arr[:, 2])
    arr[:, 6] = y[ok].ravel()
    return arr, n


def build_dataset():
    gen = np.random.default_rng(SEED)
    chunks, names, total_c = [], [], 0
    for zp in sorted(glob.glob(os.path.join(RAW_DIR, f"{SYMBOL}-aggTrades-*.zip"))):
        ym = os.path.basename(zp).split("aggTrades-")[1][:-4]
        t0 = time.time()
        arr, n = month_rows(zp, gen)
        chunks.append(arr)
        names.append(ym)
        total_c += n
        long_y = arr[arr[:, 4] == 0, 6].mean()
        short_y = arr[arr[:, 4] == 1, 6].mean()
        print(f"[{ym}] свечей {n}, строк {len(arr)}, "
              f"y=1 лонг {long_y:.3f}, шорт {short_y:.3f}, {time.time() - t0:.0f} с")

    train_parts = [a for a, m in zip(chunks, names) if m < VAL_FROM]
    val_parts = [a for a, m in zip(chunks, names) if m >= VAL_FROM]
    del chunks
    train = np.concatenate(train_parts)
    val = np.concatenate(val_parts) if val_parts else train[:0]
    print(f"\nВсего свечей: {total_c}. Обучение: {len(train)} строк, "
          f"проверка: {len(val)} строк.")
    return torch.from_numpy(train), torch.from_numpy(val)


# ---------------- МОДЕЛИ ----------------
def make_net(hidden):
    layers, n_in = [], 6
    for h in hidden:
        layers += [nn.Linear(n_in, h), nn.ReLU()]
        n_in = h
    layers += [nn.Linear(n_in, 1)]   # логит; сигмоида применяется в потере и при предсказании
    return nn.Sequential(*layers)


@torch.no_grad()
def evaluate(net, data, dev):
    net.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    tot, correct = 0.0, 0
    for i in range(0, len(data), 1_000_000):
        b = data[i:i + 1_000_000].to(dev)
        z = net(b[:, :6]).squeeze(1)
        tot += loss_fn(z, b[:, 6]).item()
        correct += ((z > 0).float() == b[:, 6]).sum().item()
    return tot / len(data), correct / len(data)


def train_net(name, hidden, train, val, dev):
    torch.manual_seed(SEED)
    net = make_net(hidden).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    loss_fn = nn.BCEWithLogitsLoss()
    data = train.to(dev) if dev.type == "cuda" else train
    n_par = sum(p.numel() for p in net.parameters())
    print(f"\n=== {name}: параметров {n_par} ===")
    for ep in range(1, EPOCHS + 1):
        net.train()
        perm = torch.randperm(len(data), device=data.device)
        run, cnt, t0 = 0.0, 0, time.time()
        for i in range(0, len(data), BATCH):
            b = data[perm[i:i + BATCH]].to(dev)
            z = net(b[:, :6]).squeeze(1)
            loss = loss_fn(z, b[:, 6])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += loss.item() * len(b)
            cnt += len(b)
        sched.step()
        if len(val):
            vl, va = evaluate(net, val, dev)
        else:
            vl, va = float("nan"), float("nan")
        print(f"эпоха {ep}/{EPOCHS}: train logloss {run / cnt:.4f} | "
              f"val logloss {vl:.4f}, accuracy {va:.4f} | {time.time() - t0:.0f} с")
    return net


# ---------------- ВЫВОД ----------------
@torch.no_grad()
def predict(net, dev, o, c, e, x, d):
    net.eval()
    inp = torch.tensor([[o, c, e, x, d, abs(x - e)]], dtype=torch.float32, device=dev)
    return torch.sigmoid(net(inp)).item()


SCENARIOS = [
    # (описание, o, c, e, x, d)   лонг: x > e, шорт: x < e
    ("растущая, лонг, выход рядом со входом",   0.10, 0.90, 0.40, 0.45, 0),
    ("растущая, лонг, тейк у максимума",        0.10, 0.90, 0.30, 0.95, 0),
    ("падающая, лонг, тейк у максимума",        0.90, 0.10, 0.30, 0.95, 0),
    ("растущая, шорт, тейк у минимума",         0.10, 0.90, 0.70, 0.05, 1),
    ("падающая, шорт, тейк у минимума",         0.90, 0.10, 0.70, 0.05, 1),
    ("падающая, шорт, выход рядом со входом",   0.90, 0.10, 0.50, 0.45, 1),
    ("доджи, вход 0.5, выход 0.8, лонг",        0.50, 0.50, 0.50, 0.80, 0),
    ("доджи, вход 0.5, выход 0.2, шорт",        0.50, 0.50, 0.50, 0.20, 1),
    ("лонг: вход у минимума, выход у максимума", 0.50, 0.50, 0.05, 0.95, 0),
    ("шорт: вход у максимума, выход у минимума", 0.50, 0.50, 0.95, 0.05, 1),
    ("лонг: выход почти равен входу",           0.30, 0.70, 0.50, 0.51, 0),
]


def show(nets, dev):
    print("\n=== Примеры предсказаний (вероятность выхода) ===")
    names = list(nets)
    print(f"{'сценарий':44s} {'o':>5} {'c':>5} {'e':>5} {'x':>5} {'d':>2} | " +
          " | ".join(f"{n:>9}" for n in names))
    for desc, o, c, e, x, d in SCENARIOS:
        ps = [predict(nets[n], dev, o, c, e, x, d) for n in names]
        print(f"{desc:44s} {o:5.2f} {c:5.2f} {e:5.2f} {x:5.2f} {d:2d} | " +
              " | ".join(f"{p:9.3f}" for p in ps))


def export(net, path):
    """Бинарный формат: int32 число слоёв; для каждого слоя int32 out, int32 in,
    затем float32 W (построчно, out*in), float32 b (out)."""
    linear = [m for m in net if isinstance(m, nn.Linear)]
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(linear)))
        for m in linear:
            W = m.weight.detach().cpu().numpy().astype("<f4")   # (out, in)
            b = m.bias.detach().cpu().numpy().astype("<f4")
            f.write(struct.pack("<ii", W.shape[0], W.shape[1]))
            f.write(W.tobytes(order="C"))
            f.write(b.tobytes())


import sys

class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
    def flush(self):
        for st in self.streams:
            st.flush()

log = open(f"log_{time.strftime('%Y%m%d_%H%M%S')}.txt", "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, log)
sys.stderr = sys.stdout


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", dev)

    train, val = build_dataset()

    # базовый уровень: всегда предсказывать среднюю долю y=1
    p = train[:, 6].mean().item()
    print(f"Доля y=1 в обучении: {p:.4f}")
    if len(val):
        yv = val[:, 6]
        base = -(yv * np.log(p) + (1 - yv) * np.log(1 - p)).mean().item()
        print(f"Logloss константы на проверке: {base:.4f} (сеть должна быть ниже)")

    ARCHS = [[8], [8, 4], [16, 8]]   # единственное место, где задаются слои
    nets = {}
    for hidden in ARCHS:
        name = "-".join(map(str, [6, *hidden, 1]))   # [6, 3] -> "6-6-3-1"
        nets[name] = train_net(name, hidden, train, val, dev)

    show(nets, dev)
    for n, net in nets.items():
        export(net, f"mlp_{n}.bin")
    print("\nВеса сохранены")