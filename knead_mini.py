"""Knead-mini: HSMN-Knead3 の「読み取り」の考え方を小さく書き直した学習用デモ。

本体(Scratch版)のコード・重み・辞典・返事の文は含みません。
標準ライブラリだけで動きます:  python knead_mini.py

流れ: 文を単語に区切る → 後ろから1語ずつ読む(入力依存の対角SSM) → 2層MLPで各語の役を判定
"""
import math
import random

ROLES = ["ふつう", "良い気持ち", "悪い気持ち", "打ち消し"]

# ---- 学習用の小さなデータ(このデモ専用に作ったもの) -------------------
THINGS = "テスト ゲーム 勉強 部活 料理 散歩 映画 宿題".split()
GOOD = "楽しく うれしく 面白く 気持ちよく".split()
BAD = "つらく 悲しく 苦しく 寂しく".split()
NEG = ["ない", "なかった"]
END = ["", "な", "よ"]
FILL = ["今日", "は", "の", "が", "けど", "た", "て", "。", "、", "とても", "ちょっと"]

VOCAB = sorted(set(THINGS + GOOD + BAD + NEG + [e for e in END if e] + FILL + ["なった"]))
ID = {w: i + 1 for i, w in enumerate(VOCAB)}  # 0 は知らない単語


def clause(rng):
    """「テスト は とても 楽しく なかった」のような一区切りと、各語の正解の役を作る"""
    feel_good = rng.random() < 0.5
    feel = rng.choice(GOOD if feel_good else BAD)
    negated = rng.random() < 0.5
    role = 3 if negated else (1 if feel_good else 2)
    out = [(rng.choice(THINGS), 0), (rng.choice(["は", "が"]), 0)]
    if rng.random() < 0.4:
        out.append((rng.choice(["とても", "ちょっと", "今日"]), 0))
    out.append((feel, role))
    out.append((rng.choice(NEG), 0) if negated else ("なった", 0))
    return out


def sentence(rng):
    s = clause(rng)
    if rng.random() < 0.4:
        s += [("けど", 0)] + clause(rng)
    e = rng.choice(END)
    if e:
        s.append((e, 0))
    return s


def tokenize(text):
    """辞書の中でいちばん長く一致する単語を、前から順に切り出す"""
    words, p = [], 0
    while p < len(text):
        for n in range(8, 0, -1):
            if text[p:p + n] in ID:
                words.append(text[p:p + n])
                p += len(text[p:p + n])
                break
        else:
            words.append(text[p])
            p += 1
    return words


# ---- モデル ---------------------------------------------------------
D, H = 8, 16  # 状態の次元数、隠れ層の大きさ


def rand(n, s):
    return [random.gauss(0, s) for _ in range(n)]


class Model:
    def __init__(self):
        v = len(VOCAB) + 1
        self.E = [rand(D, 0.5) for _ in range(v)]        # 単語の特徴 x
        self.A = [rand(D, 0.5) for _ in range(v)]        # 単語ごとのゲート(どれだけ前の状態を残すか)
        self.W1 = [rand(4 * D, 0.2) for _ in range(H)]
        self.b1 = [0.1] * H
        self.W2 = [rand(H, 0.2) for _ in ROLES]
        self.b2 = [0.0] * len(ROLES)

    def params(self):
        return self.E + self.A + self.W1 + [self.b1] + self.W2 + [self.b2]

    def forward(self, ids):
        """後ろの語から順に読む。後ろに「ない」があることが、前の語を読むときに分かる"""
        h = [0.0] * D
        steps = []
        for t in range(len(ids) - 1, -1, -1):
            w = ids[t]
            x = self.E[w]
            g = [1 / (1 + math.exp(-a)) for a in self.A[w]]
            prev = h
            h = [g[i] * prev[i] + (1 - g[i]) * x[i] for i in range(D)]   # 対角SSM
            z = x + prev + h + [x[i] * prev[i] for i in range(D)]
            q = [max(0.0, sum(a * b for a, b in zip(self.W1[j], z)) + self.b1[j]) for j in range(H)]
            o = [sum(a * b for a, b in zip(self.W2[k], q)) + self.b2[k] for k in range(len(ROLES))]
            m = max(o)
            e = [math.exp(v - m) for v in o]
            p = [v / sum(e) for v in e]
            steps.append((t, w, g, prev, z, q, p))
        return steps

    def backward(self, steps, gold, grad):
        """誤差逆伝播。grad は params() と同じ形"""
        v = len(VOCAB) + 1
        gE, gA = grad[:v], grad[v:2 * v]
        gW1, gb1 = grad[2 * v:2 * v + H], grad[2 * v + H]
        gW2, gb2 = grad[2 * v + H + 1:2 * v + H + 1 + len(ROLES)], grad[-1]
        carry = [0.0] * D  # 後で使われた状態から戻ってくる勾配
        loss = 0.0
        for t, w, g, prev, z, q, p in reversed(steps):
            y = gold[t]
            loss -= math.log(p[y] + 1e-12)
            do = p[:]
            do[y] -= 1
            for k, d in enumerate(do):
                gb2[k] += d
                for j in range(H):
                    gW2[k][j] += d * q[j]
            dz = [0.0] * (4 * D)
            for j in range(H):
                if q[j] <= 0:
                    continue
                d = sum(do[k] * self.W2[k][j] for k in range(len(ROLES)))
                gb1[j] += d
                for i in range(4 * D):
                    gW1[j][i] += d * z[i]
                    dz[i] += d * self.W1[j][i]
            x = self.E[w]
            nxt = [0.0] * D
            for i in range(D):
                dh = dz[2 * D + i] + carry[i]
                gE[w][i] += dz[i] + dz[3 * D + i] * prev[i] + dh * (1 - g[i])
                gA[w][i] += dh * (prev[i] - x[i]) * g[i] * (1 - g[i])
                nxt[i] = dh * g[i] + dz[D + i] + dz[3 * D + i] * x[i]
            carry = nxt
        return loss

    def predict(self, words):
        steps = self.forward([ID.get(w, 0) for w in words])
        out = [0] * len(words)
        for t, *_, p in steps:
            out[t] = p.index(max(p))
        return out


def train(model, n=2500, lr=0.01, seed=1):
    rng = random.Random(seed)
    params = model.params()
    m = [[0.0] * len(r) for r in params]
    s = [[0.0] * len(r) for r in params]
    total = 0.0
    for step in range(1, n + 1):
        grad = [[0.0] * len(r) for r in params]
        sent = sentence(rng)
        words = [w for w, _ in sent]
        gold = [r for _, r in sent]
        total += model.backward(model.forward([ID[w] for w in words]), gold, grad) / len(words)
        for k, row in enumerate(params):  # Adam
            gr = grad[k]
            if not any(gr):
                continue
            for i in range(len(row)):
                m[k][i] = 0.9 * m[k][i] + 0.1 * gr[i]
                s[k][i] = 0.99 * s[k][i] + 0.01 * gr[i] * gr[i]
                row[i] -= lr * (m[k][i] / (1 - 0.9 ** step)) / (math.sqrt(s[k][i] / (1 - 0.99 ** step)) + 1e-8)
        if step % 500 == 0:
            print(f"学習 {step}/{n}  誤差 {total / 500:.4f}")
            total = 0.0


def accuracy(model, n=500, seed=999):
    """気持ちの語の正解率を測る"""
    rng = random.Random(seed)
    ok = all_ = 0
    for _ in range(n):
        sent = sentence(rng)
        pred = model.predict([w for w, _ in sent])
        for (_, r), p in zip(sent, pred):
            if r:
                ok += r == p
                all_ += 1
    return ok / all_


def show(model, text):
    words = tokenize(text)
    pred = model.predict(words)
    print(text, "→", "  ".join(f"{w}[{ROLES[r]}]" for w, r in zip(words, pred) if r) or "(気持ちの語なし)")


if __name__ == "__main__":
    random.seed(0)
    net = Model()
    train(net)
    print(f"気持ちの語の正解率: {accuracy(net):.1%}(同じ型から作った別の文)")
    print()
    for t in ["テストは楽しくなかった", "ゲームはとても面白くなったよ", "部活はつらくないけど勉強は苦しくなったな"]:
        show(net, t)
    print("\n自分で文を入れて試せます(空のままEnterで終了)")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if not text:
            break
        show(net, text)
