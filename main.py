import os, math, random, json, time, shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformers import SamModel, SamConfig

MODE = 'ensemble'
DATA = 'metucctgs_ds'
OUT = 'runs/ctx512'
SPLIT = 'validation'
CKPT = ''
IMAGES = []
LIMIT = 0
ONLY = []
ENSEMBLE = [('runs/ens_a', 512, 512), ('runs/ens_c', 768, 512)]
ENSEMBLE_OUT = 'runs/ensemble'
ENSEMBLE_SPLITS = ['validation', 'test']
GRADCAM_SLIDES = ['25863-20']

PATCH = 512
SIZE = 512
STRIDE = PATCH // 2
BS = 8
EBS = 8
STEPS = 60
EPOCHS = 40
LR = 3e-4
RANK = 16
ALPHA = 32.0
UNFREEZE_BLOCKS = 0
MLP_LORA = False
TRAIN_NORM_POS = False
ENC_LR_MULT = 0.1
CE_POWER = 0.0
EMA_DECAY = 0.99
OTHERS_TISSUE_ONLY = False
SAT_T = 15
EVAL_EVERY = 2
PATIENCE = 15
WORKERS = 0 if os.name == 'nt' else 4
SEED = 33
MIN_PIX = 200
CLASS_PROBS = [0.1, 0.225, 0.225, 0.225, 0.225]

PALETTE = np.array([[0, 0, 0], [0, 192, 0], [255, 224, 32], [255, 0, 0], [0, 32, 255]], dtype=np.int32)
PALETTE_U8 = PALETTE.astype(np.uint8)
NAMES = ['Others', 'Grade-1', 'Grade-2', 'Grade-3', 'Normal']

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DTYPE = torch.bfloat16 if DEV.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
assert SIZE % 16 == 0
print('device', DEV, '| dtype', DTYPE)


def mask_to_label(path):
    a = np.array(Image.open(path).convert('RGB')).astype(np.int32)
    best = np.full(a.shape[:2], 1 << 30, dtype=np.int32)
    lab = np.zeros(a.shape[:2], dtype=np.uint8)
    for k, c in enumerate(PALETTE):
        d = ((a - c) ** 2).sum(-1)
        m = d < best
        best[m] = d[m]
        lab[m] = k
    return lab


def list_pairs(root, split):
    idir = os.path.join(root, 'images', split)
    mdir = os.path.join(root, 'annotations', split)
    out = []
    for f in sorted(os.listdir(idir)):
        if f.lower().endswith('.png'):
            m = os.path.join(mdir, f)
            out.append((os.path.join(idir, f), m if os.path.exists(m) else None))
    return out


def load_slides(pairs):
    out = []
    for ip, mp in pairs:
        img = np.array(Image.open(ip).convert('RGB'))
        lab = None
        if mp:
            lab = mask_to_label(mp)
            if lab.shape != img.shape[:2]:
                lab = np.array(Image.fromarray(lab).resize((img.shape[1], img.shape[0]), Image.NEAREST))
        out.append(dict(name=os.path.splitext(os.path.basename(ip))[0], img=img, lab=lab))
    return out


def crop(img, lab, y0, x0, cs):
    H, W = lab.shape
    ci = np.full((cs, cs, 3), 255, np.uint8)
    cl = np.zeros((cs, cs), np.uint8)
    ya, yb, xa, xb = max(y0, 0), min(y0 + cs, H), max(x0, 0), min(x0 + cs, W)
    if yb > ya and xb > xa:
        ci[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
        cl[ya - y0:yb - y0, xa - x0:xb - x0] = lab[ya:yb, xa:xb]
    return ci, cl


def starts(n, p, s):
    if n <= p:
        return [0]
    r = list(range(0, n - p + 1, s))
    if r[-1] != n - p:
        r.append(n - p)
    return r


def pad_to(img, p):
    H, W = img.shape[:2]
    ph, pw = max(H, p), max(W, p)
    if (ph, pw) == (H, W):
        return img
    c = np.full((ph, pw, 3), 255, np.uint8)
    c[:H, :W] = img
    return c


def confusion(pred, lab):
    return np.bincount(lab.ravel().astype(np.int64) * 5 + pred.ravel().astype(np.int64), minlength=25).reshape(5, 5)


def scores(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    u = 2 * tp + fp + fn
    dice = np.where(u > 0, 2 * tp / np.maximum(u, 1), np.nan)
    iou = np.where(tp + fp + fn > 0, tp / np.maximum(tp + fp + fn, 1), np.nan)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), np.nan)
    return dice, iou, prec, rec


def report(cm):
    d, i, p, r = scores(cm)
    print(f"{'class':10s} {'dice':>7s} {'iou':>7s} {'prec':>7s} {'rec':>7s} {'gt_pixels':>11s}")
    for c in range(5):
        print(f'{NAMES[c]:10s} {d[c]*100:7.2f} {i[c]*100:7.2f} {p[c]*100:7.2f} {r[c]*100:7.2f} {cm[c].sum():11d}')
    print(f"{'mean5':10s} {np.nanmean(d)*100:7.2f} {np.nanmean(i)*100:7.2f} {np.nanmean(p)*100:7.2f} {np.nanmean(r)*100:7.2f}")
    print(f"{'mean4':10s} {np.nanmean(d[1:])*100:7.2f} {np.nanmean(i[1:])*100:7.2f} {np.nanmean(p[1:])*100:7.2f} {np.nanmean(r[1:])*100:7.2f}")
    dt = scores(cm[1:, 1:])[0]
    print('grade-only dice (Others ignored): ' + ' '.join(f'{v * 100:5.1f}' for v in dt) + f' | mean {np.nanmean(dt) * 100:.2f}')
    print('confusion (rows=true, cols=pred)')
    print(cm)


def overlay(img, lab):
    m = (lab > 0)[..., None]
    return np.where(m, 0.55 * img + 0.45 * PALETTE_U8[lab], img).astype(np.uint8)


def cam_overlay(img, cam):
    col = matplotlib.colormaps['jet'](cam)[..., :3] * 255
    al = (0.65 * cam)[..., None]
    return (img * (1 - al) + col * al).astype(np.uint8)


def save_panel(path, tiles):
    fig, axs = plt.subplots(1, len(tiles), figsize=(3.6 * len(tiles), 4.2))
    for ax, (t, im) in zip(np.atleast_1d(axs), tiles):
        ax.imshow(im)
        ax.set_title(t, fontsize=9)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_history(h, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    ax[0].plot(h['epoch'], h['train_loss'], label='train')
    if h.get('val_loss'):
        ax[0].plot(h['val_epoch'], h['val_loss'], label='validation')
    ax[0].set_title('loss')
    ax[0].set_xlabel('epoch')
    ax[0].legend()
    ax[1].plot(h['val_epoch'], [v * 100 for v in h['val_dice4']], label='dice4')
    ax[1].plot(h['val_epoch'], [v * 100 for v in h['val_dice5']], label='dice5')
    ax[1].set_title('validation Dice (%)')
    ax[1].set_xlabel('epoch')
    ax[1].legend()
    if h.get('val_dice_cls'):
        for c in range(5):
            ax[2].plot(h['val_epoch'], [row[c] * 100 for row in h['val_dice_cls']], label=NAMES[c])
        ax[2].set_title('validation Dice per class (%)')
        ax[2].set_xlabel('epoch')
        ax[2].legend(fontsize=8)
    else:
        ax[2].axis('off')
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(cm, path):
    n = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.imshow(n, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(5))
    ax.set_xticklabels(NAMES, rotation=30, ha='right')
    ax.set_yticks(range(5))
    ax.set_yticklabels(NAMES)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{n[i, j] * 100:.1f}', ha='center', va='center', color='white' if n[i, j] > 0.5 else 'black', fontsize=9)
    ax.set_xlabel('predicted')
    ax.set_ylabel('ground truth')
    ax.set_title('row-normalised confusion matrix (%)')
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_results(cm, members, n_slides, path):
    d, i, p, r = scores(cm)
    L = ['## Ensemble, validation split', '', '| Class | Dice (%) | IoU (%) | Precision (%) | Recall (%) |', '|---|---|---|---|---|']
    for c in range(5):
        L.append(f'| {NAMES[c]} | {d[c] * 100:.2f} | {i[c] * 100:.2f} | {p[c] * 100:.2f} | {r[c] * 100:.2f} |')
    for name, sl in (('Mean, 5 classes (Dice5)', slice(0, 5)), ('Mean, 4 tissue classes (Dice4)', slice(1, 5))):
        L.append(f'| {name} | {np.nanmean(d[sl]) * 100:.2f} | {np.nanmean(i[sl]) * 100:.2f} | {np.nanmean(p[sl]) * 100:.2f} | {np.nanmean(r[sl]) * 100:.2f} |')
    L += ['', f'Grade-only Dice: {np.nanmean(scores(cm[1:, 1:])[0]) * 100:.2f}', '',
          '## Single models and ensemble', '', '| Model | Patch | Dice4 | Dice5 | Grade-only Dice |', '|---|---|---|---|---|']
    for name, pt, m in members + [('Ensemble', 'both', cm)]:
        dm = scores(m)[0]
        L.append(f'| {name} | {pt} | {np.nanmean(dm[1:]) * 100:.2f} | {np.nanmean(dm) * 100:.2f} | {np.nanmean(scores(m[1:, 1:])[0]) * 100:.2f} |')
    L += ['', '## Results at a glance row', '', f'| Validation (ensemble) | {n_slides} | {np.nanmean(d[1:]) * 100:.2f} | {np.nanmean(d) * 100:.2f} | {np.nanmean(scores(cm[1:, 1:])[0]) * 100:.2f} |']
    open(path, 'w').write('\n'.join(L) + '\n')


class PatchData(Dataset):
    def __init__(self, slides, n):
        self.slides, self.n = slides, n
        self.pts = []
        for s in slides:
            d = {}
            sm = s['img'][::4, ::4]
            tissue = (sm.max(2).astype(np.int16) - sm.min(2)) > SAT_T
            for c in range(5):
                m = s['lab'][::4, ::4] == c
                if c == 0 and OTHERS_TISSUE_ONLY:
                    m = m & tissue
                ys, xs = np.nonzero(m)
                if len(ys):
                    d[c] = (ys * 4, xs * 4)
            self.pts.append(d)
        self.has = [[i for i, d in enumerate(self.pts) if c in d] for c in range(5)]
        self.probs = [p if self.has[c] else 0.0 for c, p in enumerate(CLASS_PROBS)]
        self.jit = T.ColorJitter(0.3, 0.3, 0.3, 0.08)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        c = random.choices(range(5), weights=self.probs)[0]
        j = random.choice(self.has[c])
        s = self.slides[j]
        ys, xs = self.pts[j][c]
        k = random.randrange(len(ys))
        cs = int(PATCH * random.uniform(0.75, 1.25))
        cy = int(ys[k]) + random.randint(-cs // 4, cs // 4)
        cx = int(xs[k]) + random.randint(-cs // 4, cs // 4)
        im, lb = crop(s['img'], s['lab'], cy - cs // 2, cx - cs // 2, cs)
        x = torch.from_numpy(im).permute(2, 0, 1).float() / 255
        y = torch.from_numpy(lb).long()
        x = F.interpolate(x[None], size=(SIZE, SIZE), mode='bilinear', align_corners=False)[0]
        y = F.interpolate(y[None, None].float(), size=(SIZE, SIZE), mode='nearest')[0, 0].long()
        if random.random() < 0.5:
            x, y = x.flip(2), y.flip(1)
        if random.random() < 0.5:
            x, y = x.flip(1), y.flip(0)
        r = random.randint(0, 3)
        x, y = torch.rot90(x, r, (1, 2)), torch.rot90(y, r, (0, 1))
        x = self.jit(x)
        x = x * (1 + (torch.rand(3, 1, 1) - 0.5) * 0.2) + (torch.rand(3, 1, 1) - 0.5) * 0.1
        if random.random() < 0.2:
            x = TF.gaussian_blur(x, 5, random.uniform(0.5, 1.5))
        return x.clamp(0, 1).contiguous(), y.contiguous()


class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.s = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.s


def cgn(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.GroupNorm(8, o), nn.GELU())


class Net(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        if pretrained:
            try:
                sam = SamModel.from_pretrained('flaviagiammarino/medsam-vit-base')
            except Exception as e:
                print('medsam load failed, falling back to facebook/sam-vit-base:', e)
                sam = SamModel.from_pretrained('facebook/sam-vit-base')
        else:
            sam = SamModel(SamConfig())
        enc = sam.vision_encoder
        del sam
        for p in enc.parameters():
            p.requires_grad = False
        if SIZE != 1024:
            g = SIZE // enc.config.patch_size
            pe = enc.pos_embed.data.permute(0, 3, 1, 2)
            pe = F.interpolate(pe, size=(g, g), mode='bicubic', align_corners=False).permute(0, 2, 3, 1).contiguous()
            enc.pos_embed = nn.Parameter(pe, requires_grad=TRAIN_NORM_POS)
            enc.image_size = SIZE
            enc.patch_embed.image_size = (SIZE, SIZE)
        elif TRAIN_NORM_POS:
            enc.pos_embed.requires_grad = True
        if TRAIN_NORM_POS:
            for m in enc.modules():
                if isinstance(m, nn.LayerNorm):
                    for p in m.parameters():
                        p.requires_grad = True
        nl = len(enc.layers)
        for i, layer in enumerate(enc.layers):
            if i >= nl - UNFREEZE_BLOCKS:
                for p in layer.parameters():
                    p.requires_grad = True
            else:
                layer.attn.qkv = LoRA(layer.attn.qkv, RANK, ALPHA)
                layer.attn.proj = LoRA(layer.attn.proj, RANK, ALPHA)
                if MLP_LORA:
                    layer.mlp.lin1 = LoRA(layer.mlp.lin1, RANK, ALPHA)
                    layer.mlp.lin2 = LoRA(layer.mlp.lin2, RANK, ALPHA)
        for p in enc.neck.parameters():
            p.requires_grad = True
        self.enc = enc
        self.taps = [nl // 4 - 1, nl // 2 - 1, 3 * nl // 4 - 1]
        self.feats = {}
        for i in self.taps:
            enc.layers[i].register_forward_hook(self.hook(i))
        h, oc, d = enc.config.hidden_size, enc.config.output_channels, 128
        self.t = nn.ModuleList([nn.Conv2d(h, d, 1) for _ in self.taps])
        self.n = nn.Conv2d(oc, d, 1)
        self.fuse = nn.Sequential(cgn(4 * d, d), nn.Dropout2d(0.1))
        self.stem = nn.Sequential(cgn(3, 32, 3, 2), cgn(32, 64, 3, 2))
        self.up = nn.Sequential(cgn(d + 64, 96), cgn(96, 96))
        self.head = nn.Conv2d(96, 5, 1)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.act = None

    def hook(self, i):
        def f(m, inp, out):
            self.feats[i] = out[0] if isinstance(out, tuple) else out
        return f

    def forward(self, x):
        x = (x - self.mean) / self.std
        z = self.enc(x).last_hidden_state
        self.act = z
        f = [t(self.feats[i].permute(0, 3, 1, 2)) for t, i in zip(self.t, self.taps)] + [self.n(z)]
        f = self.fuse(torch.cat(f, 1))
        s = self.stem(x)
        f = F.interpolate(f, size=s.shape[-2:], mode='bilinear', align_corners=False)
        o = self.head(self.up(torch.cat([f, s], 1)))
        return F.interpolate(o, size=x.shape[-2:], mode='bilinear', align_corners=False)

    def groups(self, lr):
        lora = [p for m in self.enc.modules() if isinstance(m, LoRA) for p in (m.A, m.B)]
        neck = list(self.enc.neck.parameters())
        taken = {id(p) for p in lora + neck}
        rest = [p for p in self.enc.parameters() if p.requires_grad and id(p) not in taken]
        dec = [p for n, p in self.named_parameters() if not n.startswith('enc.')]
        g = [dict(params=lora, lr=lr * 0.3, weight_decay=0.0),
             dict(params=neck, lr=lr * 0.3, weight_decay=1e-2),
             dict(params=rest, lr=lr * ENC_LR_MULT, weight_decay=1e-2),
             dict(params=dec, lr=lr, weight_decay=1e-2)]
        return [x for x in g if x['params']]


def loss_fn(logits, y, w):
    ce = F.cross_entropy(logits, y, weight=w, label_smoothing=0.05)
    p = logits.softmax(1)
    oh = F.one_hot(y, 5).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    return ce + dice.mean()


def window_batch(im, coords):
    x = torch.from_numpy(np.stack([im[y:y + PATCH, x0:x0 + PATCH] for y, x0 in coords])).to(DEV).permute(0, 3, 1, 2).float() / 255
    if SIZE != PATCH:
        x = F.interpolate(x, size=(SIZE, SIZE), mode='bilinear', align_corners=False)
    return x


def window_setup(img):
    im = pad_to(img, PATCH)
    ph, pw = im.shape[:2]
    coords = [(y, x) for y in starts(ph, PATCH, STRIDE) for x in starts(pw, PATCH, STRIDE)]
    hw = torch.hann_window(PATCH, periodic=False, device=DEV) * 0.95 + 0.05
    return im, ph, pw, coords, hw[:, None] * hw[None, :]


@torch.no_grad()
def infer(model, img, tta=False):
    model.eval()
    H, W = img.shape[:2]
    im, ph, pw, coords, wt = window_setup(img)
    acc = torch.zeros(5, ph, pw, device=DEV)
    den = torch.zeros(ph, pw, device=DEV)
    flips = [[], [3], [2], [2, 3]] if tta else [[]]
    for i in range(0, len(coords), EBS):
        cs = coords[i:i + EBS]
        xb = window_batch(im, cs)
        p = 0
        for f in flips:
            xf = xb.flip(f) if f else xb
            with torch.autocast(DEV.type, dtype=DTYPE, enabled=DEV.type == 'cuda'):
                o = model(xf)
            o = o.float().softmax(1)
            p = p + (o.flip(f) if f else o)
        p = F.interpolate(p / len(flips), size=(PATCH, PATCH), mode='bilinear', align_corners=False)
        for j, (y, x) in enumerate(cs):
            acc[:, y:y + PATCH, x:x + PATCH] += p[j] * wt
            den[y:y + PATCH, x:x + PATCH] += wt
    return (acc / den)[:, :H, :W]


def gradcam(model, img):
    model.eval()
    H, W = img.shape[:2]
    im, ph, pw, coords, wt = window_setup(img)
    prob = torch.zeros(5, ph, pw, device=DEV)
    cam = torch.zeros(5, ph, pw, device=DEV)
    den = torch.zeros(ph, pw, device=DEV)
    for y, x in coords:
        xb = window_batch(im, [(y, x)]).requires_grad_(True)
        with torch.enable_grad():
            out = model(xb)
            act = model.act
            pred = out.argmax(1)
            cw = torch.zeros(5, PATCH, PATCH, device=DEV)
            for c in range(5):
                m = pred == c
                n = int(m.sum())
                if n < MIN_PIX:
                    continue
                score = (out[:, c] * m).sum() / n
                g = torch.autograd.grad(score, act, retain_graph=True)[0]
                w = g.mean((2, 3), keepdim=True)
                r = F.relu((w * act).sum(1, keepdim=True))
                cw[c] = F.interpolate(r, size=(PATCH, PATCH), mode='bilinear', align_corners=False)[0, 0].detach()
        pr = F.interpolate(out.detach().softmax(1), size=(PATCH, PATCH), mode='bilinear', align_corners=False)[0]
        prob[:, y:y + PATCH, x:x + PATCH] += pr * wt
        cam[:, y:y + PATCH, x:x + PATCH] += cw * wt
        den[y:y + PATCH, x:x + PATCH] += wt
    prob = (prob / den)[:, :H, :W]
    cam = (cam / den)[:, :H, :W].cpu().numpy()
    pred = prob.argmax(0).byte().cpu().numpy()
    cams = []
    for c in range(5):
        v = cam[c]
        pos = v[v > 0]
        hi = np.percentile(pos, 99) if pos.size else 1.0
        cams.append(np.clip(v / max(hi, 1e-8), 0, 1))
    return pred, cams


def predict_slides(model, slides, folder, tta):
    os.makedirs(folder, exist_ok=True)
    cm = np.zeros((5, 5), np.int64)
    labeled = False
    for s in slides:
        pred = infer(model, s['img'], tta).argmax(0).byte().cpu().numpy()
        Image.fromarray(PALETTE_U8[pred]).save(os.path.join(folder, s['name'] + '_pred.png'))
        tiles = [('image', s['img'])]
        if s['lab'] is not None:
            tiles.append(('ground truth', overlay(s['img'], s['lab'])))
            cm += confusion(pred, s['lab'])
            labeled = True
        tiles.append(('prediction', overlay(s['img'], pred)))
        save_panel(os.path.join(folder, s['name'] + '_panel.png'), tiles)
        print('saved', s['name'])
    if labeled:
        report(cm)
    return cm


def gradcam_slides(model, slides, folder):
    os.makedirs(folder, exist_ok=True)
    for s in slides:
        pred, cams = gradcam(model, s['img'])
        tiles = [('image', s['img'])]
        if s['lab'] is not None:
            tiles.append(('ground truth', overlay(s['img'], s['lab'])))
        tiles.append(('prediction', overlay(s['img'], pred)))
        for c in range(5):
            tiles.append((f'grad-cam {NAMES[c]}', cam_overlay(s['img'], cams[c])))
        save_panel(os.path.join(folder, s['name'] + '_gradcam.png'), tiles)
        print('saved', s['name'])


def evaluate(model, slides):
    cm = np.zeros((5, 5), np.int64)
    nll, n = 0.0, 0
    inter = torch.zeros(5, device=DEV)
    ps = torch.zeros(5, device=DEV)
    ys = torch.zeros(5, device=DEV)
    for s in slides:
        p = infer(model, s['img'])
        lab = torch.from_numpy(s['lab']).to(DEV).long()
        cm += confusion(p.argmax(0).byte().cpu().numpy(), s['lab'])
        nll += float(-torch.log(p.gather(0, lab[None]).clamp_min(1e-8)).sum())
        n += lab.numel()
        oh = F.one_hot(lab, 5).permute(2, 0, 1).float()
        inter += (p * oh).sum((1, 2))
        ps += p.sum((1, 2))
        ys += oh.sum((1, 2))
    dice_loss = float((1 - (2 * inter + 1) / (ps + ys + 1)).mean())
    return cm, nll / n + dice_loss


def box_near(mask, r):
    k = 2 * r + 1
    c = np.pad(np.pad(mask.astype(np.int64), r).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) > 0


def collect(model, slides):
    return [(infer(model, s['img'], True).cpu().numpy().astype(np.float16), s['lab'], s['img'], s['name']) for s in slides]


def analyze(cache, theory=None):
    print('others logit bias sweep (positive = predict Others more often)')
    print('bias | dice4 dice5 | dice: others g1 g2 g3 normal | tissue prec | tissue rec')
    for b in [0, 0.5, 1, 1.5, 2, 2.5, 3, 4]:
        cm = np.zeros((5, 5), np.int64)
        for p, lab, img, name in cache:
            lp = np.log(p.astype(np.float32) + 1e-6)
            lp[0] += b
            cm += confusion(lp.argmax(0), lab)
        d, i, pr, rc = scores(cm)
        print(f'{b:4.1f} | {np.nanmean(d[1:]) * 100:5.2f} {np.nanmean(d) * 100:5.2f} | ' + ' '.join(f'{v * 100:5.1f}' for v in d) +
              f' | {np.nanmean(pr[1:]) * 100:5.1f} | {np.nanmean(rc[1:]) * 100:5.1f}')
    if theory is not None:
        print(f'estimated prior shift from sampler and class weights: bias about {theory:.2f}')
    tot = n16 = n48 = fps = ot = oth = 0
    for p, lab, img, name in cache:
        fp = (lab == 0) & (p.argmax(0) > 0)
        tissue = (img.max(2).astype(np.int16) - img.min(2)) > SAT_T
        gt = lab > 0
        tot += int(fp.sum())
        n16 += int((fp & box_near(gt, 16)).sum())
        n48 += int((fp & box_near(gt, 48)).sum())
        fps += int((fp & tissue).sum())
        ot += int((lab == 0).sum())
        oth += int(((lab == 0) & tissue).sum())
    tot = max(tot, 1)
    print(f'ground-truth Others that looks like tissue (rest is blank glass): {oth / ot * 100:.1f}%')
    print(f'Others->tissue false positives: {tot} pixels')
    print(f'  on tissue-like pixels {fps / tot * 100:.1f}% | within 16px of annotated tissue {n16 / tot * 100:.1f}% | within 48px {n48 / tot * 100:.1f}% | beyond 48px {(1 - n48 / tot) * 100:.1f}%')
    print('per slide at bias 0 | ground-truth k-pixels g1 g2 g3 normal | predicted k-pixels g1 g2 g3 normal | dice (classes present in ground truth) | stray k-pixels in absent classes')
    for p, lab, img, name in cache:
        pred = p.argmax(0)
        gc = np.bincount(lab.ravel(), minlength=5)[1:]
        qc = np.bincount(pred.ravel(), minlength=5)[1:]
        present = gc > 0
        d = scores(confusion(pred, lab))[0][1:]
        print(f'{name:14s} | ' + ' '.join(f'{v // 1000:5d}' for v in gc) + ' | ' + ' '.join(f'{v // 1000:5d}' for v in qc) +
              f' | {np.nanmean(d[present]) * 100:5.1f} | {int(qc[~present].sum()) // 1000:5d}')


def train():
    os.makedirs(OUT, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    tr = load_slides([p for p in list_pairs(DATA, 'train') if p[1]])
    va = load_slides([p for p in list_pairs(DATA, 'validation') if p[1]])
    print(f'train slides {len(tr)} | val slides {len(va)}')
    print(dict(out=OUT, patch=PATCH, size=SIZE, stride=STRIDE, bs=BS, steps=STEPS, epochs=EPOCHS, lr=LR, rank=RANK, alpha=ALPHA, ce_power=CE_POWER, ema=EMA_DECAY, mlp_lora=MLP_LORA, norm_pos=TRAIN_NORM_POS, unfreeze=UNFREEZE_BLOCKS, tissue_only=OTHERS_TISSUE_ONLY, class_probs=CLASS_PROBS, eval_every=EVAL_EVERY, patience=PATIENCE, seed=SEED))
    cnt = np.sum([np.bincount(s['lab'].ravel(), minlength=5) for s in tr], 0).astype(float)
    full = cnt / cnt.sum()
    print('train pixel share', np.round(full, 4))
    w = (full + 1e-6) ** -CE_POWER
    w = w / w.mean()
    ds = PatchData(tr, STEPS * BS)
    eff = np.zeros(5)
    for i in range(200):
        eff += np.bincount(ds[i][1].numpy().ravel(), minlength=5)
    eff /= eff.sum()
    mass = eff * w
    mass /= mass.sum()
    theory = float(np.log((full[0] / (1 - full[0])) / (mass[0] / (1 - mass[0]))))
    print('class share in sampled patches', eff.round(3))
    print('class share of CE loss        ', mass.round(3))
    print('class weights', w.round(3), '| estimated Others logit shift', round(theory, 2))
    w = torch.tensor(w, dtype=torch.float32, device=DEV)
    dl = DataLoader(ds, batch_size=BS, num_workers=WORKERS, drop_last=True,
                    persistent_workers=WORKERS > 0, pin_memory=DEV.type == 'cuda')
    model = Net(True).to(DEV)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f'trainable params {sum(p.numel() for p in trainable):,} / {sum(p.numel() for p in model.parameters()):,}')
    opt = torch.optim.AdamW(model.groups(LR))
    total, warm = EPOCHS * STEPS, 2 * STEPS
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.cuda.amp.GradScaler(enabled=DEV.type == 'cuda' and DTYPE == torch.float16)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if EMA_DECAY > 0 else None
    gstep = 0
    hist = dict(epoch=[], train_loss=[], val_epoch=[], val_loss=[], val_dice4=[], val_dice5=[], val_dice_cls=[])
    best, bad = -1.0, 0
    best_path = os.path.join(OUT, 'best.pt')
    for ep in range(1, EPOCHS + 1):
        model.train()
        t0, tl, n = time.time(), 0.0, 0
        for x, y in dl:
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with torch.autocast(DEV.type, dtype=DTYPE, enabled=DEV.type == 'cuda'):
                out = model(x)
            loss = loss_fn(out.float(), y, w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                dcy = min(EMA_DECAY, (1 + gstep) / (10 + gstep))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[k].mul_(dcy).add_(v.detach(), alpha=1 - dcy)
                        else:
                            ema[k].copy_(v)
            gstep += 1
            tl += loss.item()
            n += 1
        hist['epoch'].append(ep)
        hist['train_loss'].append(tl / n)
        msg = f'epoch {ep:3d}/{EPOCHS} loss {tl / n:.4f} time {time.time() - t0:.0f}s'
        if ep % EVAL_EVERY == 0 or ep == EPOCHS:
            if ema is not None:
                bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema)
            cm, vl = evaluate(model, va)
            d = scores(cm)[0]
            d4, d5 = float(np.nanmean(d[1:])), float(np.nanmean(d))
            hist['val_epoch'].append(ep)
            hist['val_dice4'].append(d4)
            hist['val_dice5'].append(d5)
            hist['val_loss'].append(vl)
            hist['val_dice_cls'].append([float(v) for v in d])
            msg += f' | val loss {vl:.3f} dice4 {d4 * 100:.2f} dice5 {d5 * 100:.2f} | per-class ' + ' '.join(f'{v * 100:.1f}' for v in d)
            if d4 > best:
                best, bad = d4, 0
                torch.save(model.state_dict(), best_path)
                msg += ' *'
            else:
                bad += 1
            if ema is not None:
                model.load_state_dict(bak)
        print(msg, flush=True)
        if bad >= PATIENCE:
            print('early stop')
            break
    json.dump(hist, open(os.path.join(OUT, 'history.json'), 'w'))
    plot_history(hist, os.path.join(OUT, 'curves.png'))
    if ema is not None:
        model.load_state_dict(ema)
    torch.save(model.state_dict(), os.path.join(OUT, 'last.pt'))
    model.load_state_dict(torch.load(best_path, map_location=DEV))
    print('final validation with best checkpoint and flip TTA')
    cm = predict_slides(model, va, os.path.join(OUT, 'val_vis'), True)
    d = scores(cm)[0]
    json.dump(dict(cm=cm.tolist(), dice=[None if np.isnan(v) else float(v) for v in d]), open(os.path.join(OUT, 'metrics.json'), 'w'))
    analyze(collect(model, va), theory)


def run_infer():
    model = Net(False).to(DEV)
    model.load_state_dict(torch.load(CKPT or os.path.join(OUT, 'best.pt'), map_location=DEV))
    slides = load_slides([(p, None) for p in IMAGES]) if IMAGES else load_slides(list_pairs(DATA, SPLIT))
    if ONLY:
        slides = [s for s in slides if s['name'] in ONLY]
    if LIMIT:
        slides = slides[:LIMIT]
    if MODE == 'predict':
        predict_slides(model, slides, os.path.join(OUT, f'{SPLIT}_vis'), True)
    elif MODE == 'analyze':
        analyze(collect(model, [s for s in slides if s['lab'] is not None]))
    else:
        gradcam_slides(model, slides, os.path.join(OUT, 'gradcam'))


def run_ensemble():
    global PATCH, SIZE, STRIDE, OUT
    for out, pt, sz in ENSEMBLE:
        PATCH, SIZE, STRIDE, OUT = pt, sz, pt // 2, out
        if os.path.exists(os.path.join(out, 'best.pt')):
            print('found', out, 'skipping training')
        else:
            print(f'training member {out} | patch {pt} | size {sz}')
            train()
            torch.cuda.empty_cache()
    val_cm, val_n = None, 0
    for split in ENSEMBLE_SPLITS:
        if not os.path.isdir(os.path.join(DATA, 'images', split)):
            continue
        slides = load_slides(list_pairs(DATA, split))
        acc = [0 for _ in slides]
        for out, pt, sz in ENSEMBLE:
            PATCH, SIZE, STRIDE = pt, sz, pt // 2
            model = Net(False).to(DEV)
            model.load_state_dict(torch.load(os.path.join(out, 'best.pt'), map_location=DEV))
            for i, s in enumerate(slides):
                acc[i] = acc[i] + infer(model, s['img'], True).cpu().numpy()
            del model
            torch.cuda.empty_cache()
        folder = os.path.join(ENSEMBLE_OUT, f'{split}_vis')
        os.makedirs(folder, exist_ok=True)
        cm = np.zeros((5, 5), np.int64)
        cache = []
        for a, s in zip(acc, slides):
            p = (a / len(ENSEMBLE)).astype(np.float16)
            pred = p.argmax(0)
            Image.fromarray(PALETTE_U8[pred]).save(os.path.join(folder, s['name'] + '_pred.png'))
            tiles = [('image', s['img'])]
            if s['lab'] is not None:
                tiles.append(('ground truth', overlay(s['img'], s['lab'])))
                cm += confusion(pred, s['lab'])
                cache.append((p, s['lab'], s['img'], s['name']))
            tiles.append(('ensemble', overlay(s['img'], pred)))
            save_panel(os.path.join(folder, s['name'] + '_panel.png'), tiles)
        print('ensemble of', [e[0] for e in ENSEMBLE], 'on', split, '|', len(slides), 'slides |', len(cache), 'with annotations')
        if cache:
            report(cm)
            d = scores(cm)[0]
            json.dump(dict(cm=cm.tolist(), dice=[None if np.isnan(v) else float(v) for v in d]),
                      open(os.path.join(ENSEMBLE_OUT, f'{split}_metrics.json'), 'w'))
            analyze(cache)
            if split == 'validation':
                val_cm, val_n = cm, len(cache)
    if GRADCAM_SLIDES:
        slides = [s for s in load_slides(list_pairs(DATA, 'validation')) if s['name'] in GRADCAM_SLIDES]
        for out, pt, sz in ENSEMBLE:
            PATCH, SIZE, STRIDE = pt, sz, pt // 2
            model = Net(False).to(DEV)
            model.load_state_dict(torch.load(os.path.join(out, 'best.pt'), map_location=DEV))
            gradcam_slides(model, slides, os.path.join(ENSEMBLE_OUT, 'gradcam_' + os.path.basename(out)))
            del model
            torch.cuda.empty_cache()
    assets = os.path.join(ENSEMBLE_OUT, 'assets')
    os.makedirs(assets, exist_ok=True)
    members = []
    for out, pt, sz in ENSEMBLE:
        plot_history(json.load(open(os.path.join(out, 'history.json'))), os.path.join(assets, f'training_curves_patch{pt}.png'))
        members.append((f'Patch {pt} model', pt, np.array(json.load(open(os.path.join(out, 'metrics.json')))['cm'])))
    if val_cm is not None:
        plot_confusion(val_cm, os.path.join(assets, 'confusion_matrix.png'))
        write_results(val_cm, members, val_n, os.path.join(ENSEMBLE_OUT, 'results.md'))
    if GRADCAM_SLIDES:
        name = GRADCAM_SLIDES[0]
        figs = [(os.path.join(ENSEMBLE_OUT, 'validation_vis', name + '_panel.png'), 'prediction_panel.png'),
                (os.path.join(ENSEMBLE_OUT, 'gradcam_' + os.path.basename(ENSEMBLE[0][0]), name + '_gradcam.png'), 'gradcam_panel.png')]
        for src, dst in figs:
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(assets, dst))
    print('all figures and tables are in', ENSEMBLE_OUT, '(results.md and assets/)')


if MODE == 'train':
    train()
elif MODE == 'ensemble':
    run_ensemble()
else:
    run_infer()