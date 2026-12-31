"""
Phase 11 W8 - LiDAR detection / motion, sensor fusion, learned odometry, language continual learning. Light re-implementations, no tuning, seed-fixed tests.
  pixor 3dssd   KITTI Object velodyne, class Car, 0-48 m x +-24 m. value = AP (11 points) with a match when the BEV centre is within 1 m (NOT the KITTI IoU rule);
                Reference: labelled-size boxes on random LiDAR points; pass >= reference + 0.20
  motionnet     5 BEV sweeps made from a KITTI scan, labelled cars / people / cyclists get a random velocity. value = 1 - displacement error / error of "nothing moves"
                on moving cells; pass >= 0.30
  msckf         (CPU, S-run) simulated IMU + feature tracks. value = 1 - position error / error of IMU integration; pass >= 0.30, must repeat
  clocs         late fusion of 2D and 3D detection candidates simulated from KITTI labels. value = AP of the fused scores; pass >= AP of the 3D scores alone + 0.05
  craft         simulated camera proposals (good azimuth, poor range) + radar points (good range, poor azimuth, clutter). value = 1 - error / camera-only error; pass >= 0.30
  deepvo sfmlearner  ray-cast textured rooms. deepvo: 1 - relative-pose error / error of the mean motion, pass >= 0.30.
                sfmlearner: trained WITHOUT depth or pose labels; 1 - abs-rel depth error / error of the mean depth map (both median-scaled), pass >= 0.20
  lamol         tiny GPT from scratch, 5 synthetic question-answering tasks in sequence, generated pseudo-samples. value = mean accuracy after the last task;
                pass >= the same model tuned sequentially + 0.05
Learned models also last-10% <= 0.8 x first-10% loss (lamol: loss curve averaged over tasks).
"""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import p2common as P
import p11_lidar as LD

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cbr(i, o, st=1, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, st, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Rb(nn.Module):
    def __init__(s, c):
        super().__init__(); s.f = nn.Sequential(cbr(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(s, x):
        return F.relu(x + s.f(x))


# ---------------------------------------------------------------- KITTI points with boxes in the LiDAR frame
NP, MB = 12288, 16


def kitti(n):                                   # P n,NP,4 ; B n,MB,8 (class, x, y, z centre, l, w, h, yaw) with class -1 = none
    f = P.DATA / f"p11_kitti_det_{n}.npz"
    if not f.exists():
        ids = sorted(p.stem for p in (LD.K / "velodyne").glob("*.bin"))[:n]
        if len(ids) < 10:
            raise FileNotFoundError(f"missing: {LD.K / 'velodyne'}")
        rng = np.random.RandomState(777); A, B, T = [], [], []
        for i in ids:
            p, c, bs = LD.frame(i); M = np.linalg.lstsq(np.c_[p[:, :3], np.ones(len(p))], c, rcond=None)[0]; R, t = M[:3].T, M[3]; k = (p[:, 0] > 0) & (p[:, 0] < 48) & (abs(p[:, 1]) < 24) & (abs(p[:, 1]) < p[:, 0] * 1.05 + 1); p = p[k]; o = np.full((MB, 8), -1, np.float32); j = 0
            for c_, h, w, l, x, y, z, ry in bs[:MB]:
                q = np.linalg.solve(R, np.array([x, y - h / 2, z]) - t)
                if 1 < q[0] < 47 and abs(q[1]) < 23.5:
                    o[j] = [c_, *q, l, w, h, -ry - math.pi / 2]; j += 1
            A.append(p[rng.choice(len(p), NP, len(p) < NP)].astype(np.float32)); B.append(o); T.append(int(i) % 5 == 0)
        np.savez(f, P=np.stack(A), B=np.stack(B), T=np.array(T))
    z = np.load(f); return torch.from_numpy(z["P"]), torch.from_numpy(z["B"]), z["T"]


def ap_center(det, B, r=1.):                    # det: list per frame of (score n, xy n,2)
    al = []; n = 0
    for (s, c), b in zip(det, B):
        g = b[b[:, 0] == 0][:, 1:3].numpy(); n += len(g); u = np.zeros(len(g), bool); s, c = s.cpu().numpy(), c.cpu().numpy()
        for k in np.argsort(-s):
            d = np.linalg.norm(g - c[k], axis=1) if len(g) else np.zeros(0); d = np.where(u, 1e9, d) if len(g) else d; ok = len(d) > 0 and d.min() < r
            if ok:
                u[d.argmin()] = True
            al.append((s[k], ok))
    al.sort(key=lambda a: -a[0]); t = np.cumsum([a[1] for a in al]); rc, pr = t / max(1, n), t / np.arange(1, len(al) + 1); return float(np.mean([pr[rc >= q].max() if (rc >= q).any() else 0 for q in np.linspace(0, 1, 11)])) if len(al) else 0.


def pick(s, c, k=30, r=1.5):                    # centre-distance suppression
    s, i = s.sort(descending=True); s, c = s[:200], c[i[:200]]; o = []; sup = torch.zeros(len(s), dtype=torch.bool, device=s.device); D = torch.cdist(c, c)
    for j in range(len(s)):
        if not sup[j] and s[j] > .05:
            o.append(j); sup |= D[j] < r
        if len(o) == k:
            break
    return s[o], c[o]


class KDet(nn.Module):
    metric, group, steps, need = "AP_center_1m", "LIDAR", 6000, None

    def setup(s, a, g):
        s.P, s.B, T = kitti(a.frames); s.tr, s.te = np.where(~T)[0], np.where(T)[0]; s.rng = np.random.RandomState(P.SEED); s.g = g

    def batch(s, n):
        i = torch.from_numpy(s.rng.choice(s.tr, n)); p, b = s.P[i].to(dev).clone(), s.B[i].to(dev).clone(); f = torch.rand(n, 1, device=dev, generator=s.g) < .5; f = torch.where(f, -1., 1.); p[..., 1] *= f; b[..., 2] *= f; b[..., 7] *= f; q = (torch.rand(n, 1, device=dev, generator=s.g) - .5) * .1 + 1; p[..., :3] *= q[..., None]; b[..., 1:7] *= q[..., None]; return p, b

    def evaluate(s):
        det = []
        for i in np.array_split(s.te, max(1, len(s.te) // 8)):
            det += s.detect(s.P[torch.from_numpy(i)].to(dev))
        g = np.random.RandomState(0); rd = []
        for i in s.te:
            j = g.choice(NP, 10); rd.append((torch.from_numpy(g.rand(10)), s.P[i][j][:, :2]))
        r = ap_center(rd, s.B[torch.from_numpy(s.te)]); return ap_center(det, s.B[torch.from_numpy(s.te)]), r, r + .2


class PIXOR(KDet):                              # height-sliced BEV occupancy, fully convolutional, dense oriented boxes
    N, cell = 240, .2

    def __init__(s):
        super().__init__(); s.b = nn.ModuleList([nn.Sequential(cbr(13, 32), cbr(32, 32)), nn.Sequential(cbr(32, 64, 2), Rb(64)), nn.Sequential(cbr(64, 96, 2), Rb(96), Rb(96)), nn.Sequential(cbr(96, 160, 2), Rb(160), Rb(160)), nn.Sequential(cbr(160, 192, 2), Rb(192))]); s.l = nn.ModuleList(nn.Conv2d(c, 96, 1) for c in (96, 160, 192)); s.h = nn.Sequential(cbr(96, 96), cbr(96, 96)); s.c, s.r = nn.Conv2d(96, 1, 1), nn.Conv2d(96, 6, 1); nn.init.constant_(s.c.bias, -4.)

    def bev(s, p):
        B, G = len(p), s.N; u, v = (p[..., 0] / s.cell).long(), ((p[..., 1] + 24) / s.cell).long(); z = ((p[..., 2] + 2.4) / .3).long().clamp(0, 11); ok = (u >= 0) & (u < G) & (v >= 0) & (v < G); k = u.clamp(0, G - 1) * G + v.clamp(0, G - 1); x = torch.zeros(B, 12 * G * G, device=p.device).scatter_(1, z * G * G + k, ok.float(), reduce="add").clamp(max=1); i = torch.zeros(B, G * G, device=p.device).scatter_reduce(1, k, p[..., 3] * ok, "amax"); return torch.cat([x.view(B, 12, G, G), i.view(B, 1, G, G)], 1)

    def forward(s, p):
        x = s.bev(p); f = []
        for b in s.b:
            x = b(x); f.append(x)
        y = s.l[2](f[4]); y = F.interpolate(y, scale_factor=2) + s.l[1](f[3]); y = F.interpolate(y, scale_factor=2) + s.l[0](f[2]); y = s.h(y); return s.c(y)[:, 0].float(), s.r(y).float()        # 60 x 60 cells of 0.8 m

    def loss(s, bs=8):
        p, b = s.batch(bs); c, r = s(p); a = (torch.arange(60, device=dev) + .5) * .8; X, Y = torch.meshgrid(a, a - 24, indexing="ij"); car = b[..., 0] == 0; dx, dy = X[None, None] - b[..., 1, None, None], Y[None, None] - b[..., 2, None, None]; d = (dx ** 2 + dy ** 2).sqrt() + (~car)[..., None, None] * 1e3; m, j = d.min(1); pos = m < .9; ig = (m < 2.) & ~pos; q = c.sigmoid().clamp(1e-5, 1 - 1e-5); cl = -torch.where(pos, .75 * (1 - q) ** 2 * q.log(), .25 * q ** 2 * (1 - q).log()); cl = (cl * ~ig).sum() / pos.sum().clamp(min=1); t = b.gather(1, j.flatten(1)[..., None].expand(-1, -1, 8)).view(bs, 60, 60, 8); g = torch.stack([(2 * t[..., 7]).cos(), (2 * t[..., 7]).sin(), t[..., 1] - X, t[..., 2] - Y, (t[..., 4].clamp(min=.1) / 3.9).log(), (t[..., 5].clamp(min=.1) / 1.6).log()], 1); return cl * 5 + F.smooth_l1_loss(r.permute(0, 2, 3, 1)[pos], g.permute(0, 2, 3, 1)[pos], beta=.2) * 5 if pos.any() else cl * 5

    def detect(s, p):
        c, r = s(p); a = (torch.arange(60, device=dev) + .5) * .8; X, Y = torch.meshgrid(a, a - 24, indexing="ij"); return [pick(q.sigmoid().flatten(), torch.stack([X + z[2], Y + z[3]], -1).view(-1, 2)) for q, z in zip(c, r)]


class SSD3(KDet):                               # single-stage point detector: fusion sampling (distance + feature), shifted candidate points, centre-ness targets, no up-sampling
    steps = 5000

    def __init__(s):
        super().__init__(); m = LD.mlp2; s.a, s.b, s.c = nn.ModuleList([m(4, 32, 64), m(4, 32, 64)]), nn.ModuleList([m(3 + 128, 96, 128), m(3 + 128, 96, 128)]), m(3 + 256, 192, 256); s.sh = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 3)); s.gr = m(3 + 256, 256, 256); s.o = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 7)); nn.init.constant_(s.o[2].bias, 0.)

    @staticmethod
    def grp(f, q, x, h, k, r):                  # q B,M,3 centres; x B,N,3; h B,N,C or None
        i = LD.knn(q, x, k); d = LD.gather(x, i) - q[:, :, None]; w = (d.norm(dim=-1) < r * 1.5).float()[..., None]; z = d / r if h is None else torch.cat([d / r, LD.gather(h, i)], -1); return f((z * w).permute(0, 3, 1, 2)).amax(3).transpose(1, 2)

    def forward(s, p):
        x, it = p[:, :8192, :3], p[:, :8192, 3:]; i = LD.fps(x[:, ::4], 1024) * 4; q = LD.gather(x, i); h = torch.cat([s.grp(f, q, x, it, 24, r) for f, r in zip(s.a, (.4, .8))], -1); e = LD.fps(q, 256)
        with torch.no_grad():
            k = LD.fps(h.float(), 256)          # feature-space farthest points keep foreground
        j = torch.cat([k, e], 1); q2 = LD.gather(q, j); h2 = torch.cat([s.grp(f, q2, q, h, 24, r) for f, r in zip(s.b, (1.6, 3.2))], -1); m = 256; qf, hf = q2[:, :m], h2[:, :m]; hc = s.grp(s.c, qf, q2, h2, 16, 3.2); d = s.sh(hc).float() * 3; cp = qf + d; hh = s.grp(s.gr, cp, q2, h2, 32, 4.8); return qf, d, cp, s.o(torch.cat([hh, hc], -1)).float()

    def loss(s, bs=8):
        p, b = s.batch(bs); q, d, cp, o = s(p); car = b[..., 0] == 0; v = q[:, :, None] - b[:, None, :, 1:4]; c, t = b[:, None, :, 7].cos(), b[:, None, :, 7].sin(); lx, ly = c * v[..., 0] + t * v[..., 1], -t * v[..., 0] + c * v[..., 1]; H = b[:, None, :, 4:7] / 2 + .1; ins = (lx.abs() < H[..., 0]) & (ly.abs() < H[..., 1]) & (v[..., 2].abs() < H[..., 2] + .2) & car[:, None]; on, j = ins.float().max(-1); on = on > 0; g = b.gather(1, j[..., None].expand(-1, -1, 8)); w = (cp.detach() - g[..., 1:4]).norm(dim=-1); y = torch.where(on, torch.exp(-(w / 1.5) ** 2), 0.); near = (torch.cdist(cp.detach()[..., :2], b[..., 1:3]) + (~car)[:, None] * 1e3).amin(-1) < 2; l = (F.binary_cross_entropy_with_logits(o[..., 0], y, reduction="none") * (on | ~near) * (1 + 3 * on)).mean() * 4
        if on.any():
            l = l + F.smooth_l1_loss(d[on], (g[..., 1:4] - q)[on], beta=.3) * 3 + F.smooth_l1_loss(o[on][:, 1:4], (g[..., 1:4] - cp.detach())[on], beta=.2) * 5 + F.smooth_l1_loss(o[on][:, 4:7], (g[..., 4:7].clamp(min=.1) / torch.tensor([3.9, 1.6, 1.5], device=dev)).log()[on])
        return l

    def detect(s, p):
        q, d, cp, o = s(p); return [pick(a[:, 0].sigmoid(), (c + a[:, 1:4])[:, :2]) for a, c in zip(o, cp)]


class MotionNet(KDet):                          # spatio-temporal pyramid network on BEV sweeps: cell category, state and motion of the next 1 s
    metric, N = "motion_skill", 192

    def __init__(s):
        super().__init__(); s.e = nn.ModuleList(); ch = [8, 32, 64, 128, 192]; s.t = nn.ModuleList(nn.Conv3d(c, c, (k, 1, 1)) for c, k in ((32, 3), (64, 3))); s.sp = nn.ModuleList(nn.Sequential(cbr(i, o, 1 if k == 0 else 2), Rb(o)) for k, (i, o) in enumerate(zip(ch[:-1], ch[1:]))); s.l = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in ch[1:]); s.o = nn.Sequential(cbr(64, 64), nn.Conv2d(64, 4 + 1 + 2, 1))

    def make(s, p, b, g):                       # 5 past sweeps (0.2 s apart, ego motion removed), labels on the last one
        n = len(p); v = torch.rand(n, MB, device=dev, generator=g) * torch.tensor([10., 2., 6.], device=dev)[b[..., 0].clamp(min=0).long()]; v = v * (torch.rand(n, MB, device=dev, generator=g) < .7) * (b[..., 0] >= 0); V = torch.stack([v * b[..., 7].cos(), v * b[..., 7].sin()], -1); d = p[:, :, None, :3] - b[:, None, :, 1:4]; c, t = b[:, None, :, 7].cos(), b[:, None, :, 7].sin(); H = b[:, None, :, 4:7] / 2 + .1; ins = ((c * d[..., 0] + t * d[..., 1]).abs() < H[..., 0]) & ((-t * d[..., 0] + c * d[..., 1]).abs() < H[..., 1]) & (d[..., 2].abs() < H[..., 2]) & (b[:, None, :, 0] >= 0); on, j = ins.float().max(-1); on = on > 0; pv = torch.where(on[..., None], V.gather(1, j[..., None].expand(-1, -1, 2)), 0.); cl = torch.where(on, b[..., 0].gather(1, j).long() + 1, 0); X = []; G = s.N
        for k in range(5):
            i = torch.rand(n, NP, device=dev, generator=g).topk(NP // 2, 1)[1]; q = p.gather(1, i[..., None].expand(-1, -1, 4)); xy = q[..., :2] - pv.gather(1, i[..., None].expand(-1, -1, 2)) * .2 * (4 - k) + torch.randn(n, NP // 2, 2, device=dev, generator=g) * .02; u, w = (xy[..., 0] / .25).long(), ((xy[..., 1] + 24) / .25).long(); z = ((q[..., 2] + 2.4) / .5).long().clamp(0, 7); ok = (u >= 0) & (u < G) & (w >= 0) & (w < G); X.append(torch.zeros(n, 8 * G * G, device=dev).scatter_(1, z * G * G + u.clamp(0, G - 1) * G + w.clamp(0, G - 1), ok.float(), reduce="add").clamp(max=1).view(n, 8, G, G))
        u, w = (p[..., 0] / .25).long().clamp(0, G - 1), ((p[..., 1] + 24) / .25).long().clamp(0, G - 1); k = u * G + w; C = torch.zeros(n, G * G, dtype=torch.long, device=dev).scatter_reduce(1, k, cl, "amax"); M = torch.zeros(n, 2, G * G, device=dev); s_ = pv.transpose(1, 2); o = on.float().argsort(dim=1, stable=True); M = M.scatter(2, k.gather(1, o)[:, None].expand(-1, 2, -1), s_.gather(2, o[:, None].expand(-1, 2, -1))); occ = torch.zeros(n, G * G, device=dev).scatter_(1, k, 1.) > 0; return torch.stack(X, 1), C.view(n, G, G), M.view(n, 2, G, G), occ.view(n, G, G)

    def forward(s, x):
        B, T = x.shape[:2]; f = []; x = x.flatten(0, 1)
        for k, m in enumerate(s.sp):
            x = m(x)
            if k < 2:
                T = len(x) // B; y = x.view(B, T, *x.shape[1:]).transpose(1, 2); y = F.relu(s.t[k](y)); T = y.shape[2]; x = y.transpose(1, 2).flatten(0, 1); f.append(y.amax(2))
            else:
                T = len(x) // B; f.append(x.view(B, T, *x.shape[1:]).amax(1))
        y = s.l[3](f[3])
        for k in (2, 1, 0):
            y = F.interpolate(y, scale_factor=2) + s.l[k](f[k])
        return s.o(y).float()

    def loss(s, bs=4):
        p, b = s.batch(bs); x, C, M, occ = s.make(p, b, s.g); o = s(x); w = torch.tensor([.1, 1., 2., 2.], device=dev); mv = (M.norm(dim=1) > .2).float(); e = F.smooth_l1_loss(o[:, 5:], M, reduction="none", beta=.5).sum(1); W = occ * (.05 + (C > 0) * 1. + mv * 2); return (F.cross_entropy(o[:, :4], C, w, reduction="none") * occ).sum() / occ.sum() * 5 + (F.binary_cross_entropy_with_logits(o[:, 4], mv, reduction="none") * W).sum() / W.sum() + (e * W).sum() / W.sum()

    def evaluate(s):
        g = torch.Generator(dev).manual_seed(12345); a = z = n = 0.
        for i in np.array_split(s.te, max(1, len(s.te) // 4)):
            i = torch.from_numpy(i); x, C, M, occ = s.make(s.P[i].to(dev), s.B[i].to(dev), g); o = s(x); m = occ & (M.norm(dim=1) > .2); pr = o[:, 5:] * (o[:, 4:5] > 0); a += ((pr - M).norm(dim=1) * m).sum().item(); z += (M.norm(dim=1) * m).sum().item()
        return 1 - a / max(z, 1e-6), 0., .3


# ---------------------------------------------------------------- fusion
class CLOCs(KDet):                              # 1x1 convolutions on the sparse (2D x 3D) candidate tensor: IoU of projected boxes, both scores, distance
    metric, group, steps = "AP_fused", "FUSION", 6000

    def __init__(s):
        super().__init__(); s.f = nn.Sequential(nn.Conv2d(4, 24, 1), nn.ReLU(), nn.Conv2d(24, 48, 1), nn.ReLU(), nn.Conv2d(48, 24, 1), nn.ReLU(), nn.Conv2d(24, 1, 1)); s.n = nn.Sequential(nn.Linear(2, 24), nn.ReLU(), nn.Linear(24, 1))

    @staticmethod
    def proj(b):                                # box centre / size -> image rectangle (pin-hole, f = 720, 1242 x 375)
        x = b[..., 0].clamp(min=2); c = b[..., 6]; w = (b[..., 3] * c.sin().abs() + b[..., 4] * c.cos().abs()); u, v = 621 - 720 * b[..., 1] / x, 180 - 720 * b[..., 2] / x; return torch.stack([u - 360 * w / x, v - 360 * b[..., 5] / x, u + 360 * w / x, v + 360 * b[..., 5] / x], -1)

    def cand(s, b, g):                          # simulated detectors with INDEPENDENT errors: 3D (misses, clutter, noisy scores), 2D likewise
        n = len(b); r = lambda *z: torch.rand(*z, device=dev, generator=g); N = lambda *z: torch.randn(*z, device=dev, generator=g); car = b[..., 0] == 0; far = b[..., 1] / 48; t = b[..., 1:]; d3 = t + N(n, MB, 7) * torch.tensor([.15, .1, .08, .15, .06, .06, .08], device=dev); s3 = (.9 - .5 * far + N(n, MB) * .22); k3 = car & (r(n, MB) < .93); fp = torch.cat([r(n, 14, 1) * 44 + 3, r(n, 14, 1) * 40 - 20, r(n, 14, 1) * .4 - 1.1, torch.tensor([3.9, 1.6, 1.5], device=dev).expand(n, 14, -1) * (1 + N(n, 14, 3) * .06), r(n, 14, 1) * 6.28], -1); sf = .52 - .1 * fp[..., 0] / 48 + N(n, 14) * .22; D3 = torch.cat([d3, fp], 1); S3 = torch.cat([torch.where(k3, s3, torch.full_like(s3, -9.)), sf], 1).clamp(-9, 1); y = torch.cat([k3, torch.zeros(n, 14, dtype=torch.bool, device=dev)], 1)
        R = s.proj(t) + N(n, MB, 4) * 3; s2 = .85 - .15 * far + N(n, MB) * .12; k2 = car & (r(n, MB) < .95); c = r(n, 8, 2) * torch.tensor([1200., 120.], device=dev) + torch.tensor([20., 130.], device=dev); h = r(n, 8, 2) * 60 + 20; D2 = torch.cat([R, torch.cat([c - h, c + h], -1)], 1); S2 = torch.cat([torch.where(k2, s2, torch.full_like(s2, -9.)), .4 + N(n, 8) * .15], 1); return D3, S3, y, D2, S2

    def forward(s, D3, S3, D2, S2):
        a, b = s.proj(D3), D2; l, r = torch.maximum(a[:, :, None, :2], b[:, None, :, :2]), torch.minimum(a[:, :, None, 2:], b[:, None, :, 2:]); w = (r - l).clamp(min=0).prod(-1); A = lambda x: (x[..., 2:] - x[..., :2]).clamp(min=0).prod(-1); i = w / (A(a)[:, :, None] + A(b)[:, None] - w + 1e-6); ok = (i > .05) & (S2[:, None] > -5); T = torch.stack([i, S2[:, None].expand_as(i).clamp(min=-1), S3[:, :, None].expand_as(i).clamp(min=-1), (D3[..., :1] / 48).expand_as(i)], 1); f = s.f(T)[:, 0].masked_fill(~ok, -9.).amax(2); return torch.maximum(f, s.n(torch.stack([S3.clamp(min=-1), D3[..., 0] / 48], -1))[..., 0] )

    def loss(s, bs=32):
        _, b = (None, s.B[torch.from_numpy(s.rng.choice(s.tr, bs))].to(dev)); D3, S3, y, D2, S2 = s.cand(b, s.g); v = S3 > -5; return F.binary_cross_entropy_with_logits(s(D3, S3, D2, S2)[v], y[v].float())

    def evaluate(s):
        g = torch.Generator(dev).manual_seed(12345); i = torch.from_numpy(s.te); b = s.B[i].to(dev); D3, S3, y, D2, S2 = s.cand(b, g); q = s(D3, S3, D2, S2); v = S3 > -5; f = lambda z: ap_center([(a[k], c[k][:, :2]) for a, c, k in zip(z, D3, v)], s.B[i]); r = f(S3); return f(q), r, r + .05


class CRAFT(nn.Module):                         # soft polar association of radar points with camera proposals, then cross-attention between both
    metric, group, steps = "range_skill", "FUSION", 6000

    def __init__(s, d=96):
        super().__init__(); s.pi, s.ri = nn.Sequential(nn.Linear(9, d), nn.ReLU(), nn.Linear(d, d)), nn.Sequential(nn.Linear(6, d), nn.ReLU(), nn.Linear(d, d)); L = lambda: nn.TransformerDecoderLayer(d, 4, 2 * d, 0., batch_first=True, norm_first=True); s.ir, s.ri2 = L(), L(); s.o = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 3)); s.rel = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 1))

    def setup(s, a, g):
        s.g = g

    def make(s, n, g):                          # 12 objects: camera proposal in polar coordinates + feature; radar returns with azimuth error and clutter
        r = lambda *z: torch.rand(*z, device=dev, generator=g); N = lambda *z: torch.randn(*z, device=dev, generator=g); R, A = r(n, 12) * 55 + 5, (r(n, 12) - .5) * 1.4; V = (r(n, 12) - .5) * 20; L = r(n, 12) * 3 + 1.; cam = torch.stack([R * (1 + N(n, 12) * .12), A + N(n, 12) * .006, V * .5 + N(n, 12) * 2, L + N(n, 12) * .2], -1); k = torch.randint(0, 12, (n, 30), device=dev, generator=g); G = lambda x: x.gather(1, k); hit = r(n, 30) < .75; rr = torch.where(hit, G(R) - G(L) * (r(n, 30) * .5) + N(n, 30) * .15, r(n, 30) * 58 + 2); ra = torch.where(hit, G(A) + N(n, 30) * .035, (r(n, 30) - .5) * 1.4); rv = torch.where(hit, G(V) + N(n, 30) * .3, (r(n, 30) - .5) * 20); return cam, torch.stack([rr, ra, rv], -1), torch.stack([R, A, V], -1)

    def forward(s, c, q):
        dr, da = (q[:, None, :, 0] - c[..., 0, None]), (q[:, None, :, 1] - c[..., 1, None]); w = (-(dr / (.2 * c[..., 0, None] + 1)) ** 2 - (da / .08) ** 2); m = w < -6; m = m | (torch.arange(30, device=dev) < 0); e = torch.cat([c / torch.tensor([30., .5, 5., 3.], device=dev), c[..., :1] * c[..., 1:2].sin() / 30, c[..., :1] * c[..., 1:2].cos() / 30, (w.exp() * dr).sum(-1, keepdim=True) / (w.exp().sum(-1, keepdim=True) + 1e-2) / 5, w.exp().amax(-1, keepdim=True), w.exp().sum(-1, keepdim=True)], -1); x = s.pi(e); y = s.ri(torch.cat([q / torch.tensor([30., .5, 5.], device=dev), (q[..., :1] * q[..., 1:2].sin()) / 30, (q[..., :1] * q[..., 1:2].cos()) / 30, w.amax(1)[..., None].clamp(min=-6) / 6], -1)); y = s.ri2(y, x); m = torch.cat([m, torch.zeros(len(c), 12, 1, dtype=torch.bool, device=dev)], 2); y = torch.cat([y, torch.zeros(len(c), 1, y.shape[-1], device=dev)], 1); x = s.ir(x, y, memory_mask=m.repeat_interleave(4, 0)); a = s.rel(torch.stack([dr / 5, da * 20, q[:, None, :, 2].expand_as(dr) / 5 - c[..., 2, None] / 5, w.clamp(min=-9) / 3], -1))[..., 0].masked_fill(m[..., :-1], -20.); a = torch.cat([a, torch.zeros_like(a[..., :1])], -1).softmax(-1); base = (a[..., :-1] * dr).sum(-1); o = s.o(x).float(); return torch.stack([c[..., 0] + base + o[..., 0] * 3, c[..., 1] + o[..., 1] * .02, c[..., 2] * 2 + o[..., 2] * 5], -1)

    def loss(s, bs=64):
        c, q, t = s.make(bs, s.g); o = s(c, q); return F.smooth_l1_loss(o[..., 0], t[..., 0], beta=.5) + 20 * (o[..., 1] - t[..., 1]).abs().mean() + .2 * F.smooth_l1_loss(o[..., 2], t[..., 2])

    def evaluate(s):
        c, q, t = s.make(2048, torch.Generator(dev).manual_seed(12345)); o = s(c, q); xy = lambda z: torch.stack([z[..., 0] * z[..., 1].cos(), z[..., 0] * z[..., 1].sin()], -1); e, r = (xy(o) - xy(t)).norm(dim=-1).mean().item(), (xy(c) - xy(t)).norm(dim=-1).mean().item(); return 1 - e / r, 0., .3


def msckf(seed):                                # multi-state constraint Kalman filter; error state (theta, bg, v, ba, p) + sliding window of camera poses
    rng = np.random.RandomState(seed); sk = lambda v: np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

    def ex(w):
        a = np.linalg.norm(w); return np.eye(3) + sk(w) if a < 1e-9 else np.eye(3) + math.sin(a) / a * sk(w) + (1 - math.cos(a)) / a ** 2 * sk(w) @ sk(w)
    dt, T, g = .01, 6000, np.array([0, 0, -9.81]); t = np.arange(T + 1) * dt; ps = np.c_[12 * np.cos(.12 * t), 12 * np.sin(.12 * t), 1 + .5 * np.sin(.5 * t)]; v = np.gradient(ps, dt, axis=0); ac = np.gradient(v, dt, axis=0); yaw = np.unwrap(np.arctan2(v[:, 1], v[:, 0])); rl, pt = .06 * np.sin(.7 * t), .05 * np.sin(.9 * t)
    Rz = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); Ry = lambda a: np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]); Rx = lambda a: np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]); RT = np.stack([Rz(y) @ Ry(p) @ Rx(r) for y, p, r in zip(yaw, pt, rl)])
    dR = np.einsum("nji,njk->nik", RT[:-1], RT[1:]); gy = np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1) / 2 / dt; am = np.einsum("nji,nj->ni", RT[:-1], ac[:-1] - g); bg, ba = np.array([.01, -.008, .012]), np.array([.05, -.04, .06]); gm, am = gy + bg + rng.normal(0, .003, gy.shape), am + ba + rng.normal(0, .03, am.shape)
    ang = rng.uniform(0, 2 * np.pi, 900); rad = rng.uniform(16, 26, 900); LM = np.c_[rad * np.cos(ang), rad * np.sin(ang), rng.uniform(-1, 4, 900)]; Rbc = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.]])   # camera looks along body x
    a_ = math.radians(35); Rbc = Rz(-a_) @ Rbc      # turned outwards, towards the landmarks

    def see(R, p):
        q = (LM - p) @ (R @ Rbc); k = (q[:, 2] > 1) & (q[:, 2] < 25) & (abs(q[:, 0] / q[:, 2]) < .8) & (abs(q[:, 1] / q[:, 2]) < .5); i = np.where(k)[0]; return i, q[i, :2] / q[i, 2:]
    R, V, p, b1, b2 = RT[0].copy(), v[0].copy(), ps[0].copy(), np.zeros(3), np.zeros(3); C = np.diag(np.repeat([1e-4, 4e-4, 1e-4, 1e-2, 1e-8], 3)); W = []; tr = {}; Rd, Vd, pd = R.copy(), V.copy(), p.copy(); e, d = [], []; nu = 0; Qd = np.diag(np.repeat([.003 ** 2, 1e-10, .03 ** 2, 1e-8], 3)) * dt * 3

    def update(items):
        nonlocal R, V, p, b1, b2, C, nu
        H_, r_ = [], []
        for ob in items:                        # triangulate in the window, linearise, project on the left null space of the feature Jacobian
            A, B_ = [], []
            for k, z in ob:
                Rc = W[k][0] @ Rbc; ray = Rc @ np.array([*z, 1.]); ray /= np.linalg.norm(ray); M = np.eye(3) - np.outer(ray, ray); A.append(M); B_.append(M @ W[k][1])
            S = sum(A)
            if np.linalg.eigvalsh(S)[0] < .01:
                continue
            f = np.linalg.solve(S, sum(B_)); ok = True
            for _ in range(4):
                J, q_ = [], []
                for k, z in ob:
                    c = (W[k][0] @ Rbc).T @ (f - W[k][1])
                    if c[2] < .5:
                        ok = False; break
                    j = np.array([[1, 0, -c[0] / c[2]], [0, 1, -c[1] / c[2]]]) / c[2]; J.append(j @ (W[k][0] @ Rbc).T); q_.append(z - c[:2] / c[2])
                if not ok:
                    break
                J = np.concatenate(J); q_ = np.concatenate(q_); f = f + np.linalg.lstsq(J, q_, rcond=None)[0]
            if not ok:
                continue
            Hx = np.zeros((2 * len(ob), C.shape[0])); Hf, rr = [], []
            for n, (k, z) in enumerate(ob):
                Rw = W[k][0]; b = Rw.T @ (f - W[k][1]); c = Rbc.T @ b
                if c[2] < .3:
                    ok = False; break
                j = np.array([[1, 0, -c[0] / c[2]], [0, 1, -c[1] / c[2]]]) / c[2] @ Rbc.T; Hx[2 * n:2 * n + 2, 15 + 6 * k:18 + 6 * k] = j @ sk(b); Hx[2 * n:2 * n + 2, 18 + 6 * k:21 + 6 * k] = -j @ Rw.T; Hf.append(j @ Rw.T); rr.append(z - c[:2] / c[2])
            if not ok:
                continue
            U = np.linalg.svd(np.concatenate(Hf))[0][:, 3:]; h, r = U.T @ Hx, U.T @ np.concatenate(rr); s2 = .004 ** 2; m = r @ np.linalg.solve(h @ C @ h.T + s2 * np.eye(len(r)), r)
            if m < 2.5 * len(r) + 6:            # gate
                H_.append(h); r_.append(r)
        if not H_:
            return
        H, r = np.concatenate(H_), np.concatenate(r_)
        if len(H) > H.shape[1]:
            q, H = np.linalg.qr(H); r = q.T @ r
        S = H @ C @ H.T + .004 ** 2 * np.eye(len(r)); K = np.linalg.solve(S, H @ C).T; dx = K @ r; I = np.eye(len(C)) - K @ H; C = I @ C @ I.T + K @ K.T * .004 ** 2; C = (C + C.T) / 2; nu += 1
        R = R @ ex(dx[:3]); b1 = b1 + dx[3:6]; V = V + dx[6:9]; b2 = b2 + dx[9:12]; p = p + dx[12:15]
        for k in range(len(W)):
            W[k] = (W[k][0] @ ex(dx[15 + 6 * k:18 + 6 * k]), W[k][1] + dx[18 + 6 * k:21 + 6 * k])
    for i in range(T):
        w, a = gm[i] - b1, am[i] - b2; Fm = np.zeros((15, 15)); Fm[:3, :3] = -sk(w); Fm[:3, 3:6] = -np.eye(3); Fm[6:9, :3] = -R @ sk(a); Fm[6:9, 9:12] = -R; Fm[12:15, 6:9] = np.eye(3); Ph = np.eye(15) + Fm * dt + Fm @ Fm * dt * dt / 2; aw = R @ a + g; p = p + V * dt + aw * dt * dt / 2; V = V + aw * dt; R = R @ ex(w * dt); C[:15, :15] = Ph @ C[:15, :15] @ Ph.T; C[:12, :12] += Qd; C[:15, 15:] = Ph @ C[:15, 15:]; C[15:, :15] = C[:15, 15:].T; aw = Rd @ am[i] + g; pd = pd + Vd * dt + aw * dt * dt / 2; Vd = Vd + aw * dt; Rd = Rd @ ex(gm[i] * dt)
        if (i + 1) % 10 == 0:                   # 10 Hz camera: clone the pose, use tracks that ended or fill the window
            n = len(C); J = np.zeros((6, n)); J[:3, :3] = np.eye(3); J[3:, 12:15] = np.eye(3); C = np.block([[C, C @ J.T], [J @ C, J @ C @ J.T]]); W.append((R.copy(), p.copy())); k = len(W) - 1; ids, z = see(RT[i + 1], ps[i + 1]); z = z + rng.normal(0, .002, z.shape); cur = set(ids.tolist()); done = [o for f, o in tr.items() if f not in cur and len(o) >= 4]; tr = {f: o for f, o in tr.items() if f in cur}
            for f, y in zip(ids.tolist(), z):
                tr.setdefault(f, []).append((k, y))
            full = len(W) >= 14
            if full:
                done += [o for o in tr.values() if o[0][0] <= 1 and len(o) >= 6]
            update(done[:40])
            if full:                            # drop the two oldest poses
                for o in list(tr):
                    q = [(k - 2, y) for k, y in tr[o] if k >= 2]; tr[o] = [] if tr[o][0][0] <= 1 and len(tr[o]) >= 6 else q
                    if not tr[o]:
                        del tr[o]
                W = W[2:]; keep = np.r_[:15, 27:len(C)]; C = C[np.ix_(keep, keep)]
        e.append(np.linalg.norm(p - ps[i + 1])); d.append(np.linalg.norm(pd - ps[i + 1]))
    return 1 - np.mean(e) / np.mean(d), dict(rmse_filter=float(np.sqrt(np.mean(np.square(e)))), rmse_imu=float(np.sqrt(np.mean(np.square(d)))), updates=nu, seconds=T * dt)


# ---------------------------------------------------------------- learned odometry in ray-cast rooms
H_, W_, FX = 64, 192, 110.


def e2r(a):                                     # small Euler angles ...,3 -> rotation
    c, s = a.cos(), a.sin(); o, z = torch.ones_like(c[..., 0]), torch.zeros_like(c[..., 0]); m = lambda *v: torch.stack(v, -1).view(*a.shape[:-1], 3, 3); return m(c[..., 1], z, s[..., 1], z, o, z, -s[..., 1], z, c[..., 1]) @ m(o, z, z, z, c[..., 0], -s[..., 0], z, s[..., 0], c[..., 0]) @ m(c[..., 2], -s[..., 2], z, s[..., 2], c[..., 2], z, z, z, o)


def room(B, T, g):                              # images B,T,3,H,W ; depth B,T,H,W ; poses (R, t) camera to world; x right, y down, z forward
    r = lambda *z: torch.rand(*z, device=dev, generator=g); N = lambda *z: torch.randn(*z, device=dev, generator=g); lo, hi = torch.tensor([-4., -1.8, -3.], device=dev) - r(B, 3) * torch.tensor([3., .6, 2.], device=dev), torch.tensor([4., 1.4, 14.], device=dev) + r(B, 3) * torch.tensor([3., .3, 8.], device=dev); sp = r(B, 1) * .22 + .08; vel = torch.cat([N(B, 1) * .03, N(B, 1) * .01, sp], 1); yr = N(B, 1) * .035; w = torch.cat([N(B, 1) * .004, yr, N(B, 1) * .004], 1); R, t = [torch.eye(3, device=dev).expand(B, -1, -1)], [torch.zeros(B, 3, device=dev)]
    for _ in range(T - 1):
        t.append(t[-1] + (R[-1] @ (vel + N(B, 3) * torch.tensor([.01, .005, .02], device=dev))[..., None])[..., 0]); R.append(R[-1] @ e2r(w + N(B, 3) * .006))
    R, t = torch.stack(R, 1), torch.stack(t, 1); u = (torch.arange(W_, device=dev) + .5 - W_ / 2) / FX; v = (torch.arange(H_, device=dev) + .5 - H_ / 2) / FX; vv, uu = torch.meshgrid(v, u, indexing="ij"); d = torch.stack([uu, vv, torch.ones_like(uu)], -1).view(1, 1, -1, 3) @ R.transpose(2, 3); o = t[:, :, None]; nb = 6; c = torch.stack([(r(B, nb) - .5) * 9, 1.4 - r(B, nb) * .8, r(B, nb) * 11 + 3], -1); c[..., 0] += c[..., 0].sign() * 1.2; h = r(B, nb, 3) * torch.tensor([.7, .8, .7], device=dev) + .3
    s1 = torch.where(d.abs() < 1e-6, torch.full_like(d, 1e6), torch.where(d > 0, hi[:, None, None] - o, lo[:, None, None] - o) / d); z, f = s1.min(-1); f = f * 2 + (d.gather(-1, f[..., None])[..., 0] > 0)
    for k in range(nb):
        a, b = (c[:, k] - h[:, k])[:, None, None], (c[:, k] + h[:, k])[:, None, None]; q = torch.where(d.abs() < 1e-6, torch.full_like(d, 1e-6), d); t0, t1 = (a - o) / q, (b - o) / q; n_, x_ = torch.minimum(t0, t1), torch.maximum(t0, t1); en, ax = n_.max(-1); m = (en < x_.amin(-1)) & (en > .1) & (en < z); z = torch.where(m, en, z); f = torch.where(m, 6 + k * 3 + ax, f)
    p = o + d * z[..., None]; fr = r(B, 24, 3, 4, 3) * 2.2 + .5; fr = fr * torch.where(r(B, 24, 3, 4, 3) < .5, -1., 1.); ph, base = r(B, 24, 3, 4) * 6.28, r(B, 24, 3) * .6 + .2; i = f.flatten(1); g_ = lambda x: x.gather(1, i.view(B, -1, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:])); amp = torch.tensor([1., .8, .6, .5], device=dev); im = g_(base) + (torch.sin(torch.einsum("bnckd,bnd->bnck", g_(fr) * torch.tensor([.8, 1.6, 2.8, 4.5], device=dev)[None, None, None, :, None], p.flatten(1, 2)) + g_(ph)) * amp).sum(-1) * .13; im = (im.view(B, T, H_, W_, 3).permute(0, 1, 4, 2, 3) + N(B, T, 3, H_, W_) * .01).clamp(0, 1); return im, z.view(B, T, H_, W_), R, t


def rel(R, t):                                  # pose of frame k+1 in frame k: translation, Euler angles (small)
    A, B = R[:, :-1], R[:, 1:]; q = A.transpose(2, 3) @ B; d = (A.transpose(2, 3) @ (t[:, 1:] - t[:, :-1])[..., None])[..., 0]; return torch.cat([d, torch.stack([-torch.asin(q[..., 1, 2].clamp(-1, 1)), torch.atan2(q[..., 0, 2], q[..., 2, 2]), torch.atan2(q[..., 1, 0], q[..., 1, 1])], -1)], -1)


class DeepVO(nn.Module):                        # convolutions on stacked image pairs, two-layer LSTM over the sequence, pose regression (rotation weighted)
    metric, group, steps, T = "relative_pose_skill", "SLAM", 8000, 7

    def __init__(s):
        super().__init__(); s.f = nn.Sequential(cbr(6, 32, 2, 7), cbr(32, 64, 2, 5), cbr(64, 128, 2, 5), cbr(128, 128), cbr(128, 192, 2), cbr(192, 192), nn.Flatten(), nn.Linear(192 * 4 * 12, 384), nn.ReLU()); s.l = nn.LSTM(384, 256, 2, batch_first=True); s.o = nn.Linear(256, 6)

    def setup(s, a, g):
        s.g = g; s.w = torch.tensor([1., 1, 1, 10, 10, 10], device=dev)

    def forward(s, x):
        B, T = x.shape[:2]; y = torch.cat([x[:, :-1], x[:, 1:]], 2).flatten(0, 1) * 2 - 1; return s.o(s.l(s.f(y).view(B, T - 1, -1))[0]).float() * .2

    def loss(s, bs=12):
        with torch.no_grad():
            x, _, R, t = room(bs, s.T, s.g); y = rel(R, t)
        return ((s(x) - y) * s.w).abs().mean() * 10

    def evaluate(s):
        g = torch.Generator(dev).manual_seed(12345); a, y = [], []
        for _ in range(24):
            x, _, R, t = room(12, s.T, g); a.append(s(x)); y.append(rel(R, t))
        a, y = torch.cat(a), torch.cat(y); _, _, R, t = room(12, s.T, torch.Generator(dev).manual_seed(5)); m = torch.cat([rel(*room(12, s.T, torch.Generator(dev).manual_seed(100 + k))[2:]) for k in range(20)]).mean((0, 1)); f = lambda p: ((p - y) * s.w).abs().mean().item(); return 1 - f(a) / f(m), 0., .3


class SfMLearner(nn.Module):                    # depth network and pose network, supervised only by view synthesis (photometric error, explainability mask, smoothness)
    metric, group, steps = "depth_skill", "SLAM", 8000

    def __init__(s):
        super().__init__(); c = [32, 64, 96, 160, 224]; s.e = nn.ModuleList(nn.Sequential(cbr(i, o, 2, 5 if k < 2 else 3), cbr(o, o)) for k, (i, o) in enumerate(zip([3] + c[:-1], c))); s.u = nn.ModuleList(cbr(i, o) for i, o in ((224, 160), (160, 96), (96, 64), (64, 32), (32, 24))); s.m = nn.ModuleList(cbr(i, o) for i, o in ((320, 160), (192, 96), (128, 64), (64, 32), (24, 24))); s.d = nn.ModuleList(nn.Conv2d(i, 1, 3, 1, 1) for i in (64, 32, 24)); s.p = nn.Sequential(cbr(9, 32, 2, 7), cbr(32, 64, 2, 5), cbr(64, 128, 2), cbr(128, 192, 2), cbr(192, 192, 2)); s.po = nn.Conv2d(192, 12, 1); s.x = nn.Sequential(cbr(9, 32), nn.Conv2d(32, 2, 3, 1, 1))

    def setup(s, a, g):
        s.g = g; u = (torch.arange(W_, device=dev) + .5 - W_ / 2) / FX; v = (torch.arange(H_, device=dev) + .5 - H_ / 2) / FX; vv, uu = torch.meshgrid(v, u, indexing="ij"); s.ray = torch.stack([uu, vv, torch.ones_like(uu)], 0).flatten(1)

    def disp(s, x):
        f = []; y = x * 2 - 1
        for e in s.e:
            y = e(y); f.append(y)
        o = []
        for k in range(5):
            y = F.interpolate(s.u[k](y), scale_factor=2); y = s.m[k](torch.cat([y, f[3 - k]], 1) if k < 4 else y)
            if k >= 2:
                o.append(s.d[k - 2](y).float().sigmoid() * 1.0 + .03)
        return o                                # coarse to fine inverse depth

    def warp(s, src, dp, po):                   # inverse warping of the source with target depth and pose target -> source
        B = len(src); q = (e2r(po[:, 3:]) @ (s.ray[None] * dp.flatten(1)[:, None]) + po[:, :3, None]); z = q[:, 2].clamp(min=.05); g = torch.stack([q[:, 0] / z * FX / W_ * 2, q[:, 1] / z * FX / H_ * 2], -1).view(B, H_, W_, 2); return F.grid_sample(src, g, align_corners=False, padding_mode="zeros"), (g.abs().amax(-1) < 1) & (q[:, 2].view(B, H_, W_) > .05)

    def loss(s, bs=12):
        with torch.no_grad():
            x, _, _, _ = room(bs, 3, s.g)
        t = x[:, 1]; D = s.disp(t); z = torch.cat([t, x[:, 0], x[:, 2]], 1); po = s.po(s.p(z)).float().mean((2, 3)).view(bs, 2, 6) * torch.tensor([.1, .1, .1, .01, .01, .01], device=dev) * 3; M = s.x(z).float().sigmoid(); L = 0
        for k, d in enumerate(D):                   # coarse scales compare smoothed images, which widens the basin of the photometric error
            f = (8, 4, 1)[k]; bl = lambda v: v if f == 1 else F.interpolate(F.avg_pool2d(v, f), scale_factor=f, mode="bilinear", align_corners=False); tb = bl(t); dp = 1 / F.interpolate(d, size=(H_, W_), mode="bilinear", align_corners=False)[:, 0]; e = []
            for i, j in enumerate((0, 2)):
                w, ok = s.warp(bl(x[:, j]), dp, po[:, i]); er = (w - tb).abs().mean(1); sm = lambda a: F.avg_pool2d(a, 3, 1, 1); a, b = w, tb; ma, mb = sm(a), sm(b); va, vb, cv = sm(a * a) - ma ** 2, sm(b * b) - mb ** 2, sm(a * b) - ma * mb; ss = ((1 - (2 * ma * mb + 1e-4) * (2 * cv + 9e-4) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))) / 2).clamp(0, 1).mean(1); er = (.15 * er + .85 * ss); e.append((er * M[:, i] * ok).sum() / ok.sum().clamp(min=1))
            n = d / d.mean((2, 3), keepdim=True); L = L + sum(e) + .02 * ((n[..., 1:] - n[..., :-1]).abs().mean() + (n[..., 1:, :] - n[..., :-1, :]).abs().mean())
        return L / 3 - .4 * M.clamp(min=1e-4).log().mean()      # the penalty keeps the mask from switching the photometric error off

    def evaluate(s):
        g = torch.Generator(dev).manual_seed(12345); a = r = 0.; md = torch.cat([room(8, 1, torch.Generator(dev).manual_seed(100 + k))[1][:, 0] for k in range(16)]).mean(0, keepdim=True); md3 = lambda x: x.flatten(1).median(1)[0][:, None, None]; ar = lambda p, z: ((p * md3(z) / md3(p) - z).abs() / z).mean().item()
        for _ in range(20):
            x, z, _, _ = room(12, 3, g); d = 1 / s.disp(x[:, 1])[-1][:, 0]; z = z[:, 1]; a += ar(d, z) / 20; r += ar(md.expand_as(z), z) / 20
        s.info = dict(abs_rel=a, abs_rel_mean_map=r); return 1 - a / r, 0., .2


# ---------------------------------------------------------------- LAMOL
class GPT(nn.Module):
    def __init__(s, V=64, d=160, L=4, T=40):
        super().__init__(); s.e, s.p = nn.Embedding(V, d), nn.Parameter(torch.randn(T, d) * .02); s.b = nn.ModuleList(nn.TransformerEncoderLayer(d, 4, 4 * d, 0., batch_first=True, norm_first=True, activation="gelu") for _ in range(L)); s.n, s.o = nn.LayerNorm(d), nn.Linear(d, V)

    def forward(s, x):
        T = x.shape[1]; h = s.e(x) + s.p[:T]; m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        for b in s.b:
            h = b(h, src_mask=m)
        return s.o(s.n(h)).float()


def lm_task(k, n, g):                           # tokens: 0 pad, 1 ANS, 2 EOS, 3-7 task GEN tokens, 8 QUESTION, 10-29 letters, 30-39 digits. context 10 + question -> answer (4 tokens)
    r = lambda lo, hi, *z: torch.randint(lo, hi, z, device=dev, generator=g); c = r(10, 20, n, 10) if k % 2 == 0 else r(20, 30, n, 10); q = torch.full((n, 1), 40 + k, device=dev)
    if k == 0:
        a = c[:, :4].flip(1)                    # first four letters reversed
    elif k == 1:
        a = c.sort(1)[0][:, :4]                 # four smallest in order
    elif k == 2:
        a = c[:, [1, 3, 5, 7]] + 10             # shifted alphabet at odd places
    elif k == 3:
        i = r(0, 7, n, 1); c = c.scatter(1, i, 50); a = c.gather(1, i + torch.arange(1, 4, device=dev)); a = torch.cat([a, a[:, :1]], 1)   # what follows the marker
    else:
        a = 10 + ((c[:, :4] - 10) + (c[:, 4:8] - 10)) % 10     # position-wise sum
    return torch.cat([c, q, torch.full((n, 1), 1, device=dev), a, torch.full((n, 1), 2, device=dev)], 1)          # 17 tokens: 10 + 1 + ANS + 4 + EOS


def lamol(job, a):
    g = torch.Generator(dev).manual_seed(P.SEED); steps = max(20, a.steps or 1500); GEN = [3, 4, 5, 6, 7]

    def acc(m, k):
        x = lm_task(k, 500, torch.Generator(dev).manual_seed(12345 + k)); y = x[:, :12].clone()
        for _ in range(4):
            y = torch.cat([y, m(y)[:, -1].argmax(-1, keepdim=True)], 1)
        return (y[:, 12:16] == x[:, 12:16]).all(1).float().mean().item()

    @torch.no_grad()
    def sample(m, k, n):                        # pseudo-samples of an earlier task from its GEN token (top-k sampling), badly formed ones are dropped
        o = []
        while sum(len(z) for z in o) < n and len(o) < 60:
            y = torch.full((256, 1), GEN[k], device=dev)
            for _ in range(17):
                l = m(y)[:, -1]; v = l.topk(20, 1)[0][:, -1:]; y = torch.cat([y, torch.multinomial(l.masked_fill(l < v, -1e9).softmax(-1), 1, generator=g)], 1)
            z = y[:, 1:]; o.append(z[(z[:, 11] == 1) & (z[:, 16] == 2)])
        z = torch.cat(o); return z[:n]

    def run(replay):
        torch.manual_seed(P.SEED); m = GPT().to(dev); cur = []; tr = [lm_task(k, 4000, torch.Generator(dev).manual_seed(777 + k)) for k in range(5)]; ps = []
        for k in range(5):
            pool = []
            if replay and k:
                m.eval(); pool = [sample(m, j, 800) for j in range(k)]; ps.append(min(len(p) for p in pool)); m.train()
            opt = torch.optim.AdamW(m.parameters(), 5e-4, weight_decay=.01); c = []
            for st in range(steps):
                opt.param_groups[0]["lr"] = 5e-4 * min(1., (st + 1) / 100) * (.55 + .45 * math.cos(math.pi * st / steps)); x = tr[k][torch.randint(0, 4000, (64,), device=dev, generator=g)]; t = torch.full((64, 1), GEN[k], device=dev)
                for j, p in enumerate(pool):
                    if len(p):
                        i = torch.randint(0, len(p), (32,), device=dev, generator=g); x, t = torch.cat([x, p[i]]), torch.cat([t, torch.full((32, 1), GEN[j], device=dev)])
                l = m(x[:, :-1]); qa = F.cross_entropy(l[:, 11:].flatten(0, 1), x[:, 12:].flatten()); z = torch.cat([t, x], 1); lm = F.cross_entropy(m(z[:, :-1]).flatten(0, 1), z[:, 1:].flatten()); loss = qa + (.25 * lm if replay else 0); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); c.append(loss.item())
            cur.append(c)
        m.eval()
        with torch.no_grad():
            A = [acc(m, k) for k in range(5)]
        return A, cur, m, ps
    A, cur, m, ps = run(True); R = run(False)[0]
    for i, v in enumerate(np.mean(cur, 0)):
        job.log_step(i, 0, float(v))
    torch.save(m.state_dict(), job.dir / "model.pth"); v, r = float(np.mean(A)), float(np.mean(R)); job.res["criteria"]["metric_min"] = round(r + .05, 4); job.res["baseline"] = r; job.extra(accuracy_per_task=A, sequential_per_task=R, simple_reference=r, min_pseudo_samples=ps, data="synthetic", light_reimplementation=True, seed=P.SEED); job.finish(v)


MO = {"pixor": PIXOR, "3dssd": SSD3, "motionnet": MotionNet, "clocs": CLOCs, "craft": CRAFT, "deepvo": DeepVO, "sfmlearner": SfMLearner}
GR = {"msckf": ("FUSION", "position_skill"), "lamol": ("CL", "mean_accuracy")}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=[*MO, *GR]); ap.add_argument("--name", required=True); ap.add_argument("--frames", type=int, default=3000); ap.add_argument("--steps", type=int, default=0); ap.add_argument("--minutes", type=float, default=15); a = ap.parse_args(); M = MO.get(a.model); gr, me = (M.group, M.metric) if M else GR[a.model]

    def body(job):
        if a.model == "msckf":
            r = [msckf(P.SEED) for _ in range(2)]; job.extra(**r[0][1], data="simulated"); job.finish(r[0][0], *(("ok", "") if r[0][0] == r[1][0] else ("fail", "not_repeatable"))); return
        torch.manual_seed(P.SEED)
        if a.model == "lamol":
            return lamol(job, a)
        g = torch.Generator(dev).manual_seed(P.SEED); net = M().to(dev); net.setup(a, g); S = a.steps or M.steps; opt = torch.optim.AdamW(net.parameters(), 1e-3 if a.model != "sfmlearner" else 4e-4, weight_decay=1e-4); lr = opt.param_groups[0]["lr"]; t0 = time.time(); st = 0; job.extra(params=sum(p.numel() for p in net.parameters()), light_reimplementation=True, seed=P.SEED, data="KITTI Object" if isinstance(net, KDet) else "synthetic")
        while st < S and time.time() - t0 < a.minutes * 60:
            z = max(st / S, (time.time() - t0) / (a.minutes * 60)); opt.param_groups[0]["lr"] = lr * min(1., (st + 1) / 200) * (.52 + .48 * math.cos(math.pi * z)); l = net.loss(); opt.zero_grad(set_to_none=True); l.backward(); q = nn.utils.clip_grad_norm_(net.parameters(), 5.)
            if not torch.isfinite(q):
                job.finish(None, "fail", "non_finite_gradient"); return
            opt.step(); job.log_step(st, 0, l.item()); st += 1
            if st % 500 == 0:
                print(st, round(l.item(), 4), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        net.eval(); torch.save(net.state_dict(), job.dir / "model.pth"); job.extra(train_min=round((time.time() - t0) / 60, 1))
        with torch.no_grad():
            v, r, m = net.evaluate()
        job.res["criteria"]["metric_min"] = round(m, 4); job.res["baseline"] = r; job.extra(simple_reference=r, **getattr(net, "info", {})); job.finish(float(v))
    P.run_guarded(lambda: P.Job(a.name, gr, "S-run" if a.model == "msckf" else "S-train", me, criteria={"metric_min": .3} if a.model == "msckf" else {"loss_drop": .8, "metric_min": 0.}), body)
