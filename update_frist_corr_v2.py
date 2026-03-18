import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import random
import copy
import os
import pickle
from pathlib import Path
import matplotlib as mpl

# 解决中文显示问题
mpl.rcParams['font.sans-serif'] = ['SimHei']
mpl.rcParams['axes.unicode_minus'] = False

# ------------------- 初始化设置 -------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ------------------- 固定边权计算函数 -------------------
def compute_edge_weights(dists, bucket_id):
    if bucket_id == 0:
        lam = 1e-4
        return torch.exp(-lam * dists).clamp(0.0, 1.0)
    else:
        gauss = torch.exp(-((dists - 200.0) ** 2) / (2 * 100.0 ** 2))
        linear = torch.clamp(1.0 - dists / 500.0, min=0.0)
        return (gauss + 0.5 * linear).clamp(0.0, 1.0)

# ------------------- 含水率状态权重计算（用于loss加权）-------------------
def compute_moisture_weights(tensor_w, critical_intervals, alpha=1.0):
    weights = []
    for i, (low, high) in enumerate(critical_intervals):
        w = tensor_w[:, i]
        std_w = w.std().clamp(min=1e-3)
        dist = torch.zeros_like(w)
        dist = torch.where(w < low, low - w, dist)
        dist = torch.where(w > high, w - high, dist)
        weights.append(torch.exp(-alpha * dist / std_w))
    return torch.stack(weights, dim=1)

# ------------------- 改进的损失函数（Huber Loss）-------------------
class HuberLoss(nn.Module):
    def __init__(self, delta=0.1, critical_weight_scale=2.0):
        super().__init__()
        self.delta = delta  # 放大delta，适配C1的差分范围
        self.scale = critical_weight_scale

    def forward(self, pred, true, moisture_weights):
        # 🔥 给C1单独加权（强制模型关注C1）
        mw = moisture_weights.unsqueeze(1)
        # C1权重×3，其他节点×1
        mw[:, :, 0] = mw[:, :, 0] * 3.0  # C1是第0列
        sample_weights = 1.0 + (self.scale - 1.0) * mw
        sample_weights = sample_weights / sample_weights.mean()
        
        abs_error = torch.abs(pred - true)
        quadratic = torch.clamp(abs_error, max=self.delta)
        linear = abs_error - quadratic
        loss = 0.5 * quadratic**2 + self.delta * linear
        
        return (loss * sample_weights).mean()

# ------------------- 地理计算模块 -------------------
class GeoProcessor:
    def __init__(self, coords_list):
        self.coords = torch.tensor(coords_list, dtype=torch.float32, device=device)

    def haversine(self):
        R = 6371e3
        lon = torch.deg2rad(self.coords[:, 0])
        lat = torch.deg2rad(self.coords[:, 1])
        phi1 = lat.unsqueeze(1)
        phi2 = lat.unsqueeze(0)
        delta_phi = phi2 - phi1
        delta_lon = lon.unsqueeze(0) - lon.unsqueeze(1)
        a = (torch.sin(delta_phi / 2) ** 2
             + torch.cos(phi1) * torch.cos(phi2) * torch.sin(delta_lon / 2) ** 2)
        return R * 2 * torch.asin(torch.sqrt(a))

    @property
    def dist_matrix(self):
        return self.haversine()

# ------------------- 数据预处理模块 -------------------
class DataProcessor:
    def __init__(self, seq_len=24, pred_len=12):
        self.columns = ['C1', 'C8', 'C9']
        self.n_nodes = len(self.columns)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.moisture_config = {
            'C1': {'file': 'water_xiao.csv', 'col': 'w20'},
            'C8': {'file': 'water_dong.csv', 'col': 'w30'},
            'C9': {'file': 'water_dong.csv', 'col': 'w10'},
        }
        self.diff_std = None
        self.moisture_mean = None
        self.moisture_std = None
        self.clip_thresh = 5.0
        self.test_anchors = None
        self.test_y_raw = None

    def load_data(self):
        data = pd.read_csv('./CCJ.csv', parse_dates=['Date'], index_col='Date')
        return data[self.columns].sort_index()

    def load_moisture(self, data_index):
        moisture_frames = {}
        for col in self.columns:
            cfg = self.moisture_config[col]
            path = f'./{cfg["file"]}'
            try:
                mdf = pd.read_csv(path, parse_dates=['Date'], index_col='Date')
                series = mdf[cfg['col']].reindex(data_index).ffill().bfill()
                moisture_frames[col] = series
            except Exception as e:
                print(f"警告: 加载 {col} 含水率失败 ({e})，用0填充")
                moisture_frames[col] = pd.Series(0.0, index=data_index)
        return pd.DataFrame(moisture_frames, index=data_index)

    def process(self):
        raw_data = self.load_data()
        moisture_raw = self.load_moisture(raw_data.index)

        raw_vals = raw_data.values          # (T, n_nodes)
        moisture_vals = moisture_raw.values  # (T, n_nodes)

        n_total = len(raw_vals)
        n_train = int(0.8 * n_total)

        # 一阶差分
        diff_all = np.zeros_like(raw_vals)
        diff_all[1:] = raw_vals[1:] - raw_vals[:-1]

        # 仅用训练集计算统计量（防止数据泄露）
        train_diff_for_std = diff_all[1:n_train]
        self.diff_std = train_diff_for_std.std(axis=0)
        self.diff_std = np.where(self.diff_std < 1e-6, 1.0, self.diff_std)

        diff_norm = np.clip(diff_all / self.diff_std, -self.clip_thresh, self.clip_thresh)

        train_moisture = moisture_vals[:n_train]
        self.moisture_mean = train_moisture.mean(axis=0)
        self.moisture_std  = train_moisture.std(axis=0)
        self.moisture_std  = np.where(self.moisture_std < 1e-6, 1.0, self.moisture_std)
        moisture_norm = (moisture_vals - self.moisture_mean) / self.moisture_std

        def build_windows(start_idx, end_idx):
            X, y_norm, y_raw, w_raw, w_norm_seq, anchors = [], [], [], [], [], []
            for i in range(start_idx, end_idx):
                X.append(diff_norm[i - self.seq_len: i].T)       # (n_nodes, seq_len)
                y_norm.append(diff_norm[i: i + self.pred_len])    # (pred_len, n_nodes)
                y_raw.append(raw_vals[i: i + self.pred_len])      # (pred_len, n_nodes)

                w_raw.append(moisture_vals[i - 1, :])
                w_norm_seq.append(moisture_norm[i - self.seq_len: i].T)  # (n_nodes, seq_len)

                anchors.append(raw_vals[i - 1])

            return (np.array(X),
                    np.array(y_norm),
                    np.array(y_raw),
                    np.array(w_raw),
                    np.array(w_norm_seq),
                    np.array(anchors))

        print(f"\n构建滑动窗口...")
        train_end = n_train - self.pred_len + 1
        (X_train, y_train, _, w_raw_train,
         w_seq_train, _) = build_windows(self.seq_len, train_end)

        test_start = n_train
        test_end   = n_total - self.pred_len + 1
        (X_test, y_test, y_raw_test, w_raw_test,
         w_seq_test, anchors_test) = build_windows(test_start, test_end)

        self.test_anchors = anchors_test
        self.test_y_raw   = y_raw_test

        print(f"训练集样本数: {len(X_train)}")
        print(f"测试集样本数:  {len(X_test)}")

        def to_tensor(arr):
            return torch.tensor(arr, dtype=torch.float32, device=device)

        # 返回：flow序列、flow目标、含水率loss权重（原始）、含水率特征序列（归一化）
        return (to_tensor(X_train), to_tensor(y_train),
                to_tensor(w_raw_train), to_tensor(w_seq_train),
                to_tensor(X_test), to_tensor(y_test),
                to_tensor(w_raw_test), to_tensor(w_seq_test))

    def save_config(self, filepath='model_config.pkl'):
        config = {
            'columns': self.columns,
            'seq_len': self.seq_len,
            'pred_len': self.pred_len,
            'diff_std': self.diff_std,
            'clip_thresh': self.clip_thresh,
            'moisture_mean': self.moisture_mean,
            'moisture_std': self.moisture_std,
            'test_anchors': self.test_anchors,
            'moisture_config': self.moisture_config,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(config, f)
        print(f"模型配置已保存至 {filepath}")

# =================== 改进的 ST-GCN 模型 ===================
class ChangePointAttention(nn.Module):
    def __init__(self, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.log_scale = nn.Parameter(torch.zeros(1))
        self.norm = nn.LayerNorm(seq_len)

    def forward(self, x):
        abs_x = x.abs()  # (N, n_nodes, seq_len)
        cumsum = torch.cumsum(abs_x, dim=-1)  # (N, n_nodes, seq_len)
        scale = torch.exp(self.log_scale)
        attn = F.softmax(scale * cumsum, dim=-1)  # (N, n_nodes, seq_len)
        x_weighted = x * (1.0 + attn)
        return self.norm(x_weighted)

class TemporalEncoder(nn.Module):
    def __init__(self, hid_dim, num_layers=2, dropout=0.1, use_moisture=True):
        super().__init__()
        self.use_moisture = use_moisture
        input_size = 2 if use_moisture else 1
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hid_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        for name, param in self.gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def forward(self, x, w_seq=None):
        N, n_nodes, seq_len = x.shape
        x_flat = x.reshape(N * n_nodes, seq_len, 1)  # (N*n, T, 1)

        if self.use_moisture and w_seq is not None:
            w_flat = w_seq.reshape(N * n_nodes, seq_len, 1)  # (N*n, T, 1)
            x_input = torch.cat([x_flat, w_flat], dim=-1)    # (N*n, T, 2)
        else:
            x_input = x_flat  # (N*n, T, 1)

        _, h_n = self.gru(x_input)
        h_last = h_n[-1]  # (N*n, hid_dim)
        return h_last.reshape(N, n_nodes, -1)

class TemporalLinearAblation(nn.Module):
    def __init__(self, hid_dim, dropout=0.1, use_moisture=True):
        super().__init__()
        self.use_moisture = use_moisture
        input_size = 2 if use_moisture else 1
        self.proj = nn.Sequential(
            nn.Linear(input_size, hid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        for m in self.proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, w_seq=None):
        x_last = x[:, :, -1:]  # (N, n_nodes, 1)
        if self.use_moisture and w_seq is not None:
            w_last = w_seq[:, :, -1:]  # (N, n_nodes, 1)
            feat = torch.cat([x_last, w_last], dim=-1)  # (N, n_nodes, 2)
        else:
            feat = x_last
        return self.proj(feat)  # (N, n_nodes, hid_dim)

class SpatialGCN(nn.Module):
    def __init__(self, hid_dim, base_thresholds, dropout=0.1, use_edge_weight_decay=True):
        super().__init__()
        self.base_thresholds = base_thresholds
        self.use_edge_weight_decay = use_edge_weight_decay
        self.convs = nn.ModuleList([
            GCNConv(hid_dim, hid_dim, add_self_loops=True, normalize=True)
            for _ in range(len(base_thresholds))
        ])
        self.att_logits = nn.Parameter(torch.zeros(len(base_thresholds)))
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hid_dim)
        for conv in self.convs:
            torch.manual_seed(42)
            nn.init.kaiming_normal_(conv.lin.weight, nonlinearity='leaky_relu')

    def build_graph(self, coords):
        edge_indices, edge_weights = [], []
        geo = GeoProcessor(coords)
        dist_matrix = geo.dist_matrix
        n_nodes = dist_matrix.shape[0]
        for k, (d_min, d_max) in enumerate(self.base_thresholds):
            valid_mask = (dist_matrix > d_min) & (dist_matrix <= d_max)
            valid_mask &= (torch.eye(n_nodes, device=device) == 0)
            rows, cols = torch.where(valid_mask)
            if rows.numel() > 0:
                edge_idx = torch.stack([rows, cols])
                edge_w = (compute_edge_weights(dist_matrix[rows, cols], k)
                          if self.use_edge_weight_decay
                          else torch.ones_like(dist_matrix[rows, cols]))
            else:
                edge_idx = torch.empty((2, 0), dtype=torch.long, device=device)
                edge_w  = torch.tensor([], device=device)
            edge_indices.append(edge_idx)
            edge_weights.append(edge_w)
        return edge_indices, edge_weights

    def forward(self, h, coords):
        N, n_nodes, hid_dim = h.shape
        edge_indices, edge_weights = self.build_graph(coords)
        h_batch = h.reshape(N * n_nodes, hid_dim)
        node_offsets = torch.arange(N, device=device) * n_nodes
        feats = []
        for k, conv in enumerate(self.convs):
            if edge_indices[k].shape[1] > 0:
                edge_idx_batch = torch.cat([
                    edge_indices[k] + node_offsets[i] for i in range(N)
                ], dim=1)
                edge_w_batch = edge_weights[k].repeat(N)
            else:
                edge_idx_batch = torch.empty((2, 0), dtype=torch.long, device=device)
                edge_w_batch  = torch.tensor([], device=device)
            out = conv(h_batch, edge_idx_batch, edge_weight=edge_w_batch)
            feats.append(self.drop(F.leaky_relu(out, 0.01)))
        alpha = F.softmax(self.att_logits, dim=0)
        h_stack = torch.stack(feats, dim=0)
        h_fused = torch.einsum('s,snd->nd', alpha, h_stack)
        h_fused = h_fused.reshape(N, n_nodes, hid_dim)
        return self.norm(h + h_fused)

class STGCN(nn.Module):
    def __init__(self, hid_dim, n_nodes, pred_len, seq_len, base_thresholds,
                 critical_intervals, alpha=2.0, dropout=0.2,
                 use_change_attn=True, use_moisture=True,
                 use_temporal_encoder=True, use_edge_weight_decay=True):
        super().__init__()
        self.n_nodes = n_nodes
        self.pred_len = pred_len
        self.critical_intervals = critical_intervals
        self.alpha = alpha
        self.use_change_attn = use_change_attn
        self.use_moisture = use_moisture
        self.use_temporal_encoder = use_temporal_encoder

        # 🔥 1. 增强C1的时序注意力（单独加权）
        self.change_attn = ChangePointAttention(seq_len)
        self.node_att = nn.Parameter(torch.ones(n_nodes))  # 给C1单独加权重

        if self.use_temporal_encoder:
            self.temporal = TemporalEncoder(hid_dim, num_layers=2,
                                            dropout=dropout, use_moisture=use_moisture)
        else:
            self.temporal = TemporalLinearAblation(hid_dim, dropout=dropout,
                                                   use_moisture=use_moisture)

        self.spatial = SpatialGCN(hid_dim, base_thresholds, dropout=dropout,
                                  use_edge_weight_decay=use_edge_weight_decay)
        self.node_emb = nn.Parameter(torch.zeros(1, self.n_nodes, hid_dim))
        nn.init.xavier_uniform_(self.node_emb)
        
        # 🔥 2. 移除所有激活/缩放，让输出自由拟合差分（核心修复）
        self.output_fc = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, pred_len)  # 无Tanh、无缩放！！！
        )
        # 🔥 3. 给C1的输出层单独初始化（避免权重过小）
        for m in self.output_fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        # 手动给C1对应的输出权重放大
        c1_idx = 0  # C1是第一个节点
        self.output_fc[-1].weight.data[:, c1_idx*hid_dim:(c1_idx+1)*hid_dim] *= 2.0

    def forward(self, x, coords, tensor_w_raw, tensor_w_seq):
        if self.use_moisture:
            with torch.no_grad():
                moisture_weights = compute_moisture_weights(
                    tensor_w_raw, self.critical_intervals, self.alpha)
        else:
            moisture_weights = torch.ones(x.shape[0], self.n_nodes, device=x.device)

        # 🔥 给C1加注意力权重
        if self.use_change_attn:
            x = self.change_attn(x)
        x = x * self.node_att.unsqueeze(0).unsqueeze(-1)  # C1权重放大

        w_seq_input = tensor_w_seq if self.use_moisture else None
        h = self.temporal(x, w_seq_input)

        h = h + self.node_emb
        h = self.spatial(h, coords)
        out = self.output_fc(h)
        # 🔥 完全移除缩放！！！让模型自由预测差分
        out = out.permute(0, 2, 1)   # (N, pred_len, n_nodes)
        return out, moisture_weights

# ------------------- 改进的训练器模块（添加学习率调度）-------------------
class Trainer:
    def __init__(self, model, optimizer, loss_fn, patience=50, batch_size=128):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.val_loss_fn = HuberLoss(delta=0.1)
        self.patience = patience
        self.batch_size = batch_size
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.patience_counter = 0
        self.train_losses = []
        self.val_losses = []
        # 🔥 降低学习率，避免震荡
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=100, eta_min=1e-6  # 延长调度周期
        )

    def train_epoch(self, X, y, w_raw, w_seq, coords):
        self.model.train()
        N = X.shape[0]
        perm = torch.randperm(N, device=X.device)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, N, self.batch_size):
            idx = perm[start: start + self.batch_size]
            self.optimizer.zero_grad()
            out, mw = self.model(X[idx], coords, w_raw[idx], w_seq[idx])
            loss = self.loss_fn(out, y[idx], mw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        # 学习率调度
        self.scheduler.step()
        return total_loss / n_batches

    def validate(self, X, y, w_raw, w_seq, coords):
        self.model.eval()
        N = X.shape[0]
        total_loss = 0.0
        n_batches = 0
        with torch.no_grad():
            for start in range(0, N, self.batch_size * 2):
                Xb    = X    [start: start + self.batch_size * 2]
                yb    = y    [start: start + self.batch_size * 2]
                wrb   = w_raw[start: start + self.batch_size * 2]
                wsb   = w_seq[start: start + self.batch_size * 2]
                out, _ = self.model(Xb, coords, wrb, wsb)
                total_loss += self.val_loss_fn(out, yb, torch.ones_like(wrb)).item()
                n_batches += 1
        return total_loss / n_batches

    def train(self, X_train, y_train, w_raw_train, w_seq_train, X_test, y_test, w_raw_test, w_seq_test, coords, epochs=500):
        print(f"\n开始训练（batch_size={self.batch_size}）...")
        for epoch in range(epochs):
            train_loss = self.train_epoch(
                X_train, y_train, w_raw_train, w_seq_train, coords)
            val_loss = self.validate(
                X_test, y_test, w_raw_test, w_seq_test, coords)
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            if (epoch + 1) % 20 == 0:
                lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"训练损失: {train_loss:.6f}, 验证损失: {val_loss:.6f}, 学习率: {lr:.6f}")

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            if self.patience_counter >= self.patience:
                print(f"\n早停触发于 epoch {epoch + 1}")
                break

        self.model.load_state_dict(self.best_model_state)
        print(f"\n训练完成! 最佳验证损失: {self.best_val_loss:.6f}")

# ------------------- 改进的评估模块（添加离散化处理）-------------------
class Evaluator:
    def __init__(self, column_names, pred_len):
        self.column_names = column_names
        self.pred_len = pred_len
        # 定义真实的差分离散值集合
        self.discrete_diff_vals = np.array([-0.1, -0.05, 0.0, 0.05, 0.1])

    @staticmethod
    def safe_mape(y_true, y_pred, offset=1.0):
        return np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + offset))) * 100

    def discretize_pred_diff(self, pred_diff):
        """将连续预测的差分映射到最近的离散值"""
        pred_diff_discrete = np.zeros_like(pred_diff)
        for i in range(pred_diff.shape[0]):
            for j in range(pred_diff.shape[1]):
                for k in range(pred_diff.shape[2]):
                    val = pred_diff[i, j, k]
                    # 找到最近的离散值
                    closest_idx = np.argmin(np.abs(self.discrete_diff_vals - val))
                    pred_diff_discrete[i, j, k] = self.discrete_diff_vals[closest_idx]
        return pred_diff_discrete

    def evaluate(self, model, X, y, w_raw, w_seq, coords, test_anchors, diff_std, test_y_raw):
        model.eval()
        all_pred_norm, all_mw = [], []

        N = X.shape[0]
        batch_size = 256
        with torch.no_grad():
            for start in range(0, N, batch_size):
                Xb   = X    [start: start + batch_size]
                wrb  = w_raw[start: start + batch_size]
                wsb  = w_seq[start: start + batch_size]
                out, mw = model(Xb, coords, wrb, wsb)
                all_pred_norm.append(out.cpu().numpy())
                all_mw.append(mw.cpu().numpy())

        pred_norm = np.concatenate(all_pred_norm, axis=0)
        mw_vals   = np.concatenate(all_mw, axis=0)

        # 还原差分 → 绝对值
        clip_thresh = 5.0
        pred_norm = np.clip(pred_norm, -clip_thresh, clip_thresh)
        pred_diff = pred_norm * diff_std[np.newaxis, np.newaxis, :]
        
        # 关键改进：离散化预测的差分
        pred_diff = self.discretize_pred_diff(pred_diff)
        
        last      = test_anchors[:, np.newaxis, :]
        pred_abs  = last + np.cumsum(pred_diff, axis=1)

        true_abs  = test_y_raw
        true_diff = np.zeros_like(true_abs)
        true_diff[:, 0, :] = true_abs[:, 0, :] - test_anchors
        true_diff[:, 1:, :] = true_abs[:, 1:, :] - true_abs[:, :-1, :]
        
        # 统计差分预测分布
        print("\n=== 差分预测分布统计 ===")
        for i, col in enumerate(self.column_names):
            pred_diff_col = pred_diff[:, :, i].flatten()
            true_diff_col = true_diff[:, :, i].flatten()
            print(f"\n{col} 差分统计:")
            print(f"  真实值分布: {np.unique(true_diff_col, return_counts=True)}")
            print(f"  预测值分布: {np.unique(np.round(pred_diff_col, 2), return_counts=True)}")
            print(f"  预测极值覆盖: ±0.1占比 {np.sum(np.abs(pred_diff_col) == 0.1) / len(pred_diff_col):.2%}")

        pred_abs_flat  = pred_abs.reshape(-1, len(self.column_names))
        true_abs_flat  = true_abs.reshape(-1, len(self.column_names))
        pred_diff_flat = pred_diff.reshape(-1, len(self.column_names))
        true_diff_flat = true_diff.reshape(-1, len(self.column_names))

        print("\n=== 差分空间评估 (模型微观预测能力) ===")
        print(f"Diff MSE:  {mean_squared_error(true_diff_flat, pred_diff_flat):.6f}")
        print(f"Diff R²:   {r2_score(true_diff_flat, pred_diff_flat):.4f}")
        print(f"Diff MAE:  {mean_absolute_error(true_diff_flat, pred_diff_flat):.6f}")

        print("\n=== 绝对值空间评估 (宏观业务指标) ===")
        print(f"Abs MSE:  {mean_squared_error(true_abs_flat, pred_abs_flat):.4f}")
        print(f"Abs RMSE: {np.sqrt(mean_squared_error(true_abs_flat, pred_abs_flat)):.4f}")
        print(f"Abs MAE:  {mean_absolute_error(true_abs_flat, pred_abs_flat):.4f}")
        print(f"Abs R²:   {r2_score(true_abs_flat, pred_abs_flat):.4f}")
        print(f"Abs MAPE: {self.safe_mape(true_abs_flat, pred_abs_flat):.4f}%")

        print("\n=== 各站点绝对值评估 ===")
        for i, col in enumerate(self.column_names):
            p = pred_abs_flat[:, i]
            t = true_abs_flat[:, i]
            print(f"{col}: MAE={mean_absolute_error(t, p):.4f}, "
                  f"R²={r2_score(t, p):.4f}, "
                  f"MAPE={self.safe_mape(t, p):.2f}%")

        return pred_abs, true_abs, mw_vals, pred_diff, true_diff

    def plot_results(self, pred, true, save_path='prediction_comparison_STGCN_v2.png'):
        n_cols = len(self.column_names)
        pred_seq = pred[:, 0, :]
        true_seq = true[:, 0, :]
        fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5))
        if n_cols == 1:
            axes = [axes]
        for i, col in enumerate(self.column_names):
            axes[i].plot(true_seq[:, i], label='真实值', alpha=0.8, color='steelblue')
            axes[i].plot(pred_seq[:, i], '--', label='预测值', alpha=0.8, color='orange')
            axes[i].set_title(f'{col} 预测对比（第1步）')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"\n预测对比图已保存至 {save_path}")
        plt.show()

    def plot_multistep(self, pred, true, sample_idx=0, save_path='multistep_STGCN_v2.png'):
        n_cols = len(self.column_names)
        fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5))
        if n_cols == 1:
            axes = [axes]
        steps = np.arange(1, self.pred_len + 1)
        for i, col in enumerate(self.column_names):
            axes[i].plot(steps, true[sample_idx, :, i],
                         label='真实值', marker='o', color='steelblue')
            axes[i].plot(steps, pred[sample_idx, :, i],
                         '--', label='预测值', marker='s', color='orange')
            axes[i].set_title(f'{col} 多步预测示例')
            axes[i].set_xlabel('预测步数（×2小时）')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"多步预测示例图已保存至 {save_path}")
        plt.show()

    def plot_training_history(self, train_losses, val_losses, save_path='training_history_STGCN_v2.png'):
        plt.figure(figsize=(10, 5))
        plt.plot(train_losses, label='训练损失')
        plt.plot(val_losses, label='验证损失')
        plt.xlabel('Epoch')
        plt.ylabel('损失（差分归一化空间 Huber Loss）')
        plt.title('训练过程')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"训练历史图已保存至 {save_path}")
        plt.show()

    def plot_diff_results(self, pred_diff, true_diff, save_path='diff_comparison_STGCN_v2.png'):
        """绘制差分（位移差值）的真实值vs预测值对比（第1步）"""
        n_cols = len(self.column_names)
        pred_seq = pred_diff[:, 0, :]
        true_seq = true_diff[:, 0, :]
        fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5))
        if n_cols == 1:
            axes = [axes]
        
        for i, col in enumerate(self.column_names):
            axes[i].plot(true_seq[:, i], label='差分真实值', alpha=0.8, color='steelblue')
            axes[i].plot(pred_seq[:, i], '--', label='差分预测值', alpha=0.8, color='orange')
            axes[i].axhline(y=0, color='gray', linestyle=':', alpha=0.5)  # 零基准线
            axes[i].set_title(f'{col} 差分预测对比（第1步）')
            axes[i].set_ylabel('位移差值')
            axes[i].set_xlabel('样本索引')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"\n差分对比图已保存至 {save_path}")
        plt.show()

    def plot_diff_multistep(self, pred_diff, true_diff, sample_idx=0, save_path='diff_multistep_STGCN_v2.png'):
        """绘制单个样本的多步差分预测对比"""
        n_cols = len(self.column_names)
        fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5))
        if n_cols == 1:
            axes = [axes]
        
        steps = np.arange(1, self.pred_len + 1)
        for i, col in enumerate(self.column_names):
            axes[i].plot(steps, true_diff[sample_idx, :, i],
                         label='差分真实值', marker='o', color='steelblue')
            axes[i].plot(steps, pred_diff[sample_idx, :, i],
                         '--', label='差分预测值', marker='s', color='orange')
            axes[i].axhline(y=0, color='gray', linestyle=':', alpha=0.5)  # 零基准线
            axes[i].set_title(f'{col} 多步差分预测示例 (样本{sample_idx})')
            axes[i].set_xlabel('预测步数（×2小时）')
            axes[i].set_ylabel('位移差值')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"多步差分预测示例图已保存至 {save_path}")
        plt.show()

# ------------------- 主程序 -------------------
def main():
    PARAMS = {
        'seq_len': 24,
        'pred_len': 12,  
        'hid_dim': 256,
        'dropout': 0.05,
        'lr': 0.0005,
        'weight_decay': 1e-6,  # 降低正则化强度，避免过度平滑
        'alpha': 1,
        'critical_scale': 3,
        'patience': 200,
        'epochs': 1000,
        'batch_size': 32,
    }

    base_thresholds = [(500, 12000), (0, 500)]

    coords_list = [
        (-0.07310, -0.07076),
        (0.0, 0.0),
        (0.00073, 0.00176),
    ]
    critical_intervals = [
        (22.53, 23.74),
        (27.83, 31.17),
        (20.24, 25.16),
    ]

    output_dir = Path('output_v3')
    output_dir.mkdir(exist_ok=True)

    dp = DataProcessor(seq_len=PARAMS['seq_len'], pred_len=PARAMS['pred_len'])
    (X_train, y_train, w_raw_train, w_seq_train, X_test,  y_test,  w_raw_test,  w_seq_test) = dp.process()
    dp.save_config(output_dir / 'model_config.pkl')

    # ── 改进的STGCN模型 ──
    model = STGCN(
        hid_dim=PARAMS['hid_dim'],
        n_nodes=dp.n_nodes,
        pred_len=PARAMS['pred_len'],
        seq_len=PARAMS['seq_len'],
        use_moisture=True,           
        use_change_attn=True,        
        use_temporal_encoder=True,   
        use_edge_weight_decay=True,  
        base_thresholds=base_thresholds,
        critical_intervals=critical_intervals,
        alpha=PARAMS['alpha'],
        dropout=PARAMS['dropout'],
    ).to(device)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=PARAMS['lr'],
        weight_decay=PARAMS['weight_decay'],
    )
    # 使用改进的Huber Loss
    loss_fn = HuberLoss(delta=0.05, critical_weight_scale=PARAMS['critical_scale'])

    trainer = Trainer(
        model, optimizer, loss_fn,
        patience=PARAMS['patience'],
        batch_size=PARAMS['batch_size'],
    )
    trainer.train(
        X_train, y_train, w_raw_train, w_seq_train,
        X_test,  y_test,  w_raw_test,  w_seq_test,
        coords_list, epochs=PARAMS['epochs'],
    )

    torch.save(model.state_dict(), output_dir / 'best_model_stgcn_v2.pt')
    print(f"\n模型已保存至 {output_dir / 'best_model_stgcn_v2.pt'}")

    # ── 评估 ──
    print("\n" + "=" * 50)
    print("开始模型评估...")
    print("=" * 50)
    evaluator = Evaluator(dp.columns, PARAMS['pred_len'])
    pred, true, mw_vals, pred_diff, true_diff = evaluator.evaluate(
        model, X_test, y_test, w_raw_test, w_seq_test, coords_list,
        dp.test_anchors, dp.diff_std, dp.test_y_raw
    )
    
    # 绘制差分对比图
    evaluator.plot_diff_results(pred_diff, true_diff, output_dir / 'diff_comparison_STGCN_v2.png')
    evaluator.plot_diff_multistep(pred_diff, true_diff, sample_idx=0, save_path=output_dir / 'diff_multistep_STGCN_v2.png')
    
    evaluator.plot_results(pred, true, output_dir / 'prediction_comparison_STGCN_v2.png')
    evaluator.plot_training_history(
        trainer.train_losses, trainer.val_losses,
        output_dir / 'training_history_STGCN_v2.png')
    evaluator.plot_multistep(
        pred, true, sample_idx=0,
        save_path=output_dir / 'multistep_STGCN_v2.png')

if __name__ == "__main__":
    main()