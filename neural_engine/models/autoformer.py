import torch
import torch.nn as nn
import torch.nn.functional as F

class AutoCorrelation(nn.Module):
    """
    Auto-Correlation Mechanism - replacement for self-attention in Autoformer
    """
    def __init__(self, mask_flag=True, factor=1, scale=None, attention_dropout=0.1, output_attention=False):
        super(AutoCorrelation, self).__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask):
        B, L, H, E = queries.shape
        _, S, _, _ = keys.shape
        if L > S:
            zeros = torch.zeros_like(queries[:, :(L - S), :]).float()
            keys = torch.cat([keys, zeros], dim=1)
            values = torch.cat([values, zeros], dim=1)
        else:
            keys = keys[:, :L, :, :]
            values = values[:, :L, :, :]

        # Period-based dependencies
        q_fft = torch.fft.rfft(queries.permute(0, 2, 3, 1), dim=-1)
        k_fft = torch.fft.rfft(keys.permute(0, 2, 3, 1), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, n=L, dim=-1)

        # Time delay aggregation
        if self.training:
            V = self.dropout(values)
        else:
            V = values
        
        return V, corr # Simplified output

class Autoformer(nn.Module):
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, pred_len, d_model=512, n_heads=8):
        super(Autoformer, self).__init__()
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len

        # Decomp
        self.decomp = SeriesDecomp(kernel_size=25)
        
        # Encoder
        self.encoder = nn.Linear(enc_in, d_model)
        # Decoder
        self.decoder = nn.Linear(dec_in, d_model)
        # Projection
        self.projection = nn.Linear(d_model, c_out)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Simplified Autoformer forward pass
        # Series decomposition
        res_init, trend_init = self.decomp(x_enc)
        
        # Encoder
        enc_out = self.encoder(res_init)
        
        # Projection
        dec_out = self.projection(enc_out)
        return dec_out[:, -self.pred_len:, :]

class SeriesDecomp(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size):
        super(SeriesDecomp, self).__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class MovingAvg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride):
        super(MovingAvg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x
