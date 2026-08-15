import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb

class Generator(nn.Module):
    def __init__(self, input_nc):
        super(Generator, self).__init__()
        self.input_nc = input_nc
        self.relu = nn.ReLU(True)

    def average_pool_group(self, x):
        batch_size, c, h, w = x.size()
        x_grouped = x.view(batch_size // 4, 4, c, h, w)
        averaged_group = (x_grouped + 1e-8).mean(dim=1, keepdim=True)
        averaged_group_expanded = averaged_group.expand(batch_size // 4, 4, c, h, w)
        out = averaged_group_expanded.reshape(batch_size, c, h, w)
        return out

    def max_pool_response(self, x, x1):
        
        result_gap = x1

        result_gap = result_gap.permute(0, 3, 1, 2)

        _, _, h, w = result_gap.size()
        pooled_result_gap = F.avg_pool2d(result_gap, kernel_size = h)
        _, max_indices_gap = torch.max(pooled_result_gap.squeeze(-1).squeeze(-1), dim=1)
        max_values_gap = result_gap[torch.arange(result_gap.size(0)), max_indices_gap, :, :]
        
        max_values_gap_out = max_values_gap.unsqueeze(1).expand(-1, 1, h, w)
        max_values_gap_out = self.relu(max_values_gap_out)
        max_values_gap_out = F.sigmoid(max_values_gap_out)
        out = x * (1.0 + 0.1 * max_values_gap_out)
        max_values_out = max_values_gap_out

        return out, max_values_out
        

    def forward(self, x, x1, y):

        result1, x_max = self.max_pool_response(x, x1)
        if y:
            batch = x_max.size(0)
            if batch < 2 or batch % 2 != 0:
                return result1
            half = batch // 2
            if half % 4 != 0:
                return result1
            x1 = x_max[:half]
            x2 = x_max[half:]
        
            day1 = self.average_pool_group(x1)
            night1 = self.average_pool_group(x2)
        
            x3 = x[:half]
            x4 = x[half:]
        
            scale = 0.05
            day_scale = 1.0 + scale * (night1 + x1)
            night_scale = 1.0 + scale * (day1 + x2)
            x3.mul_(day_scale)
            x4.mul_(night_scale)
            out = x
        else:
            out=result1
        return out
