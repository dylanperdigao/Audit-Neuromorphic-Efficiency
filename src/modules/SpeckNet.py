"""
Notes:
- v_mem: needs to be between [-32768,-1]
- bias: define to False (don't forget linear layer)
"""
from torch import nn
import sinabs.layers as sl
import torch

class SpeckNet(nn.Module):
    def __init__(self, thresholds: list, input_size: int, num_classes: int, batch_size: int = 1, backend=sl, device=torch.device('cpu'), **kwargs):
        super().__init__()
        self.thresholds = thresholds
        self.input_size = input_size
        self.num_classes = num_classes
        self.batch_size = batch_size   
        self.backend = backend
        self.device = device 
        final_spatial_size = input_size // 16
        print(f"SpeckNet Config: Input {self.input_size}x{self.input_size} -> Linear Size {64 * final_spatial_size * final_spatial_size}")

        self.model = nn.Sequential(
            sl.FlattenTime(),

            # Layer 1:
            nn.Conv2d(2, 8, kernel_size=3, padding=1, bias=False),
            backend.IAFSqueeze(spike_threshold=self.thresholds[0], batch_size=batch_size, min_v_mem=-1.0),
            sl.SumPool2d(2),

            # Layer 2: 
            nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False),
            backend.IAFSqueeze(spike_threshold=self.thresholds[1], batch_size=batch_size, min_v_mem=-1.0),
            sl.SumPool2d(2),

            # Layer 3: 
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            backend.IAFSqueeze(spike_threshold=self.thresholds[2], batch_size=batch_size, min_v_mem=-1.0),
            sl.SumPool2d(2),

            # Layer 4: 
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            backend.IAFSqueeze(spike_threshold=self.thresholds[3], batch_size=batch_size, min_v_mem=-1.0),
            sl.SumPool2d(2),
            
            # Classification
            nn.Conv2d(64, num_classes, kernel_size=2, padding=0, bias=False),
            backend.IAFSqueeze(spike_threshold=self.thresholds[4], batch_size=batch_size, min_v_mem=-1.0),
            nn.Flatten(),
            #nn.Flatten(),
            #nn.Linear(64 * final_spatial_size * final_spatial_size, num_classes, bias=False),
            #backend.IAFSqueeze(spike_threshold=self.thresholds[4], batch_size=batch_size, min_v_mem=-1.0),

            sl.UnflattenTime(batch_size=batch_size)
        ).to(device)

    def forward(self, x):
        return self.model(x)