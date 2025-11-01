import torchvision.models as models
import torch
import torch.nn as nn
class backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        net = models.swin_s()
        model_path = "D:\liefeng\swintransformer\swin_s-5e29d889.pth"
        net.load_state_dict(torch.load(model_path))
        print(len(net.features))
        print(net)
        self.path_partition = net.features[0]
        self.swin_transformer1 = net.features[1]
        self.path_merging1 = net.features[2]
        self.swin_transformer2 = net.features[3]
        self.path_merging2 = net.features[4]
        self.swin_transformer3 = net.features[5]
        self.path_merging3 = net.features[6]
        self.swin_transformer4 = net.features[7]

    def forward(self, x):
        x0 = self.path_partition(x)
        x1 = self.swin_transformer1(x0)
        x2 = self.path_merging1(x1)
        x3 = self.swin_transformer2(x2)
        x4 = self.path_merging2(x3)
        x5 = self.swin_transformer3(x4)
        x6 = self.path_merging3(x5)
        x7 = self.swin_transformer4(x6)
        return x1.permute(0, 3, 1, 2).contiguous(), x3.permute(0, 3, 1, 2).contiguous(), x5.permute(0, 3, 1, 2).contiguous(), x7.permute(0, 3, 1, 2).contiguous()
if __name__ == "__main__":
    net = backbone()
    x = torch.randn(1, 3, 512, 512)
    out = net(x)
