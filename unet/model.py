# unet/model.py
import torch
import torch.nn as nn

def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )

class UNet(nn.Module):
    """
    Classic U-Net. `features` can be changed to create shallower/deeper nets.
    """
    def __init__(self, in_channels=3, out_channels=1, features=[64,128,256,512]):
        super().__init__()
        self.encs = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encs.append(conv_block(ch, f))
            self.pools.append(nn.MaxPool2d(kernel_size=2))
            ch = f
        self.bottleneck = conv_block(features[-1], features[-1]*2)

        self.upconvs = nn.ModuleList()
        self.decs = nn.ModuleList()
        rev = features[::-1]
        in_ch = features[-1]*2
        for f in rev:
            self.upconvs.append(nn.ConvTranspose2d(in_ch, f, kernel_size=2, stride=2))
            # after cat channel size = f + f = 2*f
            self.decs.append(conv_block(in_ch, f))
            in_ch = f

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_feats = []
        for enc, pool in zip(self.encs, self.pools):
            x = enc(x)
            skip_feats.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upconvs, self.decs, reversed(skip_feats)):
            x = up(x)
            # align size if odd sizes
            if x.shape[2:] != skip.shape[2:]:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = dec(x)
        x = self.final_conv(x)
        return torch.sigmoid(x)
