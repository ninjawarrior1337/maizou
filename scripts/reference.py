#!/usr/bin/env python3
"""PyTorch reference implementation of the Real-ESRGAN inference pipeline.

This mirrors `realesrgan/utils.py` and `realesrgan/archs/srvgg_arch.py` from
https://github.com/xinntao/Real-ESRGAN so that the Rust port can be compared
numerically against it.

    python scripts/reference.py -i assets/maimai.png -o /tmp/ref.png

Requires torch + numpy + pillow (CPU is fine).
"""
import argparse
import math

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu"):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(self._activation(num_feat, act_type))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(self._activation(num_feat, act_type))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    @staticmethod
    def _activation(num_feat, act_type):
        if act_type == "relu":
            return nn.ReLU(inplace=True)
        if act_type == "prelu":
            return nn.PReLU(num_parameters=num_feat)
        if act_type == "leakyrelu":
            return nn.LeakyReLU(negative_slope=0.1, inplace=True)
        raise ValueError(act_type)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


class RRDBNet(nn.Module):
    """RRDB network used by the original Real-ESRGAN_x4plus weights."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4):
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        if self.scale == 2:
            feat = F.pixel_unshuffle(x, 2)
        elif self.scale == 1:
            feat = F.pixel_unshuffle(x, 4)
        else:
            feat = x
        feat = self.conv_first(feat)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return out * 0.2 + x


class RealESRGANer:
    """CPU port of the official helper class (no cv2 dependency)."""

    def __init__(self, model, scale, tile=0, tile_pad=10, pre_pad=0, alpha_upsampler="realesrgan", device="cpu"):
        self.model = model.to(device).eval()
        self.scale = scale
        self.tile_size = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.alpha_upsampler = alpha_upsampler
        self.device = device
        self.mod_scale = None

    def pre_process(self, img):
        img = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
        self.img = img.unsqueeze(0).to(self.device)
        if self.pre_pad != 0:
            self.img = F.pad(self.img, (0, self.pre_pad, 0, self.pre_pad), "reflect")
        if self.scale == 2:
            self.mod_scale = 2
        elif self.scale == 1:
            self.mod_scale = 4
        if self.mod_scale is not None:
            self.mod_pad_h, self.mod_pad_w = 0, 0
            _, _, h, w = self.img.size()
            if h % self.mod_scale != 0:
                self.mod_pad_h = self.mod_scale - h % self.mod_scale
            if w % self.mod_scale != 0:
                self.mod_pad_w = self.mod_scale - w % self.mod_scale
            self.img = F.pad(self.img, (0, self.mod_pad_w, 0, self.mod_pad_h), "reflect")

    def process(self):
        with torch.no_grad():
            self.output = self.model(self.img)

    def tile_process(self):
        batch, channel, height, width = self.img.shape
        output_shape = (batch, channel, height * self.scale, width * self.scale)
        self.output = self.img.new_zeros(output_shape)
        tiles_x = math.ceil(width / self.tile_size)
        tiles_y = math.ceil(height / self.tile_size)
        for y in range(tiles_y):
            for x in range(tiles_x):
                ofs_x = x * self.tile_size
                ofs_y = y * self.tile_size
                input_start_x = ofs_x
                input_end_x = min(ofs_x + self.tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + self.tile_size, height)
                input_start_x_pad = max(input_start_x - self.tile_pad, 0)
                input_end_x_pad = min(input_end_x + self.tile_pad, width)
                input_start_y_pad = max(input_start_y - self.tile_pad, 0)
                input_end_y_pad = min(input_end_y + self.tile_pad, height)
                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y
                input_tile = self.img[:, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad]
                with torch.no_grad():
                    output_tile = self.model(input_tile)
                output_start_x = input_start_x * self.scale
                output_end_x = input_end_x * self.scale
                output_start_y = input_start_y * self.scale
                output_end_y = input_end_y * self.scale
                output_start_x_tile = (input_start_x - input_start_x_pad) * self.scale
                output_end_x_tile = output_start_x_tile + input_tile_width * self.scale
                output_start_y_tile = (input_start_y - input_start_y_pad) * self.scale
                output_end_y_tile = output_start_y_tile + input_tile_height * self.scale
                self.output[:, :, output_start_y:output_end_y, output_start_x:output_end_x] = output_tile[
                    :, :, output_start_y_tile:output_end_y_tile, output_start_x_tile:output_end_x_tile
                ]

    def post_process(self):
        if self.mod_scale is not None:
            _, _, h, w = self.output.size()
            self.output = self.output[:, :, 0 : h - self.mod_pad_h * self.scale, 0 : w - self.mod_pad_w * self.scale]
        if self.pre_pad != 0:
            _, _, h, w = self.output.size()
            self.output = self.output[:, :, 0 : h - self.pre_pad * self.scale, 0 : w - self.pre_pad * self.scale]
        return self.output

    @torch.no_grad()
    def enhance(self, img, outscale=None, alpha_upsampler=None):
        alpha_upsampler = alpha_upsampler or self.alpha_upsampler
        h_input, w_input = img.shape[0:2]
        img = img.astype(np.float32)
        max_range = 65535 if np.max(img) > 256 else 255
        img = img / max_range
        if len(img.shape) == 2:
            img_mode = "L"
            img = np.stack([img] * 3, axis=2)
        elif img.shape[2] == 4:
            img_mode = "RGBA"
            alpha = img[:, :, 3]
            img = img[:, :, 0:3]
            if alpha_upsampler == "realesrgan":
                alpha = np.stack([alpha] * 3, axis=2)
        else:
            img_mode = "RGB"

        self.pre_process(img)
        if self.tile_size > 0:
            self.tile_process()
        else:
            self.process()
        output_img = self.post_process()
        output_img = output_img.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        output_img = np.transpose(output_img, (1, 2, 0))

        if img_mode == "RGBA":
            if alpha_upsampler == "realesrgan":
                self.pre_process(alpha)
                if self.tile_size > 0:
                    self.tile_process()
                else:
                    self.process()
                output_alpha = self.post_process()
                output_alpha = output_alpha.data.squeeze().float().cpu().clamp_(0, 1).numpy()
                output_alpha = np.transpose(output_alpha, (1, 2, 0))
                output_alpha = np.round(output_alpha[:, :, 0] * 255.0).astype(np.uint8)
            else:
                h, w = alpha.shape[0:2]
                # bilinear (cv2.INTER_LINEAR) resize of the alpha channel
                alpha_t = torch.from_numpy(alpha).float()[None, None]
                output_alpha = (
                    F.interpolate(alpha_t, size=(h * self.scale, w * self.scale), mode="bilinear", align_corners=False)
                    .squeeze()
                    .numpy()
                )
                output_alpha = np.round(output_alpha * 255.0).astype(np.uint8)
            rgba = np.round(output_img * 255.0).astype(np.uint8)
            # the RGBA samples are already quantized, do not scale them again
            output = np.concatenate([rgba, output_alpha[:, :, None]], axis=2)
        else:
            output = np.round(output_img * max_range).astype(np.uint16 if max_range == 65535 else np.uint8)
        if img_mode == "L":
            output = np.round(output[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114])).astype(
                np.uint16 if max_range == 65535 else np.uint8
            )

        if outscale is not None and outscale != float(self.scale):
            from PIL import Image as PILImage

            pil = PILImage.fromarray(output)
            pil = pil.resize((int(w_input * outscale), int(h_input * outscale)), PILImage.LANCZOS)
            output = np.array(pil)

        return output, img_mode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", default="models/realesr-general-x4v3.pth")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("-s", "--outscale", type=float, default=None)
    parser.add_argument("-t", "--tile", type=int, default=0)
    parser.add_argument("--tile-pad", type=int, default=10)
    parser.add_argument("--pre-pad", type=int, default=0)
    parser.add_argument("--alpha-upsampler", default="realesrgan", choices=["realesrgan", "bicubic"])
    args = parser.parse_args()

    loadnet = torch.load(args.model, map_location="cpu")
    key = "params_ema" if "params_ema" in loadnet else "params"
    state = loadnet[key]

    if "conv_first.weight" in state:
        num_feat = state["conv_first.weight"].shape[0]
        in_ch = state["conv_first.weight"].shape[1]
        scale = {3: 4, 12: 2, 48: 1}[in_ch]
        num_block = max(int(k.split(".")[1]) for k in state if k.startswith("body.")) + 1
        num_grow_ch = state["body.0.rdb1.conv1.weight"].shape[0]
        num_out_ch = state["conv_last.weight"].shape[0]
        model = RRDBNet(num_in_ch=3, num_out_ch=num_out_ch, num_feat=num_feat, num_block=num_block,
                        num_grow_ch=num_grow_ch, scale=scale)
    else:
        last = max(int(k.split(".")[1]) for k in state if k.startswith("body."))
        num_conv = (last - 2) // 2
        num_feat = state["body.0.weight"].shape[0]
        scale = int(round((state[f"body.{last}.weight"].shape[0] / 3) ** 0.5))
        model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=num_feat, num_conv=num_conv, upscale=scale)
    model.load_state_dict(state, strict=True)

    img = np.array(Image.open(args.input))
    upsampler = RealESRGANer(model, scale=scale, tile=args.tile, tile_pad=args.tile_pad, pre_pad=args.pre_pad,
                             alpha_upsampler=args.alpha_upsampler)
    output, mode = upsampler.enhance(img, outscale=args.outscale)
    Image.fromarray(output, mode="RGBA" if mode == "RGBA" else None).save(args.output)
    print(f"wrote {args.output} {output.shape} ({mode})")


if __name__ == "__main__":
    main()
