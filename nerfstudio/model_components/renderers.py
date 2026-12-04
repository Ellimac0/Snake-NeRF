# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# Modified by Camille Billouard, CNES, 2025.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Volume rendering of packed samples: colour, accumulation and expected depth."""

from typing import Literal, Tuple, Union

import nerfacc
import torch
from jaxtyping import Float, Int
from torch import Tensor, nn

from nerfstudio.utils import colors

BackgroundColor = Union[Literal["random", "black", "white"], Float[Tensor, "3"]]


class RGBRenderer(nn.Module):
    """Composites the sample colours along each ray.

    Args:
        background_color: "random" (no background at render time; a random colour is blended in
            the prediction and the ground truth for the loss), "black", "white" or an RGB tensor.
    """

    def __init__(self, background_color: BackgroundColor = "random") -> None:
        super().__init__()
        self.background_color: BackgroundColor = background_color

    @staticmethod
    def get_background_color(background_color: BackgroundColor, shape: Tuple[int, ...], device) -> Tensor:
        """RGB tensor of a named or given background colour, expanded to ``shape``."""
        assert background_color != "random"
        assert shape[-1] == 3, "Background color must be RGB."
        if isinstance(background_color, str):
            background_color = colors.COLORS_DICT[background_color]
        return background_color.expand(shape).to(device)

    def blend_background(self, image: Tensor, background_color=None) -> Float[Tensor, "*bs 3"]:
        """Blends the background into an RGBA image; RGB images are returned unchanged."""
        if image.size(-1) < 4:
            return image
        rgb, opacity = image[..., :3], image[..., 3:]
        if background_color is None:
            background_color = "black" if self.background_color == "random" else self.background_color
        background_color = self.get_background_color(background_color, shape=rgb.shape, device=rgb.device)
        return rgb * opacity + background_color.to(rgb.device) * (1 - opacity)

    def blend_background_for_loss_computation(
        self, pred_image: Tensor, pred_accumulation: Tensor, gt_image: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Blends the same background into the prediction and the ground truth before the loss.

        With a "random" background a new random colour is drawn for every ray, which prevents the
        model from explaining the background with a constant transparent volume.
        """
        background_color = self.background_color
        if background_color == "random":
            background_color = torch.rand_like(pred_image)
            pred_image = pred_image + background_color * (1.0 - pred_accumulation)
        gt_image = self.blend_background(gt_image, background_color=background_color)
        return pred_image, gt_image

    def forward(
        self,
        rgb: Float[Tensor, "num_samples 3"],
        weights: Float[Tensor, "num_samples 1"],
        ray_indices: Int[Tensor, "num_samples"],
        num_rays: int,
    ) -> Float[Tensor, "num_rays 3"]:
        """Weighted sum of the sample colours of each ray (plus the background if not random)."""
        if not self.training:
            rgb = torch.nan_to_num(rgb)
        comp_rgb = nerfacc.accumulate_along_rays(weights[..., 0], values=rgb, ray_indices=ray_indices, n_rays=num_rays)
        if self.background_color != "random":
            accumulated = nerfacc.accumulate_along_rays(
                weights[..., 0], values=None, ray_indices=ray_indices, n_rays=num_rays
            )
            background = self.get_background_color(self.background_color, shape=comp_rgb.shape, device=comp_rgb.device)
            comp_rgb = comp_rgb + background * (1.0 - accumulated)
        if not self.training:
            torch.clamp_(comp_rgb, min=0.0, max=1.0)
        return comp_rgb


class AccumulationRenderer(nn.Module):
    """Sum of the weights along each ray (opacity)."""

    @classmethod
    def forward(cls, weights: Float[Tensor, "num_samples 1"], ray_indices: Int[Tensor, "num_samples"], num_rays: int):
        """Returns the (num_rays, 1) accumulated weights."""
        return nerfacc.accumulate_along_rays(weights[..., 0], values=None, ray_indices=ray_indices, n_rays=num_rays)


class DepthRenderer(nn.Module):
    """Expected depth along each ray: weighted mean of the sample midpoints.

    Args:
        method: only "expected" is implemented for packed samples.
    """

    def __init__(self, method: Literal["expected"] = "expected") -> None:
        super().__init__()
        if method != "expected":
            raise NotImplementedError(f"Depth method {method!r} is not implemented for packed samples.")
        self.method = method

    def forward(
        self,
        weights: Float[Tensor, "num_samples 1"],
        starts: Float[Tensor, "num_samples 1"],
        ends: Float[Tensor, "num_samples 1"],
        ray_indices: Int[Tensor, "num_samples"],
        num_rays: int,
    ) -> Float[Tensor, "num_rays 1"]:
        """Returns the (num_rays, 1) expected depths, clipped to the range of the samples."""
        eps = 1e-10
        steps = (starts + ends) / 2
        depth = nerfacc.accumulate_along_rays(weights[..., 0], values=steps, ray_indices=ray_indices, n_rays=num_rays)
        accumulation = nerfacc.accumulate_along_rays(
            weights[..., 0], values=None, ray_indices=ray_indices, n_rays=num_rays
        )
        depth = depth / (accumulation + eps)
        return torch.clip(depth, steps.min(), steps.max())
