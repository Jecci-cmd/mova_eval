import logging
from pathlib import Path
from typing import List

import torch
import torchvision.transforms.v2 as v2
from torch.utils.data import Dataset

from av_bench.data.ib_data import SpatialCrop
from av_bench.data.media_dataset import (
    _IMAGEBIND_SIZE,
    _SYNC_SIZE,
    error_avoidance_collate,
    video_transform,
)

log = logging.getLogger()


class VideoDataset(Dataset):
    def __init__(
        self,
        datalist: List[Path],
        duration_sec: float = 8.0,
        limit_num=None,
        synchformer_resample: bool = False,
    ):
        self.datalist = datalist[:limit_num] if limit_num is not None else datalist
        self.duration_sec = duration_sec
        self.synchformer_resample = synchformer_resample

        self.ib_transform = v2.Compose([
            v2.Resize(_IMAGEBIND_SIZE, interpolation=v2.InterpolationMode.BICUBIC),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711]),
        ])
        self.sync_transform = v2.Compose([
            v2.Resize(_SYNC_SIZE, interpolation=v2.InterpolationMode.BICUBIC),
            v2.CenterCrop(_SYNC_SIZE),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        self.crop = SpatialCrop(_IMAGEBIND_SIZE, 3)

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx: int):
        while True:
            try:
                filename = self.datalist[idx]
                ib_video, sync_video = video_transform(
                    filename,
                    self.duration_sec,
                    self.ib_transform,
                    self.sync_transform,
                    self.crop,
                    synchformer_resample=self.synchformer_resample,
                )
                return {
                    'name': filename.stem,
                    'ib_video': ib_video,
                    'sync_video': sync_video,
                }
            except Exception as e:
                log.error(f'Error loading {self.datalist[idx]}: {e}')
                idx = (idx + 1) % len(self.datalist)
