import argparse
from pathlib import Path


def get_eval_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_audio', type=Path, default=None)
    parser.add_argument('--gt_cache', type=Path, default=None)
    parser.add_argument('--audio_length', type=float, default=8.0)
    parser.add_argument('--num_workers', type=int, default=32)
    parser.add_argument('--gt_batch_size', type=int, default=4)
    return parser
