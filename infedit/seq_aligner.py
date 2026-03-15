# Modified from https://github.com/sled-group/InfEdit/blob/main/seq_aligner.py
# Copyright 2022 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import torch

from typing import List, Optional


class ScoreParams:

    def __init__(self, gap, match, mismatch):
        self.gap = gap
        self.match = match
        self.mismatch = mismatch

    def mis_match_char(self, x, y):
        if x != y:
            return self.mismatch
        else:
            return self.match


def get_matrix(size_x, size_y, gap):
    matrix = np.zeros((size_x + 1, size_y + 1), dtype=np.int32)
    matrix[0, 1:] = (np.arange(size_y) + 1) * gap
    matrix[1:, 0] = (np.arange(size_x) + 1) * gap
    return matrix


def get_traceback_matrix(size_x, size_y):
    matrix = np.zeros((size_x + 1, size_y + 1), dtype=np.int32)
    matrix[0, 1:] = 1
    matrix[1:, 0] = 2
    matrix[0, 0] = 4
    return matrix


def global_align(x, y, score):
    matrix = get_matrix(len(x), len(y), score.gap)
    trace_back = get_traceback_matrix(len(x), len(y))
    for i in range(1, len(x) + 1):
        for j in range(1, len(y) + 1):
            left = matrix[i, j - 1] + score.gap
            up = matrix[i - 1, j] + score.gap
            diag = matrix[i - 1, j - 1] + score.mis_match_char(x[i - 1], y[j - 1])
            matrix[i, j] = max(left, up, diag)
            if matrix[i, j] == left:
                trace_back[i, j] = 1
            elif matrix[i, j] == up:
                trace_back[i, j] = 2
            else:
                trace_back[i, j] = 3
    return matrix, trace_back


def get_aligned_sequences(x, y, trace_back):
    """
    Get aligned sequences from trace back matrix
    Args:
        x: src token sequence
        y: tgt token sequence
        trace_back: trace back matrix
    Returns:
        aligned x sequence, aligned y sequence, mapper from y_idx to x_idx
    """
    x_seq = []
    y_seq = []
    i = len(x)
    j = len(y)
    mapper_y_to_x = []
    while i > 0 or j > 0:
        if trace_back[i, j] == 3:
            x_seq.append(x[i - 1])
            y_seq.append(y[j - 1])
            i = i - 1
            j = j - 1
            mapper_y_to_x.append((j, i))
        elif trace_back[i, j] == 1:
            x_seq.append('-')
            y_seq.append(y[j - 1])
            j = j - 1
            mapper_y_to_x.append((j, -1))
        elif trace_back[i, j] == 2:
            x_seq.append(x[i - 1])
            y_seq.append('-')
            i = i - 1
        elif trace_back[i, j] == 4:
            break
    mapper_y_to_x.reverse()
    return x_seq, y_seq, torch.tensor(mapper_y_to_x, dtype=torch.int64)


def get_mapper(
        src_prompt: str,
        tgt_prompt: str,
        src_prompt_highlight: str,
        tgt_prompt_highlight: str,
        tokenizer,
        device,
        max_len=77
):
    """
    Get mapper of single pair of prompts
    Args:
        src_prompt: src prompt
        tgt_prompt: tgt prompt
        src_prompt_highlight: words in src prompt that should be preserved
        tgt_prompt_highlight: words in tgt prompt that should be preserved
        tokenizer:
        device:
        max_len: max length of prompt, mapper will be padded to this length to align with the model input
    Returns:
        mapper: (max_len,) mapper[i] = j means tgt_prompt[i] is aligned with src_prompt[j]
        tgt_to_src_mask: (max_len,) 0.: tgt[i] HAS NO matching src[j]; 1.: tgt[i] HAS matching src[j]
        tgt_highlight_mask: (max_len,) a binary float-type mask indicating tgt tokens that are in tgt_prompt_highlight
        src_highlight_mask: (max_len,) a binary float-type mask indicating src tokens that are in src_prompt_highlight
    """
    src_seq = tokenizer.encode(src_prompt)
    tgt_seq = tokenizer.encode(tgt_prompt)

    src_highlight_seq = tokenizer.encode(src_prompt_highlight)
    tgt_highlight_seq = tokenizer.encode(tgt_prompt_highlight)

    score = ScoreParams(0, 1, -1)

    def _get_mapper_and_mask(src, tgt, padding):
        _, _trace_back = global_align(src, tgt, score)
        *_, _mapper_base = get_aligned_sequences(src, tgt, _trace_back)

        _mapper = torch.cat([_mapper_base[:, 1], torch.arange(len(tgt), max_len)], dim=0).long()
        _mask = _mapper.ne(-1).float()
        _mask[len(tgt):] = padding

        return _mapper, _mask

    mapper, tgt_to_src_mask = _get_mapper_and_mask(src_seq, tgt_seq, padding=1.0)
    _, tgt_highlight_mask = _get_mapper_and_mask(tgt_highlight_seq, tgt_seq, padding=0.0)
    _, src_highlight_mask = _get_mapper_and_mask(src_highlight_seq, tgt_seq, padding=0.0)

    return (
        mapper.to(device),
        tgt_to_src_mask.to(device),
        tgt_highlight_mask.to(device),
        src_highlight_mask.to(device)
    )


def get_mapper_batched(
        src_prompts: List[str],
        tgt_prompts: List[str],
        src_prompt_highlights: Optional[List[str]] = None,
        tgt_prompt_highlights: Optional[List[str]] = None,
        tokenizer=None,
        device=None,
        max_len=77
):
    mappers, tgt_to_src_masks, tgt_highlight_masks, src_highlight_masks = [], [], [], []
    for i, (src_prompt, tgt_prompt) in enumerate(zip(src_prompts, tgt_prompts)):
        src_prompt_highlight = src_prompt_highlights[i] if src_prompt_highlights is not None else ""
        tgt_prompt_highlight = tgt_prompt_highlights[i] if tgt_prompt_highlights is not None else ""

        mapper, tgt_to_src_mask, tgt_highlight_mask, src_highlight_mask = get_mapper(
            src_prompt, tgt_prompt, src_prompt_highlight, tgt_prompt_highlight, tokenizer, device, max_len
        )

        mappers.append(mapper)
        tgt_to_src_masks.append(tgt_to_src_mask)
        tgt_highlight_masks.append(tgt_highlight_mask)
        src_highlight_masks.append(src_highlight_mask)

    return (
        torch.stack(mappers),
        torch.stack(tgt_to_src_masks),
        torch.stack(tgt_highlight_masks),
        torch.stack(src_highlight_masks)
    )
