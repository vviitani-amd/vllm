# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
import torch.nn as nn

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

logger = init_logger(__name__)


class MTPSpeculator(TargetDependentARSpeculator):
    share_mtp_topk_indices: bool = False
    # InputBatch of the propose() in progress, None in dummy runs.
    _kept_attn_batch = None
    # self.attn_groups narrowed to the MTP attention layer.
    _kept_attn_groups = None

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.vllm_config)
        if hasattr(draft_model.model, "set_prefill_rows"):
            # bind before capture; replay reads the indices updated in place
            # by prepare_prefill_inputs, including rejected and padded rows.
            draft_model.model.set_prefill_rows(self.last_token_indices)
        spec_config = self.vllm_config.speculative_config
        draft_hf_config = (
            spec_config.draft_model_config.hf_config
            if spec_config is not None
            else None
        )
        # Detect index_share_for_mtp_iteration. When True, the proposer
        # toggles skip_topk so step 0 computes MTP's own indices and
        # steps 1+ reuse them.
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        return draft_model

    def propose(self, input_batch, *args, **kwargs):
        self._kept_attn_batch = None if kwargs.get("dummy_run") else input_batch
        try:
            return super().propose(input_batch, *args, **kwargs)
        finally:
            self._kept_attn_batch = None

    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        skip_sample: bool = False,
    ) -> None:
        # Draft pass 1 only: the predictor runs the post-attention work on the
        # last token of each of the num_reqs requests. Under graph capture this
        # is called once per captured shape, with that shape's request count.
        predictor = self.model.model
        prune = self.pcp_manager is None and hasattr(predictor, "set_prefill_num_reqs")
        kept_md = None
        if (
            prune
            and predictor.wants_kept_row_attn
            and cudagraph_runtime_mode == CUDAGraphMode.NONE
            and attn_metadata is not None
            and self._kept_attn_batch is not None
            and num_reqs < num_tokens
        ):
            kept_md = self._build_kept_row_attn_metadata(num_reqs)
        if prune:
            predictor.set_prefill_num_reqs(num_reqs)
            predictor.set_kept_row_attn_metadata(kept_md)
        try:
            super()._prefill(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                mm_inputs=mm_inputs,
                skip_sample=skip_sample,
            )
        finally:
            if prune:
                predictor.set_prefill_num_reqs(None)
                predictor.set_kept_row_attn_metadata(None)

    def _build_kept_row_attn_metadata(self, num_reqs: int) -> Any:
        """Attention metadata with one query per request, at each request's
        last-token row, for the MTP attention layer only."""
        layer_name = self.model.model.kept_row_attn_layer_name
        if self._kept_attn_groups is None:
            self._kept_attn_groups = [
                [g for g in groups if layer_name in g.layer_names]
                for groups in self.attn_groups
            ]
            self._kept_query_start_loc = torch.arange(
                self.max_num_reqs + 1, dtype=torch.int32, device=self.device
            )
            self._kept_seq_lens = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )

            # TEMP: stage 2 bring-up
            def builders(groups_by_kv_group):
                return [
                    (g.backend.get_name(), id(g.get_metadata_builder()))
                    for groups in groups_by_kv_group
                    for g in groups
                    if layer_name in g.layer_names
                ]

            # TEMP: stage 2 bring-up
            logger.info(
                "MTP stage 2 builders for %s: %d group(s), draft %s, target %s",
                layer_name,
                sum(1 for groups in self._kept_attn_groups if groups),
                builders(self.attn_groups),
                builders(self.target_attn_groups),
            )
        assert self._kept_attn_batch is not None
        rows = self.last_token_indices[:num_reqs]
        positions = self.input_buffers.positions[rows]
        self._kept_seq_lens[:num_reqs] = positions + 1
        attn_metadata = build_attn_metadata(
            attn_groups=self._kept_attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_reqs,
            query_start_loc_gpu=self._kept_query_start_loc[: num_reqs + 1],
            query_start_loc_cpu=torch.from_numpy(self.arange_np[: num_reqs + 1]),
            max_query_len=1,
            seq_lens=self._kept_seq_lens,
            max_seq_len=self.draft_max_seq_len,
            block_tables=[bt[:num_reqs] for bt in self.block_tables.input_block_tables],
            slot_mappings=self.block_tables.slot_mappings[:, rows],
            kv_cache_config=self.kv_cache_config,
            seq_lens_cpu_upper_bound=self._kept_attn_batch.seq_lens_cpu_upper_bound,
            positions=positions,
            is_prefilling=self.draft_is_prefilling[:num_reqs],
        )
        return attn_metadata[layer_name]

    def on_prefill_begin(self, num_reqs: int) -> None:
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_prefill_end(self, num_reqs: int) -> None:
        predictor = self.model.model
        if getattr(predictor, "topk_compacted", False):
            # The model compacted the top-k before attention.
            predictor.topk_compacted = False
            # TEMP: stage 2 bring-up
            logger.info_once(
                "MTP stage 2: model compacted the top-k, sharing %s",
                self.share_mtp_topk_indices,
            )
            return
        # Step 0 (prefill) wrote topk indices for every query token in the
        # multi-token batch. Compact them down to each request's last token so
        # steps 1+ can reuse them from the shared buffer.
        if self.share_mtp_topk_indices and self.num_speculative_steps > 1:
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        # Switch to reuse mode so draft steps 1+ skip the indexer op and read
        # the indices that step 0 wrote into the shared buffer.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def on_multi_step_decode_end(self, num_reqs: int) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)
