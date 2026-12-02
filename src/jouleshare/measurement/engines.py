"""vLLM engines used for measurement: a static-batch runner and a continuous-batching runner."""
from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerationResult:
    input_tokens: list[int]
    output_tokens: list[int]


def filter_kwargs(callable_obj: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only the keyword arguments that ``callable_obj`` accepts."""
    sig = inspect.signature(callable_obj)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


class VllmBatchRunner:
    """Serves every prompt of a subset at once as one static batch (offline ``LLM.generate``)."""

    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
        enable_prefix_caching: bool = False,
        trust_remote_code: bool = True,
        apply_chat_template: bool = True,
    ) -> None:
        from vllm import LLM

        kwargs = {
            "model": model_path,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enable_prefix_caching": enable_prefix_caching,
            "trust_remote_code": trust_remote_code,
        }
        self.llm = LLM(**filter_kwargs(LLM, kwargs))
        self.tokenizer = self.llm.get_tokenizer()
        self.apply_chat_template = apply_chat_template

    def format_prompt(self, prompt: str) -> str:
        if not self.apply_chat_template:
            return prompt
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def generate(
        self,
        prompts: list[str],
        max_tokens: int,
        temperature: float = 0.0,
        ignore_eos: bool = True,
    ) -> GenerationResult:
        from vllm import SamplingParams

        formatted = [self.format_prompt(p) for p in prompts]
        sp_kwargs = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "ignore_eos": ignore_eos,
        }
        sampling_params = SamplingParams(**filter_kwargs(SamplingParams, sp_kwargs))
        outputs = self.llm.generate(formatted, sampling_params)
        input_tokens: list[int] = []
        output_tokens: list[int] = []
        for out in outputs:
            prompt_token_ids = getattr(out, "prompt_token_ids", None)
            if prompt_token_ids is None:
                prompt_token_ids = self.tokenizer.encode(out.prompt, add_special_tokens=False)
            input_tokens.append(len(prompt_token_ids))
            if out.outputs:
                token_ids = getattr(out.outputs[0], "token_ids", None) or []
                output_tokens.append(len(token_ids))
            else:
                output_tokens.append(0)
        return GenerationResult(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )



@dataclass
class ArrivalRequest:
    request_id: str
    prompt: str
    arrival_offset_sec: float = 0.0


@dataclass
class RequestTiming:
    request_id: str
    arrival_offset_sec: float
    output_tokens: int = 0
    input_tokens: int = 0


@dataclass
class ReplayResult:
    # Time window of the whole replay. NVML energy is integrated over this window.
    start_monotonic: float
    end_monotonic: float
    start_wall: float
    end_wall: float
    timings: list[RequestTiming] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return self.end_monotonic - self.start_monotonic


class AsyncContinuousRunner:
    """Submits each request of a subset to one persistent ``AsyncLLMEngine`` at its arrival offset.

    vLLM's iteration-level scheduler interleaves prefill and decode across the requests in
    flight. One ``replay()`` call is one replay of a subset.
    """

    def __init__(
        self,
        model_path: str,
        *,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
        enable_prefix_caching: bool = False,
        trust_remote_code: bool = True,
        apply_chat_template: bool = True,
    ) -> None:
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        kwargs: dict[str, Any] = {
            "model": model_path,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enable_prefix_caching": enable_prefix_caching,
            "trust_remote_code": trust_remote_code,
            # Disable the engine's own request logging spam during sweeps.
            "disable_log_requests": True,
        }
        # One persistent event loop for the whole runner lifetime. vLLM's
        # AsyncLLMEngine binds its background engine-step loop to the running
        # event loop on first use; using asyncio.run() per replay would close
        # that loop and hang every subsequent replay. So we own the loop and
        # drive all replays on it via run_until_complete.
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        engine_args = AsyncEngineArgs(**filter_kwargs(AsyncEngineArgs, kwargs))
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        self.apply_chat_template = apply_chat_template
        # Load the tokenizer directly, so chat-template formatting is identical to the
        # static VllmBatchRunner and both regimes see the same input tokens.
        self._tokenizer = None
        if apply_chat_template:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=trust_remote_code
            )

    def _format(self, prompt: str) -> str:
        if not self.apply_chat_template or self._tokenizer is None:
            return prompt
        return self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    async def _drive_one(
        self,
        req: ArrivalRequest,
        sampling_params: Any,
        t0: float,
        timing: RequestTiming,
    ) -> None:
        delay = req.arrival_offset_sec - (time.monotonic() - t0)
        if delay > 0:
            await asyncio.sleep(delay)
        prompt = self._format(req.prompt)
        gen = self.engine.generate(prompt, sampling_params, req.request_id)
        last_output = None
        async for out in gen:
            last_output = out
        if last_output is not None:
            prompt_ids = getattr(last_output, "prompt_token_ids", None) or []
            timing.input_tokens = len(prompt_ids)
            outs = getattr(last_output, "outputs", None)
            if outs:
                timing.output_tokens = len(outs[0].token_ids)

    async def _replay_async(
        self, requests: list[ArrivalRequest], sampling_params: Any
    ) -> ReplayResult:
        t0 = time.monotonic()
        t0_wall = time.time()
        timings = [
            RequestTiming(request_id=r.request_id, arrival_offset_sec=r.arrival_offset_sec)
            for r in requests
        ]
        tasks = [
            asyncio.create_task(self._drive_one(r, sampling_params, t0, t))
            for r, t in zip(requests, timings)
        ]
        await asyncio.gather(*tasks)
        return ReplayResult(
            start_monotonic=t0,
            end_monotonic=time.monotonic(),
            start_wall=t0_wall,
            end_wall=time.time(),
            timings=timings,
        )

    def replay(
        self,
        requests: list[ArrivalRequest],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        ignore_eos: bool = True,
    ) -> ReplayResult:
        """Run one counterfactual replay of ``requests`` under continuous batching."""
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            ignore_eos=ignore_eos,
        )
        return self._loop.run_until_complete(
            self._replay_async(requests, sampling_params)
        )

    def close(self) -> None:
        if self._loop is not None and not self._loop.is_closed():
            self._loop.close()
