"""
LMHandler - Routes LLM requests from the RLM process and environment subprocesses.

Uses a multi-threaded socket server. Protocol: 4-byte length prefix + JSON payload.
"""

import asyncio
import dataclasses
import hashlib
import time
from socketserver import StreamRequestHandler, ThreadingTCPServer
from threading import Lock, Thread

from rlm2.clients.base_lm import BaseLM
from rlm2.core.comms_utils import LMRequest, LMResponse, socket_recv, socket_send
from rlm2.core.semantic_pruning import SemanticPruner
from rlm2.core.types import RLMChatCompletion, UsageSummary


class LMRequestHandler(StreamRequestHandler):
    """Socket handler for LLM completion requests."""

    def handle(self):
        try:
            request_data = socket_recv(self.connection)
            if not isinstance(request_data, dict):
                response = LMResponse.error_response("Request must be a JSON object")
                self._safe_send(response)
                return

            request = LMRequest.from_dict(request_data)
            handler: LMHandler = self.server.lm_handler  # type: ignore

            if request.is_batched:
                # Batched request: process multiple prompts concurrently
                response = self._handle_batched(request, handler)
            elif request.prompt:
                # Single request: process one prompt
                response = self._handle_single(request, handler)
            else:
                response = LMResponse.error_response("Missing 'prompt' or 'prompts' in request.")

            self._safe_send(response)

        except (BrokenPipeError, ConnectionError, ConnectionResetError, OSError):
            # Client disconnected - this is expected during parallel execution
            # when workers complete and close their sockets. Silently ignore.
            pass

        except Exception as e:
            # Try to send error response, but don't fail if socket is broken
            response = LMResponse.error_response(str(e))
            self._safe_send(response)

    def _safe_send(self, response: LMResponse) -> bool:
        """Send response, returning False if the socket is broken."""
        try:
            socket_send(self.connection, response.to_dict())
            return True
        except (BrokenPipeError, ConnectionError, ConnectionResetError, OSError):
            # Client disconnected - silently ignore
            return False

    def _handle_single(self, request: LMRequest, handler: "LMHandler") -> LMResponse:
        """Handle a single prompt request."""
        client = handler.get_client(request.model, request.depth)

        start_time = time.perf_counter()
        content = client.completion(request.prompt)
        end_time = time.perf_counter()

        model_usage = client.get_last_usage()
        root_model = request.model or client.model_name
        handler.record_subcall(root_model, request.prompt, model_usage.total_input_tokens)
        usage_summary = UsageSummary(model_usage_summaries={root_model: model_usage})
        return LMResponse.success_response(
            chat_completion=RLMChatCompletion(
                root_model=root_model,
                prompt=request.prompt,
                response=content,
                usage_summary=usage_summary,
                execution_time=end_time - start_time,
            )
        )

    def _handle_batched(self, request: LMRequest, handler: "LMHandler") -> LMResponse:
        """Handle a batched prompts request using async for concurrency.

        If ``handler.pruner`` is set, the batch is pruned before dispatch:
        near-duplicate prompts (by embedding similarity) collapse onto one
        representative, and — if confidence pruning is enabled — low-value
        representatives are dropped entirely. Only surviving representatives
        are actually sent through ``run_all()``; the full-length response list
        is reconstructed positionally afterward, so callers doing
        ``results[i]`` on the original batch still work.
        """
        client = handler.get_client(request.model, request.depth)
        prompts = request.prompts
        n = len(prompts)

        # rep_of[i] == i for representatives; otherwise the index of the
        # representative prompt i clustered onto. `killed` holds representative
        # indices dropped by confidence pruning (and therefore every prompt
        # clustered onto them).
        rep_of = list(range(n))
        killed: set[int] = set()

        if handler.pruner is not None and n > 1:
            rep_of = handler.pruner.cluster(prompts)
            cluster_sizes: dict[int, int] = {}
            for r in rep_of:
                cluster_sizes[r] = cluster_sizes.get(r, 0) + 1
            representatives = sorted(cluster_sizes.keys())
            clusters_formed = sum(1 for size in cluster_sizes.values() if size > 1)

            if handler.pruner.confidence_pruning:
                rep_prompts = [prompts[r] for r in representatives]
                judge_model = handler.pruner.judge_model
                judge_client = (
                    handler.get_client(judge_model, request.depth) if judge_model else client
                )
                scores = handler.pruner.score_confidence(rep_prompts, judge_client=judge_client)
                for rep, score in zip(representatives, scores, strict=True):
                    if score < handler.pruner.confidence_threshold:
                        killed.add(rep)

            reused_subcalls = sum(1 for i in range(n) if rep_of[i] != i and rep_of[i] not in killed)
            killed_subcalls = sum(1 for i in range(n) if rep_of[i] in killed)
            handler.record_semantic_pruning(
                clusters_formed=clusters_formed,
                reused_subcalls=reused_subcalls,
                killed_subcalls=killed_subcalls,
            )
        else:
            representatives = list(range(n))

        dispatch_reps = [r for r in representatives if r not in killed]
        dispatch_prompts = [prompts[r] for r in dispatch_reps]

        start_time = time.perf_counter()

        sem = asyncio.Semaphore(handler.batch_max_concurrent)

        async def run_one(prompt: str):
            async with sem:
                return await client.acompletion(prompt)

        async def run_all():
            tasks = [run_one(prompt) for prompt in dispatch_prompts]
            # return_exceptions=True so one failed call doesn't abort the whole
            # batch; failures are surfaced per-prompt as error completions below.
            return await asyncio.gather(*tasks, return_exceptions=True)

        results = asyncio.run(run_all())
        end_time = time.perf_counter()

        total_time = end_time - start_time
        per_prompt_time = total_time / len(dispatch_prompts) if dispatch_prompts else 0.0
        model_usage = (
            client.get_last_usage() if dispatch_prompts else None
        )
        root_model = request.model or client.model_name
        # ponytail: batched calls share one last-usage figure across prompts, so
        # per-prompt input tokens aren't individually known — count duplicate
        # occurrences (the number that sizes Phase 2) but attribute 0 token
        # volume here rather than a misleading average. Recorded for every
        # original prompt (not just dispatched ones) so this exact-duplicate
        # telemetry stays comparable to the unpruned base fork.
        for prompt in prompts:
            handler.record_subcall(root_model, prompt, 0)
        usage_summary = UsageSummary(model_usage_summaries={root_model: model_usage} if model_usage else {})

        rep_result: dict[int, RLMChatCompletion] = {}
        for rep, prompt, content in zip(dispatch_reps, dispatch_prompts, results, strict=True):
            if isinstance(content, BaseException):
                # Per-prompt failure: this slot returns an error; other prompts
                # still succeed. The error message is carried back to the caller.
                rep_result[rep] = RLMChatCompletion(
                    root_model=root_model,
                    prompt=prompt,
                    response="",
                    usage_summary=UsageSummary(model_usage_summaries={}),
                    execution_time=0.0,
                    error=f"llm() call failed - {content}",
                )
            else:
                rep_result[rep] = RLMChatCompletion(
                    root_model=root_model,
                    prompt=prompt,
                    response=content,
                    usage_summary=usage_summary,
                    execution_time=per_prompt_time,
                )

        chat_completions = []
        for i in range(n):
            rep = rep_of[i]
            if rep in killed:
                chat_completions.append(
                    RLMChatCompletion(
                        root_model=root_model,
                        prompt=prompts[i],
                        response="[pruned: low-confidence sub-call]",
                        usage_summary=UsageSummary(model_usage_summaries={}),
                        execution_time=0.0,
                    )
                )
            else:
                # Representative slot gets its own dispatched response;
                # clustered (non-rep) slots reuse it, tagged with their own
                # original prompt.
                chat_completions.append(dataclasses.replace(rep_result[rep], prompt=prompts[i]))

        return LMResponse.batched_success_response(chat_completions=chat_completions)


class ThreadingLMServer(ThreadingTCPServer):
    """Multi-threaded TCP server for LM requests."""

    daemon_threads = True
    allow_reuse_address = True


class LMHandler:
    """
    Handles all LM calls from the RLM main process and environment subprocesses.

    Uses a multi-threaded socket server for concurrent requests.
    Protocol: 4-byte big-endian length prefix + JSON payload.
    """

    def __init__(
        self,
        client: BaseLM,
        host: str = "127.0.0.1",
        port: int = 0,  # auto-assign available port
        other_backend_client: BaseLM | None = None,
        batch_max_concurrent: int = 16,
        pruner: SemanticPruner | None = None,
    ):
        self.default_client = client
        self.other_backend_client = other_backend_client
        self.clients: dict[str, BaseLM] = {}
        self.host = host
        self._server: ThreadingLMServer | None = None
        self._thread: Thread | None = None
        self._port = port
        self.batch_max_concurrent = batch_max_concurrent
        self.pruner = pruner

        # Duplicate-sub-call telemetry (Phase 0.1). One LMHandler is created per
        # RLM.completion() call (see RLM._spawn_completion_context), so this is
        # automatically per-completion scoped. Measures the ceiling of what
        # Phase 2 sub-call memoization could save; no caching happens here.
        self._seen_subcall_keys: set[tuple[str, str]] = set()
        self._subcall_lock = Lock()
        self.duplicate_subcalls = 0
        self.duplicate_subcall_input_tokens = 0

        # Semantic pruning telemetry (additive to the above; only populated
        # when `pruner` is set). Same per-completion scoping as above.
        self.semantic_pruned_subcalls = 0
        self.low_confidence_pruned_subcalls = 0
        self.semantic_clusters_formed = 0

        self.register_client(client.model_name, client)

    def record_semantic_pruning(
        self, clusters_formed: int, reused_subcalls: int, killed_subcalls: int
    ) -> None:
        """Record one batch's semantic/confidence pruning outcome. Thread-safe."""
        with self._subcall_lock:
            self.semantic_clusters_formed += clusters_formed
            self.semantic_pruned_subcalls += reused_subcalls
            self.low_confidence_pruned_subcalls += killed_subcalls

    def record_subcall(self, model: str, prompt: str, input_tokens: int = 0) -> None:
        """Record a dispatched sub-call; count it if the (model, prompt) pair
        was already seen this completion. Thread-safe: the socket server handles
        requests concurrently."""
        key = (model or "", hashlib.sha256(str(prompt).encode("utf-8")).hexdigest())
        with self._subcall_lock:
            if key in self._seen_subcall_keys:
                self.duplicate_subcalls += 1
                self.duplicate_subcall_input_tokens += input_tokens
            else:
                self._seen_subcall_keys.add(key)

    def register_client(self, model_name: str, client: BaseLM) -> None:
        """Register a client for a specific model name."""
        self.clients[model_name] = client

    def get_client(self, model: str | None = None, depth: int = 0) -> BaseLM:
        """Get client by model name or depth, or return default.

        Routing logic:
        - depth=0: use default_client (main backend)
        - depth=1: use other_backend_client if it exists, otherwise default_client
        - If model is specified and exists in clients, use that (overrides depth routing)
        """
        if model and model in self.clients:
            return self.clients[model]

        # Route based on depth
        if depth == 1 and self.other_backend_client is not None:
            return self.other_backend_client

        return self.default_client

    @property
    def port(self) -> int:
        """Get the actual port (useful when auto-assigned)."""
        if self._server:
            return self._server.server_address[1]
        return self._port

    @property
    def address(self) -> tuple[str, int]:
        """Get (host, port) tuple for connecting."""
        return (self.host, self.port)

    def start(self) -> tuple[str, int]:
        """Start the socket server in a background thread. Returns (host, port)."""
        if self._server is not None:
            return self.address

        self._server = ThreadingLMServer((self.host, self._port), LMRequestHandler)
        self._server.lm_handler = self  # type: ignore

        self._thread = Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

        return self.address

    def stop(self):
        """Stop the socket server."""
        if self._server:
            self._server.shutdown()
            self._server = None
            self._thread = None

    def completion(self, prompt: str, model: str | None = None) -> str:
        """Direct completion call (for main process use)."""
        return self.get_client(model).completion(prompt)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False

    def get_usage_summary(self) -> UsageSummary:
        """Get the usage summary for all clients, merged into a single dict."""
        merged = {}
        # Include default client
        default_summary = self.default_client.get_usage_summary()
        merged.update(default_summary.model_usage_summaries)
        # Include other backend client if it exists
        if self.other_backend_client is not None:
            other_summary = self.other_backend_client.get_usage_summary()
            merged.update(other_summary.model_usage_summaries)
        # Include all registered clients
        for client in self.clients.values():
            client_summary = client.get_usage_summary()
            merged.update(client_summary.model_usage_summaries)
        return UsageSummary(
            model_usage_summaries=merged,
            duplicate_subcalls=self.duplicate_subcalls,
            duplicate_subcall_input_tokens=self.duplicate_subcall_input_tokens,
            semantic_pruned_subcalls=self.semantic_pruned_subcalls,
            low_confidence_pruned_subcalls=self.low_confidence_pruned_subcalls,
            semantic_clusters_formed=self.semantic_clusters_formed,
        )
