import asyncio
import json
import logging
import os
import time
from pathlib import Path
from traceback import format_exc
from typing import Callable

import anthropic.types
from anthropic import AccessTokenProvider, AsyncAnthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from safetytooling.data_models import LLMResponse, Prompt

from .model import InferenceAPIModel

ANTHROPIC_MODELS = {
    "claude-3-5-sonnet-latest",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-sonnet-20240620",
    "claude-3-5-haiku-20241022",
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229",
    "claude-3-haiku-20240307",
    "research-claude-cabernet",
    "claude-3-7-sonnet-20250219",
}
VISION_MODELS = {
    "claude-3-5-sonnet-20241022",
    "claude-3-5-sonnet-20240620",
    "claude-3-opus-20240229",
    "claude-3-7-sonnet-20250219",
}
LOGGER = logging.getLogger(__name__)



# Models that reject the classic sampling knobs (the API answers 400 "`temperature` is deprecated for this model").
# Callers throughout science_synth_facts pass temperature=1 unconditionally, so the adapter drops the knobs here.
NO_SAMPLING_KWARGS_MODEL_PREFIXES: tuple[str, ...] = ("claude-sonnet-5", "claude-opus-5", "claude-fable")
UNSUPPORTED_SAMPLING_KWARGS: tuple[str, ...] = ("temperature", "top_p", "top_k")
# Models that think by default (adaptive) when the request carries no ``thinking`` block. Thinking tokens count
# against ``max_tokens``, so a caller sized for text alone (the 2000-token default of the belief-eval generators) can
# get a thinking-only reply and a "returned a response with no text" error. For these models the adapter sends
# ``thinking={"type": "disabled"}`` unless the caller passes ``thinking`` itself (Fable rejects an explicit thinking
# parameter and is therefore not listed).
DEFAULT_THINKING_DISABLED_MODEL_PREFIXES: tuple[str, ...] = ("claude-sonnet-5", "claude-opus-5")


def strip_unsupported_sampling_kwargs(model_id: str, kwargs: dict) -> dict:
    """Adapt sampling kwargs to models that reject or reinterpret them (pure; returns a new dict).

    Parameters
    ----------
    model_id : str
        Anthropic model id.
    kwargs : dict
        Sampling kwargs bound for ``messages.create``.

    Returns
    -------
    dict
        ``kwargs`` unchanged for other models. For a model in :data:`NO_SAMPLING_KWARGS_MODEL_PREFIXES` the
        ``temperature`` / ``top_p`` / ``top_k`` keys are dropped; for a model in
        :data:`DEFAULT_THINKING_DISABLED_MODEL_PREFIXES` a missing ``thinking`` key is set to ``{"type": "disabled"}``.
    """
    out = dict(kwargs)
    if model_id.startswith(NO_SAMPLING_KWARGS_MODEL_PREFIXES):
        out = {k: v for k, v in out.items() if k not in UNSUPPORTED_SAMPLING_KWARGS}
    if model_id.startswith(DEFAULT_THINKING_DISABLED_MODEL_PREFIXES) and "thinking" not in out:
        out["thinking"] = {"type": "disabled"}
    return out


# The two replies the API gives once a spend limit is reached (local patch). Neither clears on a retry: the usage
# tier's monthly cap answers HTTP 429 ``rate_limit_error`` with ``error.details.error_code`` set to the code below and
# no ``retry-after`` header (access resumes on the 1st of the next month); a limit the customer configured answers
# HTTP 400 ``invalid_request_error`` with a message that starts with the sentence below.
SPEND_LIMIT_ERROR_CODE = "enforced_spend_limit_reached"
OWN_SPEND_LIMIT_SENTENCE = "You have reached your specified API usage limits"


def _is_spend_limit_error(exc: BaseException) -> bool:
    """Whether an SDK error reports a spend limit, i.e. a failure that no retry clears (pure; local patch).

    True for an error with ``status_code`` 429 whose body carries ``error.details.error_code ==
    "enforced_spend_limit_reached"``, and for one with ``status_code`` 400 whose error message starts with "You have
    reached your specified API usage limits". The body may be the parsed JSON with or without the outer ``{"type":
    "error", "error": {...}}`` wrapper; when it is not a mapping (None, raw text) the error's own text is searched
    for the code / the sentence instead. Any other error, an ordinary 429 included, is False.
    """
    status = getattr(exc, "status_code", None)
    if status not in (429, 400):
        return False
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return (SPEND_LIMIT_ERROR_CODE if status == 429 else OWN_SPEND_LIMIT_SENTENCE) in str(exc)
    error = body["error"] if isinstance(body.get("error"), dict) else body
    if status == 429:
        details = error.get("details")
        return isinstance(details, dict) and details.get("error_code") == SPEND_LIMIT_ERROR_CODE
    message = error.get("message")
    return isinstance(message, str) and message.startswith(OWN_SPEND_LIMIT_SENTENCE)


def _batch_spend_limit_error_text(error: object) -> str | None:
    """The serialised ``error`` of an errored Message Batch result when it reports a spend limit, else None (pure; local patch).

    The shape of such a result is not documented for this case, so the check is on the serialised error
    (``model_dump_json()`` of the SDK model, ``json.dumps`` of a mapping, else ``str``): it reports a spend limit
    when that text contains the spend-limit error code or the customer-set limit's sentence.
    """
    if hasattr(error, "model_dump_json"):
        text = error.model_dump_json()
    elif isinstance(error, dict):
        text = json.dumps(error, default=str)
    else:
        text = str(error)
    return text if SPEND_LIMIT_ERROR_CODE in text or OWN_SPEND_LIMIT_SENTENCE in text else None


def anthropic_client_kwargs(api_key: str | None, credentials: AccessTokenProvider | None) -> dict:
    """Constructor kwargs for ``anthropic.Anthropic`` / ``AsyncAnthropic`` from one credential (local patch).

    Exactly one of ``api_key`` / ``credentials`` may be given; with neither, the SDK resolves
    from the environment (``ANTHROPIC_API_KEY``, else the workload-identity variables).
    Identity-linked org *keys* (fellows orgs since ~2026-08-30) reject requests without an
    ``anthropic-workspace-id`` header, so ``ANTHROPIC_WORKSPACE_ID`` is forwarded when a key is
    in play (explicit, or in the environment). Federation tokens are already workspace-scoped
    and do not accept per-request workspace selection, so no header goes with ``credentials``.

    Raises:
        TypeError: both ``api_key`` and ``credentials`` given.
    """
    if api_key and credentials is not None:
        raise TypeError("pass anthropic_api_key or anthropic_credentials, not both")
    kwargs: dict = {}
    if credentials is not None:
        kwargs["credentials"] = credentials
        return kwargs
    if api_key:
        kwargs["api_key"] = api_key
    workspace_id = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    if workspace_id and (api_key or os.environ.get("ANTHROPIC_API_KEY")):
        kwargs["default_headers"] = {"anthropic-workspace-id": workspace_id}
    return kwargs


class AnthropicChatModel(InferenceAPIModel):
    def __init__(
        self,
        num_threads: int,
        prompt_history_dir: Path | None = None,
        anthropic_api_key: str | None = None,
        anthropic_credentials: AccessTokenProvider | None = None,
    ):
        """``anthropic_credentials`` (an SDK access-token provider such as
        ``WorkloadIdentityCredentials``) and ``anthropic_api_key`` are mutually exclusive; with
        neither, the SDK resolves credentials from the environment (``ANTHROPIC_API_KEY``, or the
        workload-identity variables). Local patch."""
        self.num_threads = num_threads
        self.prompt_history_dir = prompt_history_dir
        self.aclient = AsyncAnthropic(**anthropic_client_kwargs(anthropic_api_key, anthropic_credentials))

        self.available_requests = asyncio.BoundedSemaphore(int(self.num_threads))
        self.kwarg_change_name = {"stop": "stop_sequences"}

    async def __call__(
        self,
        model_id: str,
        prompt: Prompt,
        print_prompt_and_response: bool,
        max_attempts: int,
        is_valid=lambda x: True,
        **kwargs,
    ) -> list[LLMResponse]:
        start = time.time()

        if prompt.contains_image():
            assert model_id in VISION_MODELS, f"Model {model_id} does not support images"

        # Rename based on kwarg_change_name
        for k, v in self.kwarg_change_name.items():
            if k in kwargs:
                kwargs[v] = kwargs[k]
                del kwargs[k]

        # Special case: ignore seed parameter since it's used for caching in safety-tooling
        # Other surplus parameters will still raise an error
        if "seed" in kwargs:
            del kwargs["seed"]
        kwargs = strip_unsupported_sampling_kwargs(model_id, kwargs)

        sys_prompt, chat_messages = prompt.anthropic_format()
        prompt_file = self.create_prompt_history_file(prompt, model_id, self.prompt_history_dir)

        LOGGER.debug(f"Making {model_id} call")
        response: anthropic.types.Message | None = None
        duration = None

        async with self.available_requests:
            error_list = []
            last_exc: Exception | None = None
            for i in range(max_attempts):
                try:
                    api_start = time.time()

                    response = await self.aclient.messages.create(
                        messages=chat_messages,
                        model=model_id,
                        max_tokens=kwargs.pop("max_tokens", 2000),
                        **kwargs,
                        **(dict(system=sys_prompt) if sys_prompt else {}),
                    )

                    api_duration = time.time() - api_start
                    if not is_valid(response):
                        raise RuntimeError(f"Invalid response according to is_valid {response}")
                except (TypeError, anthropic.NotFoundError) as e:
                    raise e
                except Exception as e:
                    if _is_spend_limit_error(e):
                        # No attempt can succeed until access resumes, so the caller gets the SDK error at once.
                        raise
                    last_exc = e
                    error_info = (
                        f"Exception Type: {type(e).__name__}, Error Details: {str(e)}, Traceback: {format_exc()}"
                    )
                    LOGGER.warn(f"Encountered API error: {error_info}.\nRetrying now. (Attempt {i})")
                    error_list.append(error_info)
                    api_duration = time.time() - api_start
                    # Cap the exponential backoff: uncapped 1.5**i reaches
                    # ~7h by attempt 25, stalling sweeps on persistent 529s.
                    await asyncio.sleep(min(1.5**i, 60.0))
                else:
                    break

        duration = time.time() - start
        LOGGER.debug(f"Completed call to {model_id} in {duration}s")
        if response is None:
            if model_id == "research-claude-cabernet":
                LOGGER.error(f"Failed to get a response for {prompt} from any API after {max_attempts} attempts.")
                # check for numbers of different kinds of errors
                n_prompt_blocked_errs = len([e for e in error_list if "Prompt blocked" in e])
                n_try_again_errs = len([e for e in error_list if "try again later" in e])
                LOGGER.error(
                    f"Encountered {n_prompt_blocked_errs} prompt blocked errors and {n_try_again_errs} try again later errors"
                )
                if n_prompt_blocked_errs > n_try_again_errs:
                    stop_reason = "prompt_blocked"
                    response = LLMResponse(
                        model_id=model_id,
                        completion="",
                        stop_reason=stop_reason,
                        duration=duration,
                        api_duration=api_duration,
                        cost=0,
                    )
                else:
                    response = LLMResponse(
                        model_id=model_id,
                        completion="",
                        stop_reason="api_error",
                        duration=duration,
                        api_duration=api_duration,
                        cost=0,
                    )
            else:
                raise RuntimeError(f"Failed to get a response from the API after {max_attempts} attempts.") from last_exc

        elif len(response.content) == 0:
            # The API can return a message with no content blocks at all (seen 2026-10-01 with
            # claude-sonnet-4-5 judging bee_speed downstream-task answers). Hand back an empty
            # completion carrying the API's stop_reason so the caller can mark that sample
            # unjudged; raising on content[0] here took whole grading sweeps down with it.
            LOGGER.warning(
                f"{model_id} returned a message with no content blocks (stop_reason={response.stop_reason!r}); "
                "returning an empty completion"
            )
            response = LLMResponse(
                model_id=model_id,
                completion="",
                stop_reason=response.stop_reason or "unknown",
                duration=duration,
                api_duration=api_duration,
                cost=0,
            )
        else:
            is_reasoning = response.content[0].type == "thinking"
            assert (
                is_reasoning or len(response.content) == 1
            ), "Anthropic reasoning models don't support multiple completions"

            if is_reasoning and not hasattr(response.content[-1], "text"):
                # A thinking block with no text block after it (seen 2026-10-01 with claude-sonnet-4-5 as a
                # judge): same treatment as an empty content list — an empty completion the caller can mark
                # unjudged, instead of failing the whole sweep.
                LOGGER.warning(
                    f"{model_id} returned thinking but no text block (stop_reason={response.stop_reason!r}); "
                    "returning an empty completion"
                )
                response = LLMResponse(
                    model_id=model_id,
                    completion="",
                    stop_reason=response.stop_reason or "unknown",
                    duration=duration,
                    api_duration=api_duration,
                    cost=0,
                    reasoning_content=getattr(response.content[0], "thinking", None),
                )
            elif is_reasoning:
                response = LLMResponse(
                    model_id=model_id,
                    completion=response.content[-1].text,
                    stop_reason=response.stop_reason,
                    duration=duration,
                    api_duration=api_duration,
                    cost=0,
                    reasoning_content=response.content[0].thinking,
                )
            else:
                response = LLMResponse(
                    model_id=model_id,
                    completion=response.content[0].text,
                    stop_reason=response.stop_reason,
                    duration=duration,
                    api_duration=api_duration,
                    cost=0,
                )

        responses = [response]

        self.add_response_to_prompt_file(prompt_file, responses)
        if print_prompt_and_response:
            prompt.pretty_print(responses)

        return responses

    def make_stream_api_call(
        self,
        model_id: str,
        prompt: Prompt,
        max_tokens: int,
        **params,
    ) -> anthropic.AsyncMessageStreamManager:
        sys_prompt, chat_messages = prompt.anthropic_format()
        return self.aclient.messages.stream(
            model=model_id,
            messages=chat_messages,
            **(dict(system=sys_prompt) if sys_prompt else {}),
            max_tokens=max_tokens,
            **params,
        )


class AnthropicModelBatch:
    def __init__(self, anthropic_api_key: str | None = None, anthropic_credentials: AccessTokenProvider | None = None):
        """Same credential rules as ``AnthropicChatModel`` (local patch)."""
        self.client = anthropic.Anthropic(**anthropic_client_kwargs(anthropic_api_key, anthropic_credentials))

    def create_message_batch(self, requests: list[dict]) -> dict:
        """Create a batch of messages."""
        return self.client.messages.batches.create(requests=requests)

    def retrieve_message_batch(self, batch_id: str) -> dict:
        """Retrieve a message batch."""
        return self.client.messages.batches.retrieve(batch_id)

    async def poll_message_batch(self, batch_id: str) -> dict:
        """Poll a message batch until it is completed."""
        message_batch = None
        minutes_elapsed = 0
        while True:
            message_batch = self.retrieve_message_batch(batch_id)
            if message_batch.processing_status == "ended":
                return message_batch
            if minutes_elapsed % 60 == 59:
                LOGGER.debug(f"Batch {batch_id} is still processing... ({minutes_elapsed} minutes elapsed)")
                print(f"Batch {batch_id} is still processing... ({minutes_elapsed} minutes elapsed)")
            await asyncio.sleep(60)  # Sleep for 1 minute
            minutes_elapsed += 1

    def list_message_batches(self, limit: int = 20) -> list[dict]:
        """List all message batches in the workspace."""
        return [batch for batch in self.client.messages.batches.list(limit=limit)]

    def retrieve_message_batch_results(self, batch_id: str) -> list[dict]:
        """Retrieve results of a message batch."""
        return [result for result in self.client.messages.batches.results(batch_id)]

    def cancel_message_batch(self, batch_id: str) -> dict:
        """Cancel a message batch."""
        return self.client.messages.batches.cancel(batch_id)

    def get_custom_id(self, index: int, prompt: Prompt) -> str:
        """Generate a custom ID for a batch request using index and prompt hash."""
        hash_str = prompt.model_hash()
        return f"{index}_{hash_str}"

    def prompts_to_requests(self, model_id: str, prompts: list[Prompt], max_tokens: int, **kwargs) -> list[Request]:
        # Special case: ignore seed parameter since it's used for caching in safety-tooling
        # Other surplus parameters will still raise an error
        if "seed" in kwargs:
            del kwargs["seed"]
        kwargs = strip_unsupported_sampling_kwargs(model_id, kwargs)

        requests = []
        for i, prompt in enumerate(prompts):
            sys_prompt, chat_messages = prompt.anthropic_format()
            requests.append(
                Request(
                    custom_id=self.get_custom_id(i, prompt),
                    params=MessageCreateParamsNonStreaming(
                        model=model_id,
                        messages=chat_messages,
                        max_tokens=max_tokens,
                        **(dict(system=sys_prompt) if sys_prompt else {}),
                        **kwargs,
                    ),
                )
            )
        return requests

    async def __call__(
        self,
        model_id: str,
        prompts: list[Prompt],
        max_tokens: int,
        log_dir: Path | None = None,
        batch_id_callback: Callable[[str], None] | None = None,
        **kwargs,
    ) -> tuple[list[LLMResponse], str]:
        assert max_tokens is not None, "Anthropic batch API requires max_tokens to be specified"
        start = time.time()

        custom_ids = [self.get_custom_id(i, prompt) for i, prompt in enumerate(prompts)]
        set_custom_ids = set(custom_ids)
        assert len(set_custom_ids) == len(custom_ids), "Duplicate custom IDs found"

        requests = self.prompts_to_requests(model_id, prompts, max_tokens, **kwargs)
        batch_response = self.create_message_batch(requests=requests)
        batch_id = batch_response.id

        # Invoke the callback with the batch_id
        if batch_id_callback and batch_id:
            try:
                batch_id_callback(batch_id)
            except Exception as e:
                LOGGER.error(f"Error in batch_id_callback for batch {batch_id}: {e}")

        if log_dir is not None:
            log_file = log_dir / f"batch_id_{batch_id}.json"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(log_file, "w") as f:
                json.dump(batch_response.model_dump(mode="json"), f)
        print(f"Batch {batch_id} created with {len(prompts)} requests")

        _ = await self.poll_message_batch(batch_id)

        results = self.retrieve_message_batch_results(batch_id)
        LOGGER.info(f"{results[0]=}")

        responses_dict = {}
        for result in results:
            if result.result.type == "succeeded":
                content = result.result.message.content

                # Safely extract text and thinking content
                text_content = None
                reasoning_content = None  # We can extract this even if not used by LLMResponse yet
                if content:
                    for block in content:
                        if block.type == "text" and hasattr(block, "text"):
                            text_content = block.text
                        elif block.type == "thinking" and hasattr(block, "thinking"):
                            reasoning_content = block.thinking

                text = text_content if text_content else ""

                assert result.custom_id in set_custom_ids
                responses_dict[result.custom_id] = LLMResponse(
                    model_id=model_id,
                    completion=text,
                    stop_reason=result.result.message.stop_reason,
                    duration=None,  # Batch does not track individual durations
                    api_duration=None,
                    cost=0,
                    batch_custom_id=result.custom_id,
                    reasoning_content=reasoning_content,
                )
            elif result.result.type == "errored":
                # Any other errored request stays a None response below. A spend-limit error means the rest of the
                # batch (and any resubmission) fails for the same reason until access resumes, so it is raised with
                # the API's error text, which carries the code / sentence callers recognise it by.
                spend_limit_text = _batch_spend_limit_error_text(getattr(result.result, "error", None))
                if spend_limit_text is not None:
                    raise RuntimeError(
                        f"Anthropic batch {batch_id}: request {result.custom_id} failed because the API spend limit "
                        f"of the key was reached; no request will succeed until access resumes. API error: "
                        f"{spend_limit_text}"
                    )

        responses = []
        for custom_id in custom_ids:
            responses.append(responses_dict[custom_id] if custom_id in responses_dict else None)

        duration = time.time() - start
        LOGGER.debug(f"Completed batch call in {duration}s")

        return responses, batch_id
