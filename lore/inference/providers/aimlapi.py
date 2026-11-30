"""AI/ML API (aimlapi.com): many vendors' models behind one OpenAI-compatible
key (local mode).

The same chat-completions client as the OpenAI-compatible provider
(providers/openai_compatible.py): the strict json_schema response_format,
every reply validated against the pydantic schema and asked again once, the
error mapping and the usage counts. What differs:

- The address is fixed: `https://api.aimlapi.com/v1`. Nothing in lore.toml
  or a request can point it elsewhere, so the key only ever goes to that
  host (as `Authorization: Bearer`). Redirects are not followed.
- The key is required: AIMLAPI_API_KEY or ~/.config/lore/aimlapi.env (mode
  600, one line `AIMLAPI_API_KEY=...`), never lore.toml.
- A remote API billed per token, like Claude and OpenAI: processing uses
  `[lore.processing] llm_concurrency`, not a local GPU's single slot, and
  LORE shows tokens, never a price.
- Model ids are the catalog's (`vendor/model`, e.g. `openai/gpt-4.1-mini`);
  `[lore.llm] model` picks one (default roles.AIMLAPI_DEFAULT).
- An empty balance comes back as HTTP 403 ("You've run out of funds"): that
  is the account, not the key, so it is the quota path (`daily`, like
  OpenAI's insufficient_quota), never `key_invalid`.
- Not offered in multi mode yet: users there pick from base.PROVIDERS, whose
  keys are stored per provider (lore.central.keys).
"""
from __future__ import annotations

import httpx

from lore.inference.providers.base import AIMLAPI, ProviderQuotaError
from lore.inference.providers.openai_compatible import OpenAICompatibleTextModel, _server_says

BASE_URL = "https://api.aimlapi.com/v1"
# A remote API: no model to load first, unlike a local server.
TIMEOUT_S = 600.0

# What AI/ML API says when the balance is empty (checked lower-cased).
_OUT_OF_FUNDS = "out of funds"

MULTI_USER_MESSAGE = (
    'provider = "aimlapi" is for a local install only for now: in multi-user'
    " mode each user picks Gemini, Claude or OpenAI in Account settings.")


class AimlapiMultiUserRefused(ValueError):
    """AI/ML API was asked for in multi mode."""

    def __init__(self) -> None:
        super().__init__(MULTI_USER_MESSAGE)


def refuse_in_multi_mode() -> None:
    from lore.inference import key_scope
    if key_scope.multi_user_enabled():
        raise AimlapiMultiUserRefused()


class AimlapiTextModel(OpenAICompatibleTextModel):
    """One AI/ML API model, as a TextModel."""

    provider = AIMLAPI
    KEY_HINT = "AIMLAPI_API_KEY or ~/.config/lore/aimlapi.env"

    def __init__(self, api_key: str, *, model: str, concurrency: int = 1,
                 max_tokens: int = 8192,
                 transport: httpx.AsyncBaseTransport | None = None,
                 timeout: float = TIMEOUT_S, on_usage=None) -> None:
        refuse_in_multi_mode()
        if not api_key:
            raise ValueError("an AI/ML API key is required (AIMLAPI_API_KEY)")
        super().__init__(api_key, base_url=BASE_URL, model=model,
                         concurrency=concurrency, max_tokens=max_tokens,
                         transport=transport, timeout=timeout, on_usage=on_usage)

    def __repr__(self) -> str:
        return f"AimlapiTextModel({self.model!r})"

    def _error(self, response: httpx.Response) -> BaseException:
        if response.status_code in (402, 403) and _OUT_OF_FUNDS in _server_says(response).lower():
            return ProviderQuotaError(
                f"HTTP {response.status_code} from AI/ML API: the account is out of"
                " credit (top up at https://aimlapi.com/app/billing).",
                provider=AIMLAPI, daily=True)
        return super()._error(response)
