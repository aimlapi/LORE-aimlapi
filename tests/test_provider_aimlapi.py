"""AI/ML API (providers/aimlapi.py) through a faked HTTP transport: the fixed
address and where the key goes, error mapping, usage, the config and factory
wiring, and the multi-mode refusal. No network."""
import asyncio
import json

import httpx
import pytest
from pydantic import BaseModel

from lore.config import LlmConfig, LoreConfig
from lore.inference.gemini import GeminiError
from lore.inference.providers import factory, roles
from lore.inference.providers.aimlapi import (
    BASE_URL,
    AimlapiMultiUserRefused,
    AimlapiTextModel,
)
from lore.inference.providers.base import (
    AIMLAPI,
    LABELS,
    PROVIDERS,
    ProviderKeyError,
    ProviderQuotaError,
)

KEY = "aimlapi-test-KEYkeyKEYkey-0001"


class Reply(BaseModel):
    answer: str


def completion(content, usage=(11, 5)):
    return httpx.Response(200, json={
        "id": "x", "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}})


class Server:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request):
        self.requests.append(request)
        return self.replies.pop(0)


def model(server, **kw):
    return AimlapiTextModel(KEY, model=kw.pop("name", roles.AIMLAPI_DEFAULT),
                            transport=httpx.MockTransport(server), **kw)


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def local_mode(monkeypatch):
    monkeypatch.delenv("LORE_MULTI_USER", raising=False)


# --- the address and the key --------------------------------------------------------

def test_requests_go_to_api_aimlapi_com_with_the_key_as_a_bearer_token():
    server = Server(completion('{"answer": "Frodo"}'))
    out = run(model(server).generate_json("Who?", Reply))
    assert out.answer == "Frodo"
    (request,) = server.requests
    assert str(request.url) == "https://api.aimlapi.com/v1/chat/completions"
    assert request.url.host == "api.aimlapi.com"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(request.content)
    assert body["model"] == "openai/gpt-4.1-mini"
    assert body["response_format"]["type"] == "json_schema"


def test_the_address_cannot_be_changed():
    assert BASE_URL == "https://api.aimlapi.com/v1"
    with pytest.raises(TypeError):
        AimlapiTextModel(KEY, model="m", base_url="https://evil.example/v1")


def test_a_redirect_to_another_host_is_not_followed_so_the_key_stays_home():
    server = Server(httpx.Response(307, headers={
        "location": "https://evil.example/v1/chat/completions"}))
    with pytest.raises(GeminiError):  # every provider error's base
        run(model(server).generate("q"))
    assert [r.url.host for r in server.requests] == ["api.aimlapi.com"]


def test_a_key_is_required_and_never_shown():
    with pytest.raises(ValueError, match="AIMLAPI_API_KEY"):
        AimlapiTextModel("", model="m")
    m = model(Server())
    assert KEY not in repr(m)


# --- errors and usage ------------------------------------------------------------------

def test_a_refused_key_names_aimlapi_and_where_its_key_comes_from():
    server = Server(httpx.Response(401, json={"error": {"message": "bad key"}}))
    with pytest.raises(ProviderKeyError) as caught:
        run(model(server).generate("q"))
    assert caught.value.provider == AIMLAPI
    assert "AIMLAPI_API_KEY" in str(caught.value)
    assert "LORE_LLM_API_KEY" not in str(caught.value)
    assert KEY not in str(caught.value)


def test_a_rate_limit_is_the_quota_path():
    server = Server(httpx.Response(429, headers={"retry-after": "3"}))
    with pytest.raises(ProviderQuotaError) as caught:
        run(model(server).generate("q"))
    assert (caught.value.provider, caught.value.retry_after) == (AIMLAPI, 3.0)


def test_an_empty_balance_is_the_quota_path_not_a_refused_key():
    server = Server(httpx.Response(403, json={
        "status": 403, "message": "You've run out of funds. Please top up your balance."}))
    with pytest.raises(ProviderQuotaError) as caught:
        run(model(server).generate("q"))
    assert (caught.value.provider, caught.value.daily) == (AIMLAPI, True)
    assert not isinstance(caught.value, ProviderKeyError)
    assert KEY not in str(caught.value)


def test_usage_is_reported_as_aimlapi():
    seen = []
    server = Server(completion("hi", usage=(7, 2)))
    m = model(server, on_usage=lambda *a: seen.append(a))
    assert run(m.generate("q")) == "hi"
    assert seen == [(AIMLAPI, roles.AIMLAPI_DEFAULT, 7, 2)]


# --- config and the factory -------------------------------------------------------------

def _config(tmp_path, **llm):
    cfg = LoreConfig(data_dir=tmp_path / "data", extraction_provider="gemini",
                     selection={"provider": "gemini"}, synthesis={"provider": "gemini"},
                     adjudication={"provider": "gemini"}, disambiguation={"enabled": True},
                     llm={"provider": "aimlapi", **llm})
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "LORE_MULTI_USER", "LORE_LLM_API_KEY",
                 "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "AIMLAPI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_the_config_accepts_it_and_loads_from_toml(tmp_path):
    assert LlmConfig(provider="aimlapi").provider == "aimlapi"
    path = tmp_path / "lore.toml"
    path.write_text('[lore.llm]\nprovider = "aimlapi"\nmodel = "google/gemini-2.5-flash"\n')
    cfg = LoreConfig.load(path)
    assert (cfg.llm.provider, cfg.llm.model) == ("aimlapi", "google/gemini-2.5-flash")


def test_the_key_comes_from_the_env_or_aimlapi_env(clean_env, monkeypatch):
    cfg = _config(clean_env)
    with pytest.raises(ValueError, match="AIMLAPI_API_KEY"):
        factory.credentials(cfg)
    path = clean_env / ".config" / "lore" / "aimlapi.env"
    path.parent.mkdir(parents=True)
    path.write_text(f"AIMLAPI_API_KEY={KEY}\n")
    path.chmod(0o644)
    with pytest.raises(Exception, match="chmod 600"):
        factory.credentials(cfg)
    path.chmod(0o600)
    creds = factory.credentials(cfg)
    assert (creds.provider, creds.key) == (AIMLAPI, KEY)
    assert KEY not in repr(creds)
    monkeypatch.setenv("AIMLAPI_API_KEY", "from-env")
    assert factory.credentials(cfg).key == "from-env"


def test_every_site_runs_on_the_default_or_the_chosen_models(clean_env, monkeypatch):
    monkeypatch.setenv("AIMLAPI_API_KEY", KEY)
    cfg = _config(clean_env)
    creds = factory.credentials(cfg)
    for site in roles.SITES:
        m = factory.build(creds, cfg, site, gemini_models=[])
        assert isinstance(m, AimlapiTextModel), site
        assert m.model == roles.AIMLAPI_DEFAULT, site
        assert m._concurrency == cfg.processing.llm_concurrency
    cfg = _config(clean_env, model="anthropic/claude-sonnet-4", fast_model="openai/gpt-4.1-nano")
    creds = factory.credentials(cfg)
    for site, spec in roles.SITES.items():
        m = factory.build(creds, cfg, site, gemini_models=[])
        expected = "openai/gpt-4.1-nano" if spec.role == roles.FAST else "anthropic/claude-sonnet-4"
        assert m.model == expected, site
    assert factory.on_gemini(cfg) is False


def test_multi_mode_refuses_it(clean_env, monkeypatch):
    cfg = _config(clean_env)
    monkeypatch.setenv("LORE_MULTI_USER", "1")
    with pytest.raises(AimlapiMultiUserRefused):
        factory.build(factory.Credentials(AIMLAPI, KEY, "m"), cfg, "write", gemini_models=[])
    with pytest.raises(AimlapiMultiUserRefused):
        AimlapiTextModel(KEY, model="m")


def test_it_has_a_label_and_is_not_a_users_choice_in_multi_mode():
    assert LABELS[AIMLAPI] == "AI/ML API"
    assert AIMLAPI not in PROVIDERS
