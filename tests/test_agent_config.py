"""Tests for app/config.py — the config/agent.yaml loader."""

from __future__ import annotations

from dataclasses import asdict

import yaml
import pytest

from agent.provider_gate import ProviderLimits
from app.config import AgentConfig, GatewayConfig, ProviderLimitsConfig, ServerConfig, load_agent_config


def test_missing_file_falls_back_to_every_shipped_default(tmp_path):
    config = load_agent_config(tmp_path / "does-not-exist.yaml")

    assert config == AgentConfig()


def test_empty_file_falls_back_to_every_shipped_default(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text("", encoding="utf-8")

    assert load_agent_config(path) == AgentConfig()


def test_partial_overrides_leave_untouched_fields_at_their_default(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text(
        "leader:\n  max_steps: 25\nworker:\n  max_steps: 4\n",
        encoding="utf-8",
    )

    config = load_agent_config(path)

    assert config.leader.max_steps == 25
    assert config.leader.max_tokens == AgentConfig().leader.max_tokens
    assert config.worker.max_steps == 4
    assert config.run_budget == AgentConfig().run_budget


def test_every_section_can_be_overridden(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text(
        """
leader:
  max_steps: 20
  max_tokens: 50000
worker:
  max_steps: 5
run_budget:
  max_subagents: 3
  max_parallel_tasks: 2
  max_depth: 2
  max_repeated_task: 2
  subagent_timeout_seconds: 30.0
react_loop:
  max_tool_retries: 2
  loop_same_call_limit: 5
  compress_at_fraction: 0.8
session:
  recent_window: 6
  summarize_beyond: 12
""",
        encoding="utf-8",
    )

    config = load_agent_config(path)

    assert config.leader.max_steps == 20
    assert config.leader.max_tokens == 50000
    assert config.worker.max_steps == 5
    assert config.run_budget.max_subagents == 3
    assert config.run_budget.max_parallel_tasks == 2
    assert config.run_budget.max_depth == 2
    assert config.run_budget.max_repeated_task == 2
    assert config.run_budget.subagent_timeout_seconds == 30.0
    assert config.react_loop.max_tool_retries == 2
    assert config.react_loop.loop_same_call_limit == 5
    assert config.react_loop.compress_at_fraction == 0.8
    assert config.session.recent_window == 6
    assert config.session.summarize_beyond == 12


def test_unknown_keys_are_ignored_rather_than_raising(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text(
        "leader:\n  max_steps: 15\n  totally_made_up_key: 1\nnot_a_real_section:\n  x: 1\n",
        encoding="utf-8",
    )

    config = load_agent_config(path)

    assert config.leader.max_steps == 15


def test_non_mapping_top_level_raises_a_clear_error(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text("- just\n- a\n- list\n", encoding="utf-8")

    try:
        load_agent_config(path)
    except ValueError as exc:
        assert "YAML mapping" in str(exc)
    else:
        raise AssertionError("expected a ValueError for a non-mapping YAML document")


def test_agent_config_path_env_var_is_used_when_no_explicit_path_given(monkeypatch, tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text("leader:\n  max_steps: 42\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_CONFIG_PATH", str(path))

    config = load_agent_config()

    assert config.leader.max_steps == 42


def test_repository_config_loads_every_explicit_key_without_silently_ignoring_it():
    """The repository YAML can tune defaults; misspelled or ignored keys cannot."""

    from app.config import DEFAULT_CONFIG_PATH

    assert DEFAULT_CONFIG_PATH.exists()
    configured = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    loaded = asdict(load_agent_config(DEFAULT_CONFIG_PATH))

    def assert_explicit_values(expected, actual, path=""):
        assert isinstance(expected, dict)
        assert isinstance(actual, dict), f"Expected a configuration section at {path}"
        for key, value in expected.items():
            field_path = f"{path}.{key}" if path else key
            assert key in actual, f"Configured key was ignored: {field_path}"
            if isinstance(value, dict):
                assert_explicit_values(value, actual[key], field_path)
            else:
                assert actual[key] == value, f"Configured value was not loaded: {field_path}"

    assert_explicit_values(configured, loaded)


def test_gateway_queue_and_server_sections_load_from_yaml(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text(
        "gateway:\n  max_queue: 7\nserver:\n  io_threads: 3\n"
        "  execution_threads: 5\n  metrics_enabled: true\n"
        "  loop_lag_interval_seconds: 0.2\n",
        encoding="utf-8",
    )
    config = load_agent_config(path)
    assert config.gateway.max_queue == 7
    assert config.server == ServerConfig(3, 5, True, 0.2)


def test_new_config_defaults_keep_unbounded_admission_and_automatic_pool_sizing(tmp_path):
    config = load_agent_config(tmp_path / "missing.yaml")
    assert config.gateway.max_queue is None
    assert config.server == ServerConfig()
    assert config.server.io_threads == 32
    assert config.server.execution_threads is None
    assert config.server.metrics_enabled is False
    assert config.server.loop_lag_interval_seconds == 0.5


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_gateway_rejects_invalid_queue_limits(value):
    with pytest.raises(ValueError, match="gateway.max_queue"):
        GatewayConfig(max_queue=value)


@pytest.mark.parametrize("name", ["io_threads", "execution_threads"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_server_rejects_invalid_thread_counts(name, value):
    with pytest.raises(ValueError, match=name):
        ServerConfig(**{name: value})


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_server_requires_a_real_boolean_for_metrics(value):
    with pytest.raises(ValueError, match="metrics_enabled"):
        ServerConfig(metrics_enabled=value)


@pytest.mark.parametrize("value", [0, -1, True, "0.5", None, float("nan"), float("inf")])
def test_server_requires_a_positive_finite_loop_interval(value):
    with pytest.raises(ValueError, match="loop_lag_interval_seconds"):
        ServerConfig(loop_lag_interval_seconds=value)


def test_yaml_null_preserves_optional_limits(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text("gateway:\n  max_queue: null\nserver:\n  execution_threads: null\n", encoding="utf-8")
    config = load_agent_config(path)
    assert config.gateway.max_queue is None
    assert config.server.execution_threads is None


def test_invalid_server_yaml_fails_during_loading(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text("server:\n  io_threads: false\n", encoding="utf-8")
    with pytest.raises(ValueError, match="io_threads"):
        load_agent_config(path)


def test_provider_and_user_library_defaults_preserve_optional_limits(tmp_path):
    config = load_agent_config(tmp_path / "missing.yaml")
    for tier in ("react", "fast"):
        assert getattr(config.models, tier).limits.to_limits(tier) == ProviderLimits()
    assert config.models.react.limits is not config.models.fast.limits
    assert config.gateway.per_user_max_inflight is None
    assert config.gateway.per_user_rate_limit is None
    assert config.gateway.per_user_rate_window_seconds == 60.0


def test_provider_limits_load_separately_with_partial_defaults_and_unknown_keys(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text("""
models:
  react:
    provider: mock_latency
    limits:
      rpm: 60
      tpm: 12000
      max_inflight: 2
      max_wait_seconds: 3
      breaker_failures: 0
      breaker_open_seconds: 4
      max_retry_after_seconds: 5
      default_output_tokens: 256
      unknown: ignored
  fast:
    limits:
      rpm: 20
      tpm: null
gateway:
  per_user_max_inflight: 4
  per_user_rate_limit: 60
  per_user_rate_window_seconds: 30
""", encoding="utf-8")
    config = load_agent_config(path)
    assert config.models.react.provider == "mock_latency"
    assert config.models.react.limits.to_limits("react") == ProviderLimits(
        rpm=60, tpm=12000, max_inflight=2, max_wait_seconds=3, breaker_failures=0,
        breaker_open_seconds=4, max_retry_after_seconds=5, default_output_tokens=256,
    )
    assert config.models.fast.limits.to_limits("fast") == ProviderLimits(rpm=20)
    assert config.gateway.per_user_max_inflight == 4
    assert config.gateway.per_user_rate_limit == 60
    assert config.gateway.per_user_rate_window_seconds == 30


@pytest.mark.parametrize("section", ["models: null", "models: {react: null, fast: null}",
                                      "models: {react: {limits: null}, fast: {limits: {}}}"])
def test_null_or_empty_model_limits_keep_defaults(tmp_path, section):
    path = tmp_path / "agent.yaml"
    path.write_text(section, encoding="utf-8")
    assert load_agent_config(path).models == AgentConfig().models


@pytest.mark.parametrize("tier", ["react", "fast"])
@pytest.mark.parametrize("name, value", [
    ("rpm", 0), ("tpm", -1), ("max_inflight", True), ("rpm", 1.5), ("tpm", "2"),
    ("breaker_failures", -1), ("breaker_failures", None), ("default_output_tokens", 0),
    ("max_wait_seconds", float("nan")), ("breaker_open_seconds", float("inf")),
    ("max_retry_after_seconds", 0), ("max_wait_seconds", True),
])
def test_invalid_provider_limits_name_the_tier_and_field(tmp_path, tier, name, value):
    with pytest.raises(ValueError, match=rf"Invalid models\.{tier}\.limits: {name}"):
        ProviderLimitsConfig(**{name: value}).to_limits(tier)
    path = tmp_path / "agent.yaml"
    path.write_text(yaml.safe_dump({"models": {tier: {"limits": {name: value}}}}), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"Invalid models\.{tier}\.limits: {name}"):
        load_agent_config(path)


@pytest.mark.parametrize("name", ["per_user_max_inflight", "per_user_rate_limit"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_gateway_rejects_invalid_per_user_limits(name, value):
    with pytest.raises(ValueError, match=name):
        GatewayConfig(**{name: value})


@pytest.mark.parametrize("value", [0, -1, True, "60", None, float("nan"), float("inf")])
def test_gateway_requires_a_positive_finite_user_window(value):
    with pytest.raises(ValueError, match="per_user_rate_window_seconds"):
        GatewayConfig(per_user_rate_window_seconds=value)


def test_yaml_null_disables_per_user_limits(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text("gateway: {per_user_max_inflight: null, per_user_rate_limit: null}", encoding="utf-8")
    assert load_agent_config(path).gateway == GatewayConfig()
