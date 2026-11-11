from gmail_search.agents.orchestration import stage_agent


def test_manifest_stage_defaults_and_explicit_models(monkeypatch):
    monkeypatch.setenv('MANIFEST_AGENT_URL', 'https://router.example/v1')
    monkeypatch.setenv('MANIFEST_AGENT_KEY', 'mnfst_test_only')
    monkeypatch.delenv('MANIFEST_MODEL', raising=False)
    monkeypatch.delenv('TEST_STAGE_MODEL', raising=False)
    def model(value=None):
        return stage_agent('writer', 'Write', model=value, model_env='TEST_STAGE_MODEL').model
    assert model() == 'auto'
    monkeypatch.setenv('MANIFEST_MODEL', 'anthropic/claude-opus-5')
    assert model() == 'anthropic/claude-opus-5'
    monkeypatch.setenv('TEST_STAGE_MODEL', 'google/gemini-4-argon')
    assert model() == 'google/gemini-4-argon'
    assert model('anthropic/claude-sonnet-5-5') == 'anthropic/claude-sonnet-5-5'
