"""Upgrade contracts shared by the container and invited guest runtime."""
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_all_pi_packages_and_invited_profiles_select_current_runtime():
    from gmail_search.pi_version import PI_VERSION, PI_CLIENT_PROFILE
    from gmail_search.invited_runtime import CLIENT_PROFILES
    from gmail_search.gateway.cli_compat import CLIENT_PROFILES as ACCEPTED
    assert PI_VERSION == '1.5.0'
    assert PI_CLIENT_PROFILE == f'pi-{PI_VERSION}'
    assert CLIENT_PROFILES['pi'] == PI_CLIENT_PROFILE
    assert PI_CLIENT_PROFILE in ACCEPTED
    packages = json.loads((ROOT / 'deploy/pi/pi-pkgs/package.json').read_text())
    assert {version for name, version in packages['dependencies'].items() if name.startswith('@earendil-works/pi-')} == {PI_VERSION}
    assert f'ARG PI_VERSION={PI_VERSION}' in (ROOT / 'deploy/pi/Dockerfile').read_text()


def test_guest_workflow_uses_published_subagent_javascript_entries():
    source = (ROOT / 'deploy/public/worker/guest-agent-workflow.ts').read_text()
    assert "pi-subagents/index.js'" in source
    assert "mcp-direct-tool-allowlist.js'" in source
    assert "mcp-adapter.json" in source


def test_container_argv_disables_builtin_mcp_and_catalog_network():
    from gmail_search.agents.pi_protocol import build_pi_argv
    argv = build_pi_argv(container='pi', session_id='s', workspace='w', session_path=None,
                         extension_path='/opt/mail.ts', model='fixture', thinking='off', system_prompt='test')
    assert '--no-mcp' in argv
    assert '--offline' in argv


def test_container_cli_uses_the_same_locked_sdk_as_extensions():
    dockerfile = (ROOT / 'deploy/pi/Dockerfile').read_text()
    assert 'npm install -g' not in dockerfile
    assert 'ln -s /opt/pi-pkgs/node_modules/.bin/pi /usr/local/bin/pi' in dockerfile
