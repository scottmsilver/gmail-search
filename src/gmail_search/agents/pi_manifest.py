"""Nonsecret, per-turn owner-container Pi Manifest configuration.

The native provider resolves the Harness key from its process environment; none
of these files or Docker argv values contain the Harness credential.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from gmail_search.agents import pi_workflow as wf
from gmail_search.manifest import ManifestConfig, canonical_manifest_model

EXTENSION = '/opt/pi-workflow/manifest-provider.mjs'
_MODEL = re.compile(r'[A-Za-z0-9_-]+/[A-Za-z0-9_./:-]+\Z')


def prepare_manifest(config: ManifestConfig, root: Path, workspace: str, session_id: str,
                     model: str, *, workflow_files: wf.WorkflowFiles | None = None):
    if not wf._SLUG.fullmatch(workspace) or not wf._SLUG.fullmatch(session_id):
        raise ValueError('Invalid Manifest workspace/session identifier.')
    selected = canonical_manifest_model(model.removeprefix('manifest/'))
    if selected != 'auto' and (not _MODEL.fullmatch(selected) or '..' in selected):
        raise ValueError('Manifest requires a provider-qualified model.')
    if selected != 'auto' and config.allowed_models and selected not in config.allowed_models:
        raise ValueError('Manifest model is not allowed.')
    directory = workflow_files.directory if workflow_files else root / workspace / '.manifest' / session_id
    agent = directory / 'agent'
    wf._write_json(agent / 'models.json', {'providers': {}})
    if workflow_files:
        path = agent / 'settings.json'
        settings = json.loads(path.read_text())
        extensions = settings['subagents']['defaultExtensions']
        if EXTENSION not in extensions:
            extensions.append(EXTENSION)
        wf._write_json(path, settings)
    remote = f'/workspaces/{workspace}/{".workflow" if workflow_files else ".manifest"}/{session_id}/agent'
    return f'manifest/{selected}', {
        'PI_CODING_AGENT_DIR': remote,
        'GMS_MANIFEST_ORIGIN': config.origin,
        'GMS_MANIFEST_MODEL': selected,
    }
