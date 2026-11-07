"""Candidate staging keeps historic executable identities separate from npm pins."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_candidate_staging_links_locked_cli_and_records_actual_normalized_tree(tmp_path, monkeypatch):
    source = ROOT / 'deploy/public/worker/stage_pi_npm_candidate.py'
    spec = importlib.util.spec_from_file_location('stage_pi_npm_candidate', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    image = tmp_path / 'image'
    (image / 'bin').mkdir(parents=True)
    (image / 'bin/node').write_bytes(b'previously verified Node executable')
    (image / 'bin/claude').write_bytes(b'previously verified Claude executable')
    (image / 'lib/pi-coding-agent').mkdir(parents=True)
    (image / 'lib/pi-coding-agent/old-cli').write_text('historic')
    (image / 'pi-pkgs').mkdir()
    monkeypatch.setattr(module, 'trusted_path', lambda path: None)
    fingerprint = module.tree_fingerprint
    monkeypatch.setattr(module, 'tree_fingerprint', lambda path, **kwargs: fingerprint(path, trusted=False))
    installs = []

    def install(argv, *, cwd, env, check):
        installs.append((argv, env, check))
        package = cwd / 'node_modules/@earendil-works/pi-coding-agent'
        package.mkdir(parents=True)
        package.chmod(0o700)
        (package / 'package.json').write_text('{"version":"1.5.0"}')
        (package / 'package.json').chmod(0o600)
        entry = package / 'dist/bundle/cli.js'
        entry.parent.mkdir(parents=True)
        entry.write_text('synthetic installed CLI')
        entry.chmod(0o700)

    monkeypatch.setattr(module.subprocess, 'run', install)
    module.stage(image)
    assert (image / 'bin/node').read_bytes() == b'previously verified Node executable'
    assert (image / 'bin/claude').read_bytes() == b'previously verified Claude executable'
    cli = image / 'lib/pi-coding-agent/dist/bundle/cli.js'
    assert cli.read_text() == 'synthetic installed CLI'
    assert not (image / 'lib/pi-coding-agent').is_symlink()
    assert cli.stat().st_mode & 0o777 == 0o755
    assert installs[0][0][2:] == ['ci', '--ignore-scripts', '--no-audit', '--no-fund']
    assert installs[0][1]['HOME'] == str(tmp_path)
    metadata = json.loads((tmp_path / 'candidate-runtime-inputs.json').read_text())
    assert metadata['status'] == 'candidate-not-vm-qualified'
    assert metadata['pi_version'] == '1.5.0'
    assert metadata['packages'] == fingerprint(image / 'pi-pkgs', trusted=False)
    assert 'qualified_image_sha256' not in metadata
