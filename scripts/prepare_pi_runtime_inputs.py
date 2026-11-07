#!/usr/bin/env python3
"""Build PI 1.5 candidate input trees from verified historical Node/Claude.

No production resource is changed. OUTPUT must be a new directory. npm ci uses
the checked-in lock and disables install scripts. The optional manifest output
records actual bytes; it does not assert a new VM image qualification.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil

from gmail_search.deploy.image import normalize
from gmail_search.pi_version import PI_VERSION

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / 'deploy/public/worker'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(source, output, manifest_output):
    verifier = load_module('verify_pi_mcp_runtime_inputs', WORKER / 'verify_pi_mcp_runtime_inputs.py')
    historic_path = WORKER / 'pi-mcp-runtime-inputs.json'
    historic = json.loads(historic_path.read_text())
    verifier.verify(source, source / 'pi-pkgs', historic['trees'], trusted=False)
    output.mkdir(parents=True, exist_ok=False)
    for name in ('bin', 'lib'):
        shutil.copytree(source / name, output / name, symlinks=True)
        if verifier.tree_fingerprint(output / name, trusted=False) != historic['trees'][name]:
            raise ValueError('Historical runtime changed during snapshot')
    (output / 'pi-pkgs').mkdir()
    candidate = load_module('stage_pi_npm_candidate', WORKER / 'stage_pi_npm_candidate.py')
    npm = shutil.which('npm')
    if npm is None:
        raise ValueError('npm must be installed')
    candidate.stage(output, trusted=False, npm_cli=npm)
    normalize(output)
    manifest = {'format': 'sha256-tree-v1', 'status': 'candidate-not-vm-qualified',
        'pi_version': PI_VERSION, 'base_qualified_image_sha256': historic['qualified_image_sha256'],
        'provenance': 'Fresh npm ci --ignore-scripts from reviewed PI lock, with verified historical Node/Claude; actual normalized tree fingerprints. Synthetic RPC/MCP/subagent/image qualification is separate from jailed VM qualification.',
        'trees': verifier.fingerprints(output, output / 'pi-pkgs', trusted=False)}
    if manifest_output.resolve() == historic_path.resolve():
        raise ValueError('Cannot overwrite the historical qualification manifest')
    manifest_output.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'status': manifest['status'], 'pi_version': PI_VERSION,
        'inputs': str(output), 'manifest': str(manifest_output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('historical_inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--manifest-output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.historical_inputs.resolve(), args.output.absolute(), args.manifest_output.absolute())


if __name__ == '__main__':
    main()
