#!/usr/bin/env python3
"""Replace only Pi in an already verified historical snapshot; no VM qualification.

Called by prepare-full-agent-runtime.sh --npm-candidate. npm ci verifies the
reviewed lockfile's tarball integrity and runs no dependency install scripts.
The historical Node and Claude executable bytes remain unchanged.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_pi_mcp_runtime_inputs import tree_fingerprint, trusted_path, verify_candidate_package_files


def stage(image, *, trusted=True, npm_cli=None):
    image = Path(image).absolute()
    if trusted:
        trusted_path(image)
    packages = image / 'pi-pkgs'
    shutil.rmtree(packages)
    packages.mkdir(mode=0o700)
    reviewed = Path(__file__).parents[2] / 'pi/pi-pkgs'
    for name in ('package.json', 'package-lock.json'):
        shutil.copyfile(reviewed / name, packages / name)
    verify_candidate_package_files(packages)
    npm = Path(npm_cli or '/usr/bin/npm').resolve(strict=True)
    if trusted:
        trusted_path(npm)
    cache = image.parent / 'npm-cache'
    env = {'PATH': str(image / 'bin') + ':/usr/bin:/bin', 'HOME': str(image.parent),
           'LANG': 'C.UTF-8', 'npm_config_cache': str(cache), 'npm_config_update_notifier': 'false'}
    subprocess.run([str(image / 'bin/node'), str(npm), 'ci', '--ignore-scripts', '--no-audit', '--no-fund'],
                   cwd=packages, env=env, check=True)
    verify_candidate_package_files(packages)
    shutil.rmtree(cache, ignore_errors=True)
    library = image / 'lib/pi-coding-agent'
    shutil.rmtree(library)
    shutil.copytree(packages / 'node_modules/@earendil-works/pi-coding-agent', library, symlinks=True)
    # Keep lib self-contained: each verified tree forbids links to sibling trees.
    shutil.copytree(packages / 'node_modules', library / 'node_modules', symlinks=True, dirs_exist_ok=True)
    # Match the packer's a+rX permissions before fingerprinting the candidate.
    for path in (packages, *packages.rglob('*'), library, *library.rglob('*')):
        if not path.is_symlink():
            mode = path.stat().st_mode & 0o777
            path.chmod(mode | 0o444 | (0o111 if path.is_dir() or mode & 0o111 else 0))
    package = json.loads((library / 'package.json').read_text())
    metadata = {'status': 'candidate-not-vm-qualified', 'pi_version': package['version'],
                'provenance': 'npm ci --ignore-scripts from reviewed package-lock.json; historical Node/Claude snapshot verified first',
                'packages': tree_fingerprint(packages, trusted=trusted)}
    (image.parent / 'candidate-runtime-inputs.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    if os.geteuid() != 0 or len(sys.argv) != 2:
        raise SystemExit('Usage (root): stage_pi_npm_candidate.py VERIFIED_IMAGE')
    stage(sys.argv[1])
