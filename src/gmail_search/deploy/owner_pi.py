"""Build owner Pi from release sources; retain existing credentials and mounts."""
import json
from pathlib import Path
import re

from .config import read_env_file

_IMAGE_ID = re.compile(r'sha256:[a-f0-9]{64}\Z')
_VERSION = re.compile(r'[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?\Z')
_ENV_KEYS = ('GMS_MCP_URL', 'GMAIL_MCP_SERVICE_TOKEN', 'ANTHROPIC_API_KEY', 'OPENROUTER_API_KEY', 'GEMINI_API_KEY')


def package(host, release: Path, commit: str, logs: Path) -> dict:
    context = release/'deploy/pi'
    version = json.loads((context/'pi-pkgs/package.json').read_text())['dependencies']['@earendil-works/pi-coding-agent']
    if not _VERSION.fullmatch(version) or not re.fullmatch('[a-f0-9]{40}', commit):
        raise RuntimeError('Owner Pi requires a pinned version and commit')
    image = 'gmail-search-pi:deploy-'+commit
    host.runner.run(['docker', 'build', '--tag', image, context], log=logs/'owner-pi-build.log')
    found = host.runner.capture(['docker', 'run', '--rm', '--network', 'none', '--read-only',
        '--entrypoint', 'pi', image, '--version']).strip()
    if found != version:
        raise RuntimeError('Owner Pi image version mismatch')
    image_id = host.runner.capture(['docker', 'image', 'inspect', image, '--format', '{{.Id}}']).strip()
    if not _IMAGE_ID.fullmatch(image_id):
        raise RuntimeError('Owner Pi image identity is unavailable')
    return {'image': image, 'id': image_id, 'version': version}


def _verify_container(host, expected):
    image_id = host.runner.capture(['docker', 'inspect', 'pi-sandbox', '--format', '{{.Image}}']).strip()
    version = host.runner.capture(['docker', 'exec', 'pi-sandbox', 'pi', '--version']).strip()
    if image_id != expected['id'] or version != expected['version']:
        raise RuntimeError('Owner Pi container image or version mismatch')


def _recreate(host, snapshot, logs: Path):
    directory = host.config.owner.checkout/'deploy/pi'
    # Explicit existing files retain the live workspace/session/auth mounts.
    # Override inherited credentials with these existing .env values, never
    # include their contents in argv, state, exceptions or deploy output.
    saved = read_env_file(directory/'.env')
    env = {key: saved.get(key, '') for key in _ENV_KEYS}
    env.update(PI_IMAGE_TAG=snapshot['image'].split(':', 1)[1], PI_CONTAINER_NAME='pi-sandbox')
    host.runner.run(['docker', 'compose', '--project-name', snapshot['project'],
        '--env-file', directory/'.env', '--file', directory/'docker-compose.yml',
        'up', '--detach', '--no-build', '--force-recreate', '--no-deps', 'pi-sandbox'],
        env=env, log=logs/'owner-pi-recreate.log')
    _verify_container(host, snapshot)


def activate(host, state):
    candidate = state.data['ownerPi']
    found = host.runner.capture(['docker', 'image', 'inspect', candidate['image'], '--format', '{{.Id}}']).strip()
    if found != candidate['id']:
        raise RuntimeError('Packaged owner Pi image changed before activation')
    if state.data.get('ownerPiSwapped'):
        _recreate(host, {**candidate, 'project': state.data['ownerPiPrevious']['project']}, state.path.parent/'logs')
        return
    image_id = host.runner.capture(['docker', 'inspect', 'pi-sandbox', '--format', '{{.Image}}']).strip()
    project = host.runner.capture(['docker', 'inspect', 'pi-sandbox', '--format',
        '{{index .Config.Labels "com.docker.compose.project"}}']).strip()
    version = host.runner.capture(['docker', 'exec', 'pi-sandbox', 'pi', '--version']).strip()
    if not _IMAGE_ID.fullmatch(image_id) or not _VERSION.fullmatch(version) or not re.fullmatch('[a-z0-9][a-z0-9_-]{0,63}', project):
        raise RuntimeError('Existing owner Pi container identity is unavailable')
    previous = {'image': 'gmail-search-pi:rollback-'+state.data['release'], 'id': image_id,
                'version': version, 'project': project}
    host.runner.run(['docker', 'image', 'tag', image_id, previous['image']])
    # Persist before recreation: a failed compose can already have replaced the
    # old container, so rollback must restore the retained immutable image.
    state.set(ownerPiPrevious=previous, ownerPiSwapped=True)
    _recreate(host, {**candidate, 'project': project}, state.path.parent/'logs')


def restore(host, data, logs: Path):
    _recreate(host, data['ownerPiPrevious'], logs)
