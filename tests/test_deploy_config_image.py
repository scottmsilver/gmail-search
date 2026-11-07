"""Deployer config errors name the missing key; image pin and inputs."""
import json
from pathlib import Path

import pytest

from gmail_search.deploy import image
from gmail_search.deploy.config import DeployConfigError, load_config

REPO = Path(__file__).resolve().parents[1]


def write_config(tmp_path, drop=None):
    example = json.loads((REPO / 'deploy/deploy.example.json').read_text())
    invited = tmp_path / 'invited.json'
    invited.write_text(json.dumps({'state_dir': str(tmp_path), 'worker': {'host': '127.0.0.1', 'port': 1}}))
    env = tmp_path / 'web.env'
    env.write_text('GMS_PUBLIC_ORIGIN=https://gms.example\nSECRET=x\n')
    example.update(invited_config=str(invited), public_web_env=str(env))
    if drop:
        example.pop(drop)
    path = tmp_path / 'deploy.json'
    path.write_text(json.dumps(example))
    return path


def test_example_config_loads(tmp_path):
    config = load_config(write_config(tmp_path))
    assert config.public_host == 'gms.example' and config.worker.port == 1
    assert config.registry == tmp_path / 'registry.sqlite'


def test_missing_key_names_it_and_the_example(tmp_path):
    with pytest.raises(DeployConfigError, match=r"missing key 'health_ports'.*deploy.example.json"):
        load_config(write_config(tmp_path, drop='health_ports'))


def test_missing_file_points_at_the_example(tmp_path):
    with pytest.raises(DeployConfigError, match='deploy.example.json'):
        load_config(tmp_path / 'nope.json')


def test_pin_is_rewritten_everywhere_it_is_recorded(tmp_path):
    for rel in image.PIN_FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text((REPO / rel).read_text())
    old, new = image.committed_pin(tmp_path), 'a' * 64
    image.write_pin(tmp_path, new)
    assert image.committed_pin(tmp_path) == new
    assert all(old not in (tmp_path / rel).read_text() for rel in image.PIN_FILES)
    with pytest.raises(image.ImageError, match='pin mismatch'):
        image.require_pin(tmp_path, 'b' * 64)


def test_inputs_that_do_not_match_the_manifest_are_refused(tmp_path):
    for name in ('bin', 'lib', 'pi-pkgs/node_modules'):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / 'pi-pkgs/package.json').write_text('{}')
    (tmp_path / 'pi-pkgs/package-lock.json').write_text('{}')
    with pytest.raises(image.ImageError, match='do not match'):
        image.verify_inputs(REPO, tmp_path)


def test_building_without_seeded_inputs_says_how_to_seed(tmp_path):
    with pytest.raises(image.ImageError, match='--seed-image-inputs'):
        image.stage_root(REPO, tmp_path / 'cache', tmp_path / 'root')


def test_current_deploy_inputs_pin_the_upgraded_pi_runtime():
    manifest = json.loads((REPO / image.MANIFEST).read_text())
    assert manifest['pi_version'] == '1.5.0'
    assert manifest['status'] == 'candidate-not-vm-qualified'
    assert 'qualified_image_sha256' not in manifest


def gws_repo(tmp_path):
    repo=tmp_path/'repo';manifest=repo/'deploy/public/worker/gws-runtime-input.json'
    manifest.parent.mkdir(parents=True)
    source=tmp_path/'gws';source.write_bytes(b'native-gws-fixture');source.chmod(0o755)
    manifest.write_text(json.dumps({'version':'0.22.5','platform':'linux-x86_64',
        'sha256':image.sha256_file(source)}))
    return repo,source


def test_gws_seed_is_content_addressed_and_checks_source(tmp_path):
    repo,source=gws_repo(tmp_path);cache=tmp_path/'cache'
    target=image.seed_gws_inputs(repo,cache,source)
    assert target==cache/'gws'/image.sha256_file(source)/'gws'
    assert target.read_bytes()==source.read_bytes() and target.stat().st_mode&0o777==0o755
    source.write_bytes(b'tampered native')
    with pytest.raises(image.ImageError,match='GWS.*match'):
        image.seed_gws_inputs(repo,cache,source)
    assert target.read_bytes()==b'native-gws-fixture'


def test_gws_cache_is_verified_again_for_every_staging(tmp_path):
    repo,source=gws_repo(tmp_path);cache=tmp_path/'cache'
    target=image.seed_gws_inputs(repo,cache,source)
    image.verify_gws_input(repo,target)
    target.write_bytes(b'tampered cached native')
    with pytest.raises(image.ImageError,match='GWS.*match'):image.verify_gws_input(repo,target)


def test_missing_gws_cache_explains_seeding_and_rejects_links(tmp_path):
    repo,source=gws_repo(tmp_path)
    with pytest.raises(image.ImageError,match='seed_gws_inputs'):
        image.verify_gws_input(repo,image.gws_inputs_file(repo,tmp_path/'cache'))
    link=tmp_path/'link';link.symlink_to(source)
    with pytest.raises(image.ImageError):image.verify_gws_input(repo,link)


def test_staging_includes_verified_native_gws_and_rechecks_copied_bytes(tmp_path,monkeypatch):
    repo,source=gws_repo(tmp_path);cache=tmp_path/'cache';root=tmp_path/'root'
    node_inputs=tmp_path/'node';node_inputs.mkdir()
    for name in ('bin','lib','pi-pkgs'):(node_inputs/name).mkdir()
    (repo/'deploy/public/worker/workflow-agents').mkdir()
    monkeypatch.setattr(image,'inputs_dir',lambda *args:node_inputs)
    monkeypatch.setattr(image,'verify_inputs',lambda *args:None)
    monkeypatch.setattr(image,'guest_files',lambda *args:[])
    image.seed_gws_inputs(repo,cache,source)
    image.stage_root(repo,cache,root)
    assert (root/'gws').read_bytes()==source.read_bytes()
    cached=image.gws_inputs_file(repo,cache);cached.write_bytes(b'tampered')
    with pytest.raises(image.ImageError):image.stage_root(repo,cache,root)


def test_native_gws_manifest_is_an_image_input():
    from gmail_search.deploy.plan import classify, IMAGE, WORKER
    batch=classify(['deploy/public/worker/gws-runtime-input.json'],[])
    assert batch.kinds=={IMAGE,WORKER} and not batch.manual
