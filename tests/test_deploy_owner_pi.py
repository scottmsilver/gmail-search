"""Owner Pi image lifecycle uses tracked build sources and existing private state."""
import json

import pytest

from gmail_search.deploy import phases, plan
from test_deploy_owner import (
    Systemd, activating as activating, commit, host_for, install as install,
    owner_current, plan_for, repo as repo,
)


@pytest.mark.parametrize('path', ['deploy/public/worker/prepare-full-agent-runtime.sh',
    'deploy/public/worker/verify_pi_mcp_runtime_inputs.py', 'deploy/public/worker/stage_pi_npm_candidate.py'])
def test_worker_build_inputs_rebuild_the_image(path):
    batch = plan.classify([path], [])
    assert batch.manual == [] and batch.kinds == {'image', 'worker'}


def test_synthetic_adapter_is_not_shipped():
    batch = plan.classify(['deploy/public/worker/guest-pi-mail-mcp.ts'], [])
    assert batch.manual == [] and batch.kinds == set()


@pytest.mark.parametrize('path', ['deploy/pi/Dockerfile', 'deploy/pi/mcp.json', 'deploy/pi/workflow/bridge.ts',
                                 'deploy/pi/workflow/skills/timelines/SKILL.md'])
def test_owner_pi_paths_have_an_owner_action_only_after_cutover(path):
    assert plan.classify([path], []).manual == [path]
    assert plan.classify([path], [], owner_track=True).manual == []
    assert plan.classify_owner([path])
    assert plan.owner_pi_changed([path])


def test_locked_pi_dependencies_ship_both_worker_and_owner_runtime():
    path = 'deploy/pi/pi-pkgs/package-lock.json'
    assert plan.classify([path], [], owner_track=True).kinds == {'image', 'worker'}
    assert plan.classify_owner([path]) and plan.owner_pi_changed([path])
    assert not plan.owner_pi_changed(['src/gmail_search/server.py', 'deploy/pi/models.json', 'deploy/pi/README.md'])


def test_plan_records_owner_pi_work_even_when_invited_track_is_current(install):
    root, main, _ = install
    target = commit(main, {'deploy/pi/Dockerfile': 'FROM synthetic\n'})
    (root/'public-releases/old/QUALIFIED.json').write_text(json.dumps({'commit': target}))
    result = plan_for(root, main)
    assert result['action'] == 'ship' and result['kinds'] == ['owner']
    assert result['ownerPiChanged'] is True


def fake_docker(host, *, fail_compose=False, on_compose=lambda: None):
    original_run, original_capture = host.runner.run, host.runner.capture
    calls = []
    active = {'image': 'sha256:'+'a'*64, 'version': '0.84.4'}

    def command(args, **kwargs):
        args = list(map(str, args))
        calls.append((args, kwargs))
        if args[:3] == ['docker', 'image', 'inspect']:
            return 'sha256:'+'b'*64+'\n'
        if args[:2] == ['docker', 'inspect']:
            if args[-1] == '{{.Image}}':
                return active['image']+'\n'
            return 'pi\n'
        if args[:2] == ['docker', 'exec']:
            return active['version']+'\n'
        if args[:2] == ['docker', 'run']:
            return '1.5.0\n'
        if args[:2] == ['docker', 'compose']:
            on_compose()
            image = kwargs['env']['PI_IMAGE_TAG']
            candidate = image.startswith('deploy-')
            active.update(image='sha256:'+('b' if candidate else 'a')*64,
                          version='1.5.0' if candidate else '0.84.4')
            if candidate and fail_compose:
                raise RuntimeError('synthetic recreate failed')
        return ''

    def run(args, **kwargs):
        if str(args[0]) == 'docker':
            command(args, **kwargs)
            return 0
        return original_run(args, **kwargs)

    def capture(args, **kwargs):
        if str(args[0]) == 'docker':
            return command(args, **kwargs)
        return original_capture(args, **kwargs)

    host.runner.run, host.runner.capture = run, capture
    return calls, active


def pi_state(root, state):
    checkout = root/'checkout/deploy/pi'
    checkout.mkdir(parents=True, exist_ok=True)
    (checkout/'.env').write_text('GMS_MCP_URL=http://host.docker.internal:7878/mcp\nGEMINI_API_KEY=private-test-key\n')
    (checkout/'docker-compose.yml').write_text('services: {}\n')
    state.set(ownerPi={'image': 'gmail-search-pi:deploy-'+'f'*40, 'version': '1.5.0', 'id': 'sha256:'+'b'*64})


def test_package_builds_and_checks_pi_from_owner_release_without_live_state(tmp_path):
    from gmail_search.deploy import owner_pi

    host = host_for(tmp_path, Systemd())
    release = tmp_path/'owner-releases/new'
    packages = release/'deploy/pi/pi-pkgs'
    packages.mkdir(parents=True)
    (packages/'package.json').write_text(json.dumps({'dependencies': {'@earendil-works/pi-coding-agent': '1.5.0'}}))
    calls, _ = fake_docker(host)
    value = owner_pi.package(host, release, 'f'*40, tmp_path/'logs')
    assert value == {'image': 'gmail-search-pi:deploy-'+'f'*40, 'version': '1.5.0', 'id': 'sha256:'+'b'*64}
    build = calls[0][0]
    assert build == ['docker', 'build', '--tag', value['image'], str(release/'deploy/pi')]
    assert any(args[:2] == ['docker', 'run'] and '--network' in args and 'none' in args and '--version' in args for args, _ in calls)
    assert not any('compose' in args or 'setup.sh' in repr(args) for args, _ in calls)


def test_pi_build_refuses_unexpected_version(tmp_path):
    from gmail_search.deploy import owner_pi

    host = host_for(tmp_path, Systemd())
    packages = tmp_path/'release/deploy/pi/pi-pkgs'
    packages.mkdir(parents=True)
    (packages/'package.json').write_text(json.dumps({'dependencies': {'@earendil-works/pi-coding-agent': '1.5.1'}}))
    fake_docker(host)
    with pytest.raises(RuntimeError, match='version'):
        owner_pi.package(host, tmp_path/'release', 'f'*40, tmp_path/'logs')


def test_package_phase_records_actual_pi_build_when_plan_requires_it(install,monkeypatch):
    root, main, _ = install
    commit(main, {'deploy/pi/Dockerfile': 'FROM synthetic\n'})
    host = host_for(root, Systemd())
    state = phases.State(root/'state/state.json')
    state.set(**plan_for(root,main))
    built = []
    candidate = {'image': 'gmail-search-pi:deploy-test', 'id': 'sha256:'+'b'*64, 'version': '1.5.0'}
    def package_owner(host,tree,out,commit,logs):out.mkdir(parents=True)
    def package_pi(host,out,commit,logs):
        built.append((out,commit))
        return candidate
    monkeypatch.setattr(phases,'package_owner',package_owner)
    monkeypatch.setattr(phases.owner_pi,'package',package_pi)
    phases.package_phase(host,main,state,dry_run=False)
    assert built==[(root/'owner-releases'/state.data['release'],state.data['target'])]
    assert state.data['ownerPi']==candidate


def test_activation_recreates_pi_with_existing_environment_and_mounts_then_can_rollback(activating):
    root, state = activating
    pi_state(root, state)
    systemd = Systemd()
    host = host_for(root, systemd)
    calls, active = fake_docker(host)

    phases.activate_phase(host, state)

    assert active['version'] == '1.5.0'
    assert state.data['ownerPiPrevious']['version'] == '0.84.4'
    assert any(args[:3] == ['docker', 'image', 'tag'] and args[3] == 'sha256:'+'a'*64 for args, _ in calls)
    compose, options = next((args, opts) for args, opts in calls if args[:2] == ['docker', 'compose'])
    assert str(root/'checkout/deploy/pi/docker-compose.yml') in compose
    assert str(root/'checkout/deploy/pi/.env') in compose
    assert '--no-build' in compose and '--force-recreate' in compose
    assert options['env']['GEMINI_API_KEY'] == 'private-test-key'
    assert 'private-test-key' not in repr(compose)
    assert any(event.startswith('stop gmail-search-serve.service') for event in systemd.events)

    phases.rollback_phase(host, state)
    assert active['version'] == '0.84.4' and owner_current(root) == 'old'


def test_failed_pi_recreate_restores_old_container_and_owner_release(activating,capsys):
    root, state = activating
    pi_state(root, state)
    host = host_for(root, Systemd())
    _, active = fake_docker(host, fail_compose=True)
    with pytest.raises(RuntimeError, match='rollback succeeded'):
        phases.activate_phase(host, state)
    assert active['version'] == '0.84.4' and owner_current(root) == 'old'
    assert 'private-test-key' not in state.path.read_text()
    assert 'private-test-key' not in capsys.readouterr().out


def test_release_without_pi_change_leaves_the_container_alone(activating):
    root, state = activating
    host = host_for(root, Systemd())
    calls, _ = fake_docker(host)
    phases.activate_phase(host, state)
    assert calls == []


def test_rollback_closes_owner_admission_before_recreating_pi(activating):
    root, state = activating
    pi_state(root, state)
    systemd = Systemd()
    host = host_for(root, systemd)
    admission = []
    fake_docker(host, on_compose=lambda: admission.append(systemd.events[-1]))
    phases.activate_phase(host, state)
    phases.rollback_phase(host, state)
    assert len(admission) == 2
    assert all(event.startswith('stop gmail-search-serve.service') for event in admission)


def test_resumed_activation_preserves_the_original_rollback_image(activating):
    from gmail_search.deploy import owner_pi

    root,state=activating
    pi_state(root,state)
    host=host_for(root,Systemd())
    calls,_=fake_docker(host)
    owner_pi.activate(host,state)
    previous=dict(state.data['ownerPiPrevious'])
    owner_pi.activate(host,state)
    assert state.data['ownerPiPrevious']==previous
    assert previous['version']=='0.84.4'
    assert len([args for args,_ in calls if args[:3]==['docker','image','tag']])==1
