"""Opaque Google-only CONNECT transport: no API commands or OAuth interpretation."""
import importlib
import socket
import threading
import time

import pytest


def module():
    return importlib.import_module('gmail_search.gateway.google_egress')


def receive_header(peer):
    data = bytearray()
    while not data.endswith(b'\r\n\r\n'):
        chunk = peer.recv(1)
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)


def connect(proxy, authority='www.googleapis.com:443', extra=b'', headers=None):
    peer = socket.create_connection(('127.0.0.1', proxy.port), timeout=2)
    header = b'Host: ' + authority.encode() + b'\r\n' if headers is None else headers
    peer.sendall(b'CONNECT ' + authority.encode() + b' HTTP/1.1\r\n' + header + extra + b'\r\n')
    return peer


@pytest.fixture
def target():
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen(8)
    listener.settimeout(.1)
    stopped = threading.Event()
    seen, peers, workers = [], [], []
    settings = {'delay': 0}
    def echo(peer):
        with peer:
            try:
                while data := peer.recv(65536):
                    seen.append(data)
                    if settings['delay']:time.sleep(settings['delay'])
                    peer.sendall(data)
            except OSError:
                pass
    def accept():
        while not stopped.is_set():
            try:
                peer, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            peers.append(peer)
            thread = threading.Thread(target=echo, args=(peer,))
            workers.append(thread)
            thread.start()
    thread = threading.Thread(target=accept)
    thread.start()
    try:
        yield listener.getsockname(), seen, settings
    finally:
        stopped.set()
        listener.close()
        for peer in peers:
            try: peer.shutdown(socket.SHUT_RDWR)
            except OSError: pass
        thread.join(2)
        for worker in workers: worker.join(2)


def fixture_proxy(target, *, resolver=None):
    resolved, dialed = [], []
    def resolve(host, port):
        resolved.append((host, port))
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', ('8.8.8.8', 443))]
    def dial(family, address, timeout):
        dialed.append((family, address))
        return socket.create_connection(target[0], timeout=timeout)
    proxy = module().GoogleHTTPSProxy(port=0, _resolver=resolver or resolve, _dial=dial).start()
    return proxy, resolved, dialed


def test_connect_is_opaque_and_resolves_once_then_dials_numeric_public_address(target):
    proxy, resolved, dialed = fixture_proxy(target)
    try:
        with connect(proxy) as peer:
            assert receive_header(peer) == b'HTTP/1.1 200 Connection established\r\n\r\n'
            payload = b'\x16\x03\x01opaque TLS bytes\x00\xff'
            peer.sendall(payload)
            assert peer.recv(1024) == payload
        assert resolved == [('www.googleapis.com', 443)]
        assert dialed == [(socket.AF_INET, ('8.8.8.8', 443))]
        assert b''.join(target[1]) == payload
    finally:
        proxy.close()
    assert not proxy.thread.is_alive()
    proxy.close()


@pytest.mark.parametrize('authority', [
    'attacker.example:443', 'www.googleapis.com.attacker.example:443',
    'attackergoogleapis.com:443', 'www.googleapis.com.:443', 'www.googleapis.com:80',
    '127.0.0.1:443', '[::1]:443', 'user@www.googleapis.com:443',
    'www%2egoogleapis.com:443', 'www.googleapis.com:443/path', 'www.googleapis.com:443:443',
    '-bad.googleapis.com:443', 'foo..googleapis.com:443',
])
def test_bad_authorities_are_denied_without_dns(target, authority):
    proxy, resolved, dialed = fixture_proxy(target)
    try:
        with connect(proxy, authority) as peer:
            assert receive_header(peer).startswith(b'HTTP/1.1 400')
        assert not resolved and not dialed
    finally:
        proxy.close()


@pytest.mark.parametrize('headers', [
    b'Host: www.googleapis.com:443\r\nAuthorization: Bearer private\r\n',
    b'Host: www.googleapis.com:443\r\nProxy-Authorization: private\r\n',
    b'Host: www.googleapis.com:443\r\nContent-Length: 0\r\n',
    b'Host: attacker.example\r\n', b'',
    b'Host: www.googleapis.com:443\r\nHost: www.googleapis.com:443\r\n',
])
def test_extra_missing_or_mismatched_headers_are_denied(target, headers):
    proxy, resolved, dialed = fixture_proxy(target)
    try:
        with connect(proxy, headers=headers) as peer:
            response = receive_header(peer)
            assert response.startswith(b'HTTP/1.1 400') and b'private' not in response
        assert not resolved and not dialed
    finally:
        proxy.close()


@pytest.mark.parametrize('ip', ['127.0.0.1', '10.0.0.1', '169.254.169.254', '100.64.0.1',
    '192.0.2.1', '224.0.0.1', '::1', 'fc00::1', 'fe80::1', '::ffff:127.0.0.1'])
def test_private_special_or_nonpublic_dns_answers_are_never_dialed(target, ip):
    family = socket.AF_INET6 if ':' in ip else socket.AF_INET
    def resolve(host, port):
        return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', (ip, 443))]
    proxy, _, dialed = fixture_proxy(target, resolver=resolve)
    try:
        with connect(proxy) as peer:
            assert receive_header(peer).startswith(b'HTTP/1.1 403')
        assert not dialed
    finally:
        proxy.close()


def test_close_drains_active_tunnel_and_peer_socket(target):
    proxy, _, _ = fixture_proxy(target)
    peer = connect(proxy)
    assert receive_header(peer).startswith(b'HTTP/1.1 200')
    proxy.close()
    assert not proxy.thread.is_alive()
    assert peer.recv(1) == b''
    peer.close()
    assert not proxy.active


def test_close_during_dns_waits_for_resolver_and_never_dials_late(target):
    entered, release = threading.Event(), threading.Event()
    def resolve(host, port):
        entered.set()
        release.wait(2)
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', ('8.8.8.8', 443))]
    proxy, _, dialed = fixture_proxy(target, resolver=resolve)
    peer = connect(proxy)
    assert entered.wait(1)
    closed = threading.Thread(target=proxy.close)
    closed.start()
    deadline = time.monotonic() + 1
    while not proxy.closing.is_set() and time.monotonic() < deadline:
        time.sleep(.001)
    assert proxy.closing.is_set()
    release.set()
    closed.join(2)
    assert not closed.is_alive() and not dialed and not proxy.active
    peer.close()


def test_tunnel_byte_limit_rejects_overrun_without_forwarding(target, monkeypatch):
    monkeypatch.setattr(module(), 'MAX_TUNNEL_BYTES', 4)
    proxy, _, _ = fixture_proxy(target)
    try:
        with connect(proxy) as peer:
            assert receive_header(peer).startswith(b'HTTP/1.1 200')
            peer.sendall(b'12345')
            assert peer.recv(1) == b''
        assert not target[1]
    finally:
        proxy.close()


def test_host_proxy_binds_only_loopback(target):
    proxy, _, _ = fixture_proxy(target)
    try:
        assert proxy.server.server_address[0] == '127.0.0.1'
    finally:
        proxy.close()


def test_connection_slots_are_bounded_and_release_on_close(target, monkeypatch):
    monkeypatch.setattr(module(), 'MAX_CONNECTIONS', 1)
    proxy, resolved, _ = fixture_proxy(target)
    first = socket.create_connection(('127.0.0.1', proxy.port), timeout=2)
    try:
        end = time.monotonic()+1
        while not proxy.active and time.monotonic() < end:time.sleep(.001)
        with socket.create_connection(('127.0.0.1', proxy.port), timeout=2) as extra:
            assert extra.recv(1) == b''
        assert not resolved
        first.close()
        end = time.monotonic()+1
        while proxy.active and time.monotonic() < end:time.sleep(.001)
        with connect(proxy) as peer:
            assert receive_header(peer).startswith(b'HTTP/1.1 200')
    finally:
        first.close();proxy.close()


def test_idle_tunnel_times_out_and_closes_both_peers(target, monkeypatch):
    monkeypatch.setattr(module(), 'TUNNEL_IDLE_SECONDS', .1)
    proxy, _, _ = fixture_proxy(target)
    try:
        with connect(proxy) as peer:
            assert receive_header(peer).startswith(b'HTTP/1.1 200')
            peer.settimeout(1)
            assert peer.recv(1) == b''
    finally:
        proxy.close()


def test_slow_headers_are_interrupted_before_dns(target, monkeypatch):
    monkeypatch.setattr(module(), 'HEADER_SECONDS', .1)
    proxy, resolved, dialed = fixture_proxy(target)
    try:
        with socket.create_connection(('127.0.0.1', proxy.port), timeout=1) as peer:
            peer.sendall(b'CONNECT www.googleapis.com:443 HTTP/1.1\r\nHost:')
            peer.settimeout(1)
            assert not peer.recv(1024).startswith(b'HTTP/1.1 200')
        assert not resolved and not dialed
    finally:
        proxy.close()


def test_oversized_headers_are_closed_before_dns(target):
    proxy, resolved, dialed = fixture_proxy(target)
    try:
        with socket.create_connection(('127.0.0.1', proxy.port), timeout=1) as peer:
            peer.sendall(b'CONNECT www.googleapis.com:443 HTTP/1.1\r\nHost: '+b'x'*9000+b'\r\n\r\n')
            try:response=peer.recv(1024)
            except ConnectionResetError:response=b''
            assert not response.startswith(b'HTTP/1.1 200')
        assert not resolved and not dialed
    finally:
        proxy.close()


@pytest.mark.parametrize('family,address',[
    (socket.AF_INET6,('8.8.8.8',443)),
    (socket.AF_INET,('2606:4700:4700::1111',443)),
])
def test_dns_family_mismatch_is_denied_before_numeric_dial(target,family,address):
    def resolve(host,port):
        return [(family,socket.SOCK_STREAM,socket.IPPROTO_TCP,'',address)]
    proxy,_,dialed=fixture_proxy(target,resolver=resolve)
    try:
        with connect(proxy) as peer:
            assert receive_header(peer).startswith(b'HTTP/1.1 403')
        assert not dialed
    finally:proxy.close()



def test_tunnel_allows_delayed_response_after_headers(target,monkeypatch):
    # Scale only tunnel select waits: the old 5s idle becomes .25s and the
    # 30s idle becomes 1.5s. The provider answers after .5s, beyond the old bound.
    target[2]['delay']=.5
    real_select=module().select.select
    monkeypatch.setattr(module().select,'select',lambda r,w,x,timeout:real_select(r,w,x,timeout/20))
    proxy,_,_=fixture_proxy(target)
    try:
        with connect(proxy) as peer:
            assert receive_header(peer).startswith(b'HTTP/1.1 200')
            peer.sendall(b'delayed Google response')
            assert peer.recv(1024)==b'delayed Google response'
    finally:proxy.close()
