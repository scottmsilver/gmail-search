"""Loopback-only opaque HTTPS CONNECT transport for Google API destinations.

No OAuth, commands, HTTP methods inside TLS, or API responses are interpreted.
The system resolver is trusted and may delay shutdown until getaddrinfo returns;
closing fences prevent a late DNS answer from starting a new connection.
"""
import http.server
import ipaddress
import re
import select
import socket
import threading
import time

MAX_CONNECTIONS = 8
MAX_HEADER_BYTES = 8192
MAX_TUNNEL_BYTES = 12 * 1024**2
CONNECT_SECONDS = 2
HEADER_SECONDS = 5
TUNNEL_IDLE_SECONDS = 30
TUNNEL_SECONDS = 90
_AUTHORITY = re.compile(r'((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+googleapis\.com):443\Z', re.ASCII)
_ESTABLISHED = b'HTTP/1.1 200 Connection established\r\n\r\n'


def _authority(value):
    if not isinstance(value, str) or len(value) > 259:
        raise ValueError()
    match = _AUTHORITY.fullmatch(value.lower())
    if match is None:
        raise ValueError()
    return match[1]


def _resolve(host, port):
    return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)


def _addresses(records):
    if not isinstance(records, (list, tuple)) or not 1 <= len(records) <= 64:
        raise PermissionError()
    results = []
    for family, kind, protocol, _, address in records:
        ip = ipaddress.ip_address(address[0])
        if (family not in (socket.AF_INET, socket.AF_INET6) or kind != socket.SOCK_STREAM
                or protocol not in (0, socket.IPPROTO_TCP) or address[1] != 443
                or ip.version != (4 if family == socket.AF_INET else 6)
                or '%' in address[0]
                or not ip.is_global or ip.is_multicast or ip.is_reserved
                or ip.is_loopback or ip.is_link_local or ip.is_unspecified
                or (len(address) == 4 and address[3] != 0)):
            raise PermissionError()
        numeric = (str(ip), 443) if family == socket.AF_INET else (str(ip), 443, 0, 0)
        results.append((family, numeric))
    return results


def _pump(client, target, *, closing):
    deadline = time.monotonic() + TUNNEL_SECONDS
    sizes = {client: 0, target: 0}
    peers = {client: target, target: client}
    while not closing.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        readable, _, _ = select.select(list(peers), [], [], min(TUNNEL_IDLE_SECONDS, remaining))
        if not readable:
            return
        for source in readable:
            data = source.recv(65536)
            if not data:
                return
            sizes[source] += len(data)
            if sizes[source] > MAX_TUNNEL_BYTES:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            peers[source].settimeout(min(TUNNEL_IDLE_SECONDS, remaining))
            peers[source].sendall(data)


class _Headers:
    def __init__(self, stream):
        self.stream, self.total = stream, 0

    def readline(self, limit=-1):
        line = self.stream.readline(min(limit, 4097) if limit >= 0 else 4097)
        self.total += len(line)
        if len(line) > 4096 or self.total > MAX_HEADER_BYTES:
            raise ValueError()
        return line

    def __getattr__(self, name):
        return getattr(self.stream, name)


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    # No buffered TLS bytes may be swallowed while parsing CONNECT headers.
    rbufsize = 0

    def setup(self):
        self.request.settimeout(HEADER_SECONDS)
        self.timer = threading.Timer(HEADER_SECONDS, self._interrupt)
        self.timer.daemon = True
        self.timer.start()
        super().setup()
        self.rfile = _Headers(self.rfile)

    def _interrupt(self):
        try:
            self.request.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def parse_request(self):
        try:
            return super().parse_request()
        finally:
            self.timer.cancel()

    def finish(self):
        self.timer.cancel()
        super().finish()

    def log_message(self, *_):
        pass

    def send_error(self, code, *args, **kwargs):
        self.close_connection = True
        self.wfile.write(f'HTTP/1.1 {code} Proxy request unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n'.encode('ascii'))

    def do_CONNECT(self):
        self.close_connection = True
        target = None
        started = False
        try:
            host = _authority(self.path)
            if (self.request_version != 'HTTP/1.1' or len(self.headers) != 1
                    or self.headers.get_all('Host') != [self.path]):
                raise ValueError()
            target = self.server.connect_google(host)
            self.request.settimeout(TUNNEL_IDLE_SECONDS)
            target.settimeout(TUNNEL_IDLE_SECONDS)
            self.wfile.write(_ESTABLISHED)
            started = True
            _pump(self.request, target, closing=self.server.closing)
        except (ValueError, PermissionError) as error:
            if not started:
                self.send_error(403 if isinstance(error, PermissionError) else 400)
        except (OSError, TimeoutError):
            if not started:
                self.send_error(502)
        finally:
            if target is not None:
                self.server.release(target)


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = False
    allow_reuse_address = True

    def __init__(self, address, *, resolver, dial):
        self.closing = threading.Event()
        self.active_lock = threading.Lock()
        self.active = set()
        self.slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self.resolver, self.dial = resolver, dial
        super().__init__(address, _Handler)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            request.close()
            return
        with self.active_lock:
            if self.closing.is_set():
                self.slots.release()
                request.close()
                return
            self.active.add(request)
        try:
            super().process_request(request, address)
        except BaseException:
            self.release(request)
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.release(request)
            self.slots.release()

    def handle_error(self, *_):
        pass  # Never log request headers, provider traffic, or diagnostics.

    def release(self, peer):
        with self.active_lock:
            self.active.discard(peer)
            peer.close()

    def connect_google(self, host):
        # One trusted DNS lookup, then only the resulting numeric addresses.
        if self.closing.is_set():
            raise OSError()
        addresses = _addresses(self.resolver(host, 443))
        deadline = time.monotonic() + CONNECT_SECONDS
        for family, address in addresses:
            target = None
            with self.active_lock:
                if self.closing.is_set():
                    raise OSError()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                try:
                    if self.dial is not None:
                        target = self.dial(family, address, remaining)
                    else:
                        target = socket.socket(family, socket.SOCK_STREAM)
                        target.settimeout(remaining)
                        target.connect(address)
                    self.active.add(target)
                    return target
                except OSError:
                    if target is not None:
                        target.close()
        raise OSError()

    def interrupt(self):
        with self.active_lock:
            self.closing.set()
            for peer in self.active:
                try:
                    peer.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                peer.close()


class GoogleHTTPSProxy:
    """Own a loopback listener, bounded worker threads and their tunnel sockets."""
    def __init__(self, port=8093, *, _resolver=None, _dial=None):
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError('Invalid Google proxy port')
        self.port = port
        self._resolver, self._dial = _resolver or _resolve, _dial
        self.server = self.thread = None
        self._close_lock = threading.Lock()
        self._closed = False

    @property
    def closing(self):
        return self.server.closing

    @property
    def active(self):
        with self.server.active_lock:
            return frozenset(self.server.active)

    def start(self):
        if self.server is not None or self._closed:
            raise RuntimeError('Google proxy already started or closed')
        self.server = _Server(('127.0.0.1', self.port), resolver=self._resolver, dial=self._dial)
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .05}, daemon=False)
        try:
            self.thread.start()
        except BaseException:
            self.server.server_close()
            raise
        return self

    def close(self):
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            if self.server is None:
                return
            self.server.interrupt()
            if self.thread is not None and self.thread.is_alive():
                self.server.shutdown()
            self.server.server_close()
            if self.thread is not None and self.thread.ident is not None:
                self.thread.join()
