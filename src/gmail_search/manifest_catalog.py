"""Bounded private snapshots of a Manifest Harness's discovered model catalog.

The operator exports `mnfst models <agent> --cost --capabilities`; the app never
needs management credentials and never asks a browser to choose an upstream URL.
"""
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import hashlib
import json
import os
from pathlib import Path
import re
import stat

_MAX_BYTES = 1024 * 1024
_MAX_ROWS = 512
_MAX_CONTEXT = 16777216
MIN_AGENT_CONTEXT = 32768
_MAX_RATE = 10**8
_MAX_RESERVATION = 10**12
_REQUIRED = frozenset({'text', 'tools', 'stream'})
_PROVIDER = re.compile(r'[a-z][a-z0-9_-]{0,63}\Z')
_IDENTITY = re.compile(r'[a-z][a-z0-9_-]{0,63}/[A-Za-z0-9_./:-]{1,128}\Z')
# Claude 4.5 and earlier support manual thinking only. Discovery uses both
# family-first and version-first names, with hyphens or dots for minor versions.
_CLAUDE_FAMILY = r'(?:sonnet|opus|haiku)'
_MANUAL_CLAUDE_VERSION = r'(?:3(?:[.-]\d{1,2})?|4(?:[.-][0-5])?)'
_MANUAL_CLAUDE = re.compile(
    rf'anthropic/claude-(?:{_CLAUDE_FAMILY}-{_MANUAL_CLAUDE_VERSION}'
    rf'|{_MANUAL_CLAUDE_VERSION}-{_CLAUDE_FAMILY})(?:-(?:\d{{8}}|latest))?\Z')
_ERROR = 'Manifest model catalog is unavailable.'


class CatalogError(ValueError):
    def __init__(self):
        super().__init__(_ERROR)


def _identity(value):
    if (type(value) is not str or not _IDENTITY.fullmatch(value)
            or '..' in value or value.count('/') != 1):
        raise CatalogError()
    return value


def runtime_for_model(identity):
    return 'pi_manifest_model_' + hashlib.sha256(_identity(identity).encode()).hexdigest()[:24]


@dataclass(frozen=True)
class CatalogModel:
    id: str
    runtime: str
    context_window: int
    max_output_tokens: int
    input_units_per_token: int
    output_units_per_token: int
    reasoning: bool
    input_modalities: tuple[str, ...]
    client_context_window: int | None = None

    @property
    def adaptive_thinking(self):
        """Keep legacy Claude models on manual thinking without changing discovery."""
        return _MANUAL_CLAUDE.fullmatch(self.id) is None

    def __post_init__(self):
        _identity(self.id)
        if self.client_context_window is None:
            object.__setattr__(self,'client_context_window',self.context_window)
        if (self.runtime != runtime_for_model(self.id)
                or type(self.context_window) is not int or not 2 <= self.context_window <= _MAX_CONTEXT
                or type(self.client_context_window) is not int
                or not 2 <= self.client_context_window <= self.context_window
                or type(self.max_output_tokens) is not int
                or not 1 <= self.max_output_tokens <= min(16384, self.client_context_window // 2)
                or any(type(rate) is not int or not 1 <= rate <= _MAX_RATE
                    for rate in (self.input_units_per_token, self.output_units_per_token))
                or type(self.reasoning) is not bool
                or type(self.input_modalities) is not tuple
                or self.input_modalities not in (('text',), ('text', 'image'))
                or 2*self.context_window*self.input_units_per_token
                    + self.max_output_tokens*self.output_units_per_token > _MAX_RESERVATION):
            raise CatalogError()


def _strings(value):
    if (type(value) is not list or len(value) > 32
            or any(type(item) is not str or not 1 <= len(item) <= 64 for item in value)
            or len(value) != len(set(value))):
        raise CatalogError()
    return frozenset(value)


def _rate(value):
    if type(value) not in (int, float, Decimal):
        raise CatalogError()
    try:
        amount = Decimal(str(value))
        if not amount.is_finite() or amount < 0 or amount > Decimal(_MAX_RATE) / 1000000:
            raise CatalogError()
        # Round in token-price units before scaling: multiplying first can
        # erase a tiny fractional micro-unit under Decimal's context precision.
        rounded = amount.quantize(Decimal('0.000001'), rounding=ROUND_CEILING)
        rate = max(1, int(rounded.scaleb(6)))
    except (InvalidOperation, ValueError, OverflowError):
        raise CatalogError() from None
    if rate > _MAX_RATE:
        raise CatalogError()
    return rate


def _row(value):
    if type(value) is not dict:
        raise CatalogError()
    provider, model = value.get('provider'), value.get('model')
    provider = 'gemini' if provider == 'google' else provider
    if type(provider) is not str or type(model) is not str:
        raise CatalogError()
    if not _PROVIDER.fullmatch(provider):
        raise CatalogError()
    if '/' in model:
        # The native served-identity validator accepts provider/model, not a
        # nested model namespace. Do not offer an option it cannot validate.
        identity = provider + '/' + model
        if not _IDENTITY.fullmatch(identity) or '..' in identity:
            raise CatalogError()
        return identity, None
    identity = _identity(provider + '/' + model)
    features = _strings(value.get('capabilities'))
    if not _REQUIRED <= features:
        return identity, None
    context = value.get('context_window')
    inputs, outputs = value.get('input_price_per_token'), value.get('output_price_per_token')
    if context is None or inputs is None or outputs is None:
        return identity, None
    if type(context) is not int or not 2 <= context <= _MAX_CONTEXT:
        raise CatalogError()
    if context < MIN_AGENT_CONTEXT:
        return identity, None
    reasoning = value.get('capability_reasoning')
    if reasoning is not None and type(reasoning) is not bool:
        raise CatalogError()
    modalities = _strings(value.get('input_modalities', ['text']))
    if 'text' not in modalities:
        return identity, None
    output = value.get('max_output_tokens')
    if output is not None and (type(output) is not int or output < 1):
        raise CatalogError()
    cap = 4096 if context <= 131072 else 16384
    cap = min(cap, context // 2, output if output is not None else cap)
    return identity, CatalogModel(id=identity, runtime=runtime_for_model(identity), context_window=context,
        max_output_tokens=cap, input_units_per_token=_rate(inputs), output_units_per_token=_rate(outputs),
        reasoning=bool(reasoning), input_modalities=('text','image') if 'image' in modalities else ('text',))


def _merge(left, right):
    return replace(left, context_window=max(left.context_window, right.context_window),
        client_context_window=min(left.client_context_window,right.client_context_window),
        max_output_tokens=min(left.max_output_tokens, right.max_output_tokens),
        input_units_per_token=max(left.input_units_per_token, right.input_units_per_token),
        output_units_per_token=max(left.output_units_per_token, right.output_units_per_token),
        reasoning=left.reasoning and right.reasoning,
        input_modalities=tuple(item for item in left.input_modalities if item in right.input_modalities))


def parse_catalog(value):
    """Return a deterministic immutable catalog; unknown/ineligible routes are omitted."""
    if type(value) is not dict or type(value.get('models')) is not list or len(value['models']) > _MAX_ROWS:
        raise CatalogError()
    if 'count' in value and (type(value['count']) is not int or value['count'] != len(value['models'])):
        raise CatalogError()
    models, blocked = {}, set()
    for raw in value['models']:
        identity, model = _row(raw)
        if model is None:
            blocked.add(identity)
        elif identity not in models:
            models[identity] = model
        else:
            models[identity] = _merge(models[identity], model)
    return tuple(models[identity] for identity in sorted(models.keys() - blocked))


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CatalogError()
        result[key] = value
    return result


def _constant(value):
    raise CatalogError()


def _private_bytes(path):
    if not path.is_absolute() or not hasattr(os, 'O_NOFOLLOW'):
        raise CatalogError()
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(descriptor)
        if (not stat.S_ISREG(before.st_mode) or stat.S_IMODE(before.st_mode) != 0o600
                or before.st_uid != os.getuid() or before.st_size > _MAX_BYTES):
            raise CatalogError()
        parts, remaining = [], _MAX_BYTES + 1
        while remaining:
            chunk = os.read(descriptor, min(remaining, 65536))
            if not chunk:
                break
            parts.append(chunk)
            remaining -= len(chunk)
        after = os.fstat(descriptor)
        if (not remaining or (before.st_dev, before.st_ino, before.st_mode, before.st_uid,
                before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_dev, after.st_ino, after.st_mode, after.st_uid,
                    after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise CatalogError()
        return b''.join(parts)
    finally:
        os.close(descriptor)


def load_catalog_from_env():
    value = os.environ.get('MANIFEST_MODEL_CATALOG')
    if value is None:
        return ()
    try:
        if not value:
            raise CatalogError()
        return parse_catalog(json.loads(_private_bytes(Path(value)), object_pairs_hook=_unique,
            parse_constant=_constant, parse_float=Decimal))
    except Exception:
        raise CatalogError() from None
