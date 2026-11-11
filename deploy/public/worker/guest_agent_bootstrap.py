"""Fixed full-agent envelope, separate from historical tool-only bootstraps."""
import json
import re
import socket
import struct
import time

from guest_run_bootstrap import _pairs
from guest_tool_config import RAW_PROFILE, parse_tool_config

PROFILE='mail-agent-pi-v1'
CLAUDE_PROFILE='mail-agent-claude-v1'
PI_GEMINI_PROFILE='mail-agent-pi-gemini-v1'
PI_OPUS_PROFILE='mail-agent-pi-opus-v1'
PI_SONNET_5_5_PROFILE='mail-agent-pi-sonnet-5-5-v1'
PI_SONNET_4_6_PROFILE='mail-agent-pi-sonnet-4-6-v1'
PI_MANIFEST_PROFILE='mail-agent-pi-manifest-v1'
# Closed set: which agent runs is chosen by the trusted controller, never by
# the guest or the model. Anything else is refused before a runner starts.
PROFILES=frozenset({PROFILE,CLAUDE_PROFILE,PI_GEMINI_PROFILE,PI_OPUS_PROFILE,
    PI_SONNET_5_5_PROFILE,PI_SONNET_4_6_PROFILE,PI_MANIFEST_PROFILE})
MAX_FRAME=32768
MAX_PROMPT=16384
_TOKEN=re.compile(r'[a-f0-9]{64}\Z',re.ASCII)


_WORKSPACE_SCOPES=frozenset({
    'https://www.googleapis.com/auth/drive.readonly',
    'https://www.googleapis.com/auth/drive.metadata.readonly',
    'https://www.googleapis.com/auth/gmail.readonly',
    'https://www.googleapis.com/auth/documents.readonly',
    'https://www.googleapis.com/auth/spreadsheets.readonly',
    'https://www.googleapis.com/auth/presentations.readonly',
    'https://www.googleapis.com/auth/userinfo.email',
    'https://www.googleapis.com/auth/userinfo.profile','openid','email','profile'})


def validate_workspace_credential(value):
    """Validate the exact short-lived bearer descriptor; never accept refresh authority."""
    if type(value) is not dict or set(value)!={'access_token','expires_at','scopes'}:raise ValueError()
    token,expires,scopes=value['access_token'],value['expires_at'],value['scopes']
    if (type(token) is not str or not 8<=len(token)<=8192
            or any(not 33<=ord(char)<=126 for char in token)
            or type(expires) not in (int,float) or not time.time()<expires<253402300800
            or type(scopes) is not list or not 1<=len(scopes)<=len(_WORKSPACE_SCOPES)
            or any(type(scope) is not str for scope in scopes)
            or len(scopes)!=len(set(scopes)) or set(scopes)-_WORKSPACE_SCOPES
            or 'https://www.googleapis.com/auth/drive.readonly' not in scopes):raise ValueError()


def validate_inference_limits(value):
    """Bounded metadata for the fixed local Manifest model, without a route."""
    if type(value) is not dict or set(value)!={'context_window','max_output_tokens','reasoning','adaptive_thinking','input_modalities'}:
        raise ValueError()
    context,output,modalities=value['context_window'],value['max_output_tokens'],value['input_modalities']
    if (type(context) is not int or not 1<=context<=16777216
            or type(output) is not int or not 1<=output<=min(16384,context)
            or type(value['reasoning']) is not bool
            or type(value['adaptive_thinking']) is not bool
            or type(modalities) is not list or not 1<=len(modalities)<=2
            or any(type(item) is not str or item not in ('text','image') for item in modalities)
            or 'text' not in modalities or len(set(modalities))!=len(modalities)):
        raise ValueError()


def validate_config(value):
    try:
        keys={'version','profile','prompt','tool_config','inference_capability','events_capability'}
        if (type(value) is not dict or type(value.get('version')) is not int
                or value['version'] not in (1,2,3) or value.get('profile') not in PROFILES):
            raise ValueError()
        version=value['version']
        expected=keys if version==1 else keys|{'workspace_credential'} if version==2 else keys|{'inference_limits'}|({'workspace_credential'} if 'workspace_credential' in value else set())
        if (set(value)!=expected or (version==2 and value['profile']==CLAUDE_PROFILE)
                or (version==3 and value['profile']!=PI_MANIFEST_PROFILE)):
            raise ValueError()
        if version==3:validate_inference_limits(value['inference_limits'])
        if 'workspace_credential' in value:validate_workspace_credential(value['workspace_credential'])
        prompt=value['prompt']
        if (type(prompt) is not str or not prompt.strip() or '\x00' in prompt
                or not 0<len(prompt.encode('utf-8'))<=MAX_PROMPT):
            raise ValueError()
        config=parse_tool_config(value['tool_config'])
        if config.profile!=RAW_PROFILE or config.version!=3:
            raise ValueError()
        for key in ('inference_capability','events_capability'):
            if type(value[key]) is not str or not _TOKEN.fullmatch(value[key]):raise ValueError()
        # Snapshot bounded JSON primitives; callers cannot mutate a shared config.
        raw=json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
        if len(raw)>MAX_FRAME:raise ValueError()
        return json.loads(raw)
    except (ValueError,TypeError,UnicodeError,RecursionError):
        raise ValueError('Invalid agent bootstrap.') from None


def encode_config(value):
    raw=json.dumps(validate_config(value),ensure_ascii=False,separators=(',',':')).encode('utf-8')
    return struct.pack('!I',len(raw))+raw


def read_config(read):
    def exact(size):
        data=bytearray()
        while len(data)<size:
            part=read(size-len(data))
            if not part or len(part)>size-len(data):raise ValueError('Invalid agent bootstrap.')
            data.extend(part)
        return bytes(data)
    size=struct.unpack('!I',exact(4))[0]
    if not 0<size<=MAX_FRAME:raise ValueError('Invalid agent bootstrap.')
    try:
        value=json.loads(exact(size).decode('utf-8'),object_pairs_hook=_pairs)
        value=validate_config(value)
    except (ValueError,TypeError,UnicodeError,RecursionError):
        raise ValueError('Invalid agent bootstrap.') from None
    if read(1)!=b'':raise ValueError('Invalid agent bootstrap.')
    return value


def receive():
    end=time.monotonic()+5
    with socket.socket(socket.AF_VSOCK,socket.SOCK_STREAM) as peer:
        peer.settimeout(5)
        peer.connect((2,8002))
        def read(size):
            remaining=end-time.monotonic()
            if remaining<=0:raise TimeoutError('Agent bootstrap deadline.')
            peer.settimeout(remaining)
            return peer.recv(size)
        return read_config(read)
