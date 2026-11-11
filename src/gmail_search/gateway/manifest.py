"""Trusted per-run Manifest routes; guest model names never select a route."""
from dataclasses import dataclass,replace
import re

from gmail_search.pi_version import PI_CLIENT_PROFILE
from gmail_search.manifest_catalog import CatalogModel
from .escalation import step_of
from .provider import AnthropicRunService,ProviderProfile
from .registry import AccessDenied

STEP_TIERS=('gemini-lite','gemini-low','gemini-medium','gemini-high','gemini-argon')
RUNTIME_TIERS={'pi_manifest':'default','pi_manifest_opus':'opus',
    'pi_manifest_sonnet_5_5':'sonnet-5-5','pi_manifest_sonnet_4_6':'sonnet-4-6',
    'pi_manifest_gemini':'gemini-medium','pi_manifest_gemini_argon':'gemini-argon'}
RUNTIME_ALIASES={'pi_opus':'pi_manifest_opus','pi_sonnet_5_5':'pi_manifest_sonnet_5_5',
    'pi_sonnet_4_6':'pi_manifest_sonnet_4_6','pi_gemini':'pi_manifest_gemini',
    'pi_gemini_argon':'pi_manifest_gemini_argon'}
INPUT_CEILING=1048576
OUTPUT_CEILING=16384
_TIER=re.compile(r'[a-z][a-z0-9-]{0,63}\Z')
_MODEL=re.compile(r'[a-z][a-z0-9_-]*/[A-Za-z0-9_./:-]{1,128}\Z')


def parse_manifest_routes(value):
    if type(value) is not dict or not 1<=len(value)<=24 or 'default' not in value:
        raise ValueError('Invalid Manifest route policy.')
    routes={}
    for tier,models in value.items():
        if (type(tier) is not str or not _TIER.fullmatch(tier)
                or type(models) not in (list,tuple) or not 1<=len(models)<=6
                or any(type(model) is not str or not _MODEL.fullmatch(model) for model in models)
                or len(set(models))!=len(models)):
            raise ValueError('Invalid Manifest route policy.')
        routes[tier]=tuple(models)
    return routes


@dataclass(frozen=True)
class ManifestProfile(ProviderProfile):
    session_key: str|None=None
    tier: str|None=None
    allowed_models: tuple[str,...]=()
    escalation_step: int|None=None
    route_model: str|None=None

    def __post_init__(self):
        super().__post_init__()
        if (self.input_token_limit<2 or self.input_token_limit%2
                or self.model not in ('auto','claude-sonnet-4-6') or self.effort is not None
                or self.client_profile not in (PI_CLIENT_PROFILE,'claude-2.1.272')
                or self.session_key is not None and (type(self.session_key) is not str
                    or not re.fullmatch('[a-f0-9]{32}',self.session_key))
                or self.tier is not None and (type(self.tier) is not str or not _TIER.fullmatch(self.tier))
                or self.escalation_step is not None and (type(self.escalation_step) is not int
                    or not 0<=self.escalation_step<len(STEP_TIERS))):
            raise AccessDenied()
        try:models=parse_manifest_routes({'default':self.allowed_models})['default']
        except ValueError:raise AccessDenied() from None
        object.__setattr__(self,'allowed_models',models)
        if self.route_model is not None and (
                type(self.route_model) is not str or not _MODEL.fullmatch(self.route_model)
                or models!=(self.route_model,) or self.model!='auto'
                or self.client_profile!=PI_CLIENT_PROFILE or self.tier is not None
                or self.escalation_step is not None):
            raise AccessDenied()


class ManifestRunService(AnthropicRunService):
    profile_type=ManifestProfile

    def __init__(self,*args,routes,escalation=None,catalog=(),**kwargs):
        if (type(catalog) is not tuple or len(catalog)>512
                or any(type(model) is not CatalogModel for model in catalog)
                or len({model.id for model in catalog})!=len(catalog)
                or len({model.runtime for model in catalog})!=len(catalog)):
            raise ValueError('Invalid Manifest model catalog.')
        super().__init__(*args,**kwargs)
        self.manifest_routes=parse_manifest_routes(routes)
        self.escalation=escalation
        self.catalog=catalog

    def bind_profile(self,run_id,profile):
        if type(profile) is not ManifestProfile:raise AccessDenied()
        if profile.route_model is not None:
            selected=next((model for model in self.catalog if model.id==profile.route_model),None)
            if (selected is None or profile.input_token_limit<2*selected.context_window
                    or profile.output_token_limit>selected.max_output_tokens
                    or profile.input_units_per_token<selected.input_units_per_token
                    or profile.output_units_per_token<selected.output_units_per_token):
                raise AccessDenied()
        super().bind_profile(run_id,replace(profile,session_key=run_id))

    def _effective_profile(self,lease,profile):
        if self.escalation is None or profile.escalation_step is None:return profile
        tier=STEP_TIERS[self.escalation.step_for_call(lease.run_id,profile.escalation_step)]
        if tier not in self.manifest_routes:raise AccessDenied()
        return replace(profile,tier=tier,allowed_models=self.manifest_routes[tier])

    def _transport_for(self,profile):
        return self.transport.for_profile(session_key=profile.session_key,tier=profile.tier,
            allowed_models=profile.allowed_models,input_limit=profile.input_token_limit//2,
            route_model=profile.route_model)


def manifest_binders(service,rates,router):
    routes=service.manifest_routes
    binders={}
    for runtime,tier in RUNTIME_TIERS.items():
        if tier not in routes:continue
        step=2 if runtime=='pi_manifest_gemini' else 4 if runtime=='pi_manifest_gemini_argon' else None
        if step is not None and not all(name in routes for name in STEP_TIERS):
            raise ValueError('Manifest Gemini routes require every escalation tier.')
        # Reserve twice the physical context: standard 1h cache writes cost 2x.
        profile=ManifestProfile(model='auto',input_token_limit=2*INPUT_CEILING,
            output_token_limit=OUTPUT_CEILING,input_units_per_token=rates.input_units_per_token,
            output_units_per_token=rates.output_units_per_token,client_profile=PI_CLIENT_PROFILE,
            timeout_seconds=180,tier=None if tier=='default' else tier,
            allowed_models=routes[tier],escalation_step=step)
        binders[runtime]=_binder(service,profile,router if runtime=='pi_manifest_gemini' else None)
    if 'claude-code' in routes:
        profile=ManifestProfile(model='claude-sonnet-4-6',input_token_limit=2*INPUT_CEILING,
            output_token_limit=4096,input_units_per_token=rates.input_units_per_token,
            output_units_per_token=rates.output_units_per_token,client_profile='claude-2.1.272',
            timeout_seconds=180,tier='claude-code',allowed_models=routes['claude-code'])
        binders['claude']=_binder(service,profile,None)
    for selected in getattr(service,'catalog',()):
        profile=ManifestProfile(model='auto',input_token_limit=2*selected.context_window,
            output_token_limit=selected.max_output_tokens,
            input_units_per_token=selected.input_units_per_token,
            output_units_per_token=selected.output_units_per_token,client_profile=PI_CLIENT_PROFILE,
            timeout_seconds=180,allowed_models=(selected.id,),route_model=selected.id)
        binders[selected.runtime]=_binder(service,profile,None)
    return binders


def _binder(service,profile,router):
    def bind(run_id,prompt=None):
        selected=profile
        hint=None
        if router is not None and prompt:
            model,level,hint=router.start(prompt)
            step=step_of(model,level)
            if step is not None:
                tier=STEP_TIERS[step]
                selected=replace(profile,tier=tier,allowed_models=service.manifest_routes[tier],
                    escalation_step=step)
            if hint and service.escalation is not None:service.escalation.hold(run_id)
        service.bind_profile(run_id,selected)
        return hint
    return bind
