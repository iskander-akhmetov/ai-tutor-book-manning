"""LTI 1.3 launches: OIDC login initiation, id_token validation and role mapping.

A compact sketch of the tool side of an LTI 1.3 resource-link launch, following the
1EdTech LTI Core 1.3 and Security Framework 1.0 specifications. It validates the
platform's signed ``id_token`` against the platform's JWKS with PyJWT, maps LTI context
roles to the tutor's learner and teacher permissions, and replaces the platform user ID
with a keyed pseudonym before anything reaches the learner store or the logs.

Install with ``pip install -e ".[serve,lti]"``. Not implemented here: dynamic
registration, Deep Linking responses, and the OAuth 2.0 client-credentials grant that
Assignment and Grade Services require before :func:`score_payload` can be posted.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

import jwt
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse
from starlette.concurrency import run_in_threadpool

LTI = "https://purl.imsglobal.org/spec/lti/claim/"
AGS_ENDPOINT = "https://purl.imsglobal.org/spec/lti-ags/claim/endpoint"
MEMBERSHIP = "http://purl.imsglobal.org/vocab/lis/v2/membership#"
TEACHER_ROLES = frozenset(MEMBERSHIP + r for r in ("Instructor", "Administrator", "ContentDeveloper"))
STATE_COOKIE = "lti_state"


class LtiError(Exception):
    """A launch the tool must reject (HTTP 401)."""


@dataclass(frozen=True)
class Platform:
    """One registered platform (issuer), as exchanged during tool registration."""

    issuer: str
    client_id: str
    auth_url: str
    jwks_url: str
    deployment_ids: frozenset[str]


@dataclass(frozen=True)
class LtiLaunch:
    """What the tutor keeps from a launch: a pseudonym, a role and the course context."""

    learner_key: str
    is_teacher: bool
    deployment_id: str
    context_id: str | None
    resource_link_id: str
    user_id: str
    lineitem_url: str | None = None


def pseudonym(issuer: str, sub: str, secret: bytes) -> str:
    """Keyed hash of (iss, sub); unkeyed hashes of small integer user IDs are trivially reversed."""
    return hmac.new(secret, f"{issuer}|{sub}".encode(), hashlib.sha256).hexdigest()[:32]


def is_teacher(roles: list[str]) -> bool:
    """Instructor, Administrator or ContentDeveloper in the context; everyone else is a learner."""
    return any(r in TEACHER_ROLES for r in roles)


def validate_id_token(id_token: str, platform: Platform, key: Any, nonce: str,
                      *, leeway: int = 60) -> dict:
    """Check signature, iss, aud, exp, nonce and the LTI resource-link claims; return the claims."""
    try:
        claims = jwt.decode(
            id_token, key, algorithms=["RS256"], audience=platform.client_id,
            issuer=platform.issuer, leeway=leeway,
            options={"require": ["iss", "aud", "exp", "iat", "nonce", "sub"]})
    except jwt.PyJWTError as exc:
        raise LtiError(f"invalid id_token: {exc}") from exc
    audiences = claims["aud"] if isinstance(claims["aud"], list) else [claims["aud"]]
    if len(audiences) > 1 and claims.get("azp") != platform.client_id:
        raise LtiError("several audiences and azp is not this tool")
    if not hmac.compare_digest(str(claims["nonce"]), nonce):
        raise LtiError("nonce does not match the login request")
    if claims.get(LTI + "message_type") != "LtiResourceLinkRequest":
        raise LtiError("not a resource-link launch")
    if claims.get(LTI + "version") != "1.3.0":
        raise LtiError("unsupported LTI version")
    if claims.get(LTI + "deployment_id") not in platform.deployment_ids:
        raise LtiError("unknown deployment_id")
    if not (claims.get(LTI + "resource_link") or {}).get("id"):
        raise LtiError("resource_link.id is missing")
    return claims


def to_launch(claims: dict, secret: bytes) -> LtiLaunch:
    """Reduce validated claims to the fields the tutor needs; names and emails are dropped."""
    ags = claims.get(AGS_ENDPOINT) or {}
    return LtiLaunch(
        learner_key=pseudonym(claims["iss"], claims["sub"], secret),
        is_teacher=is_teacher(claims.get(LTI + "roles") or []),
        deployment_id=claims[LTI + "deployment_id"],
        context_id=(claims.get(LTI + "context") or {}).get("id"),
        resource_link_id=claims[LTI + "resource_link"]["id"],
        user_id=claims["sub"],
        lineitem_url=ags.get("lineitem"),
    )


def scores_url(lineitem: str) -> str:
    """AGS score endpoint: the line item URL with '/scores' appended to its path, query kept."""
    parts = urlsplit(lineitem)
    return urlunsplit(parts._replace(path=parts.path.rstrip("/") + "/scores"))


def score_payload(launch: LtiLaunch, score: float, maximum: float, *, reviewed: bool,
                  comment: str | None = None, now: datetime | None = None) -> dict:
    """AGS score body; unreviewed LLM grades go to the gradebook as PendingManual."""
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="milliseconds")
    body = {"userId": launch.user_id, "scoreGiven": score, "scoreMaximum": maximum,
            "activityProgress": "Completed",
            "gradingProgress": "FullyGraded" if reviewed else "PendingManual",
            "timestamp": stamp}
    if comment:
        body["comment"] = comment
    return body


async def _params(request: Request) -> dict[str, str]:
    raw = (await request.body()).decode() if request.method == "POST" else request.url.query
    return {k: v[0] for k, v in parse_qs(raw).items()}


def create_lti_router(platforms: dict[str, Platform], *, redirect_uri: str, secret: bytes,
                      key_resolver: Callable[[Platform, str], Any] | None = None,
                      on_launch: Callable[[LtiLaunch], Any] | None = None,
                      state_ttl: float = 600.0) -> APIRouter:
    """Routes ``/lti/login`` (third-party initiated login) and ``/lti/launch`` (id_token form post)."""
    router = APIRouter(prefix="/lti")
    pending: dict[str, tuple[str, str, float]] = {}
    jwks_clients: dict[str, jwt.PyJWKClient] = {}

    def resolve_key(platform: Platform, token: str) -> Any:
        if key_resolver is not None:
            return key_resolver(platform, token)
        client = jwks_clients.setdefault(platform.issuer, jwt.PyJWKClient(platform.jwks_url))
        return client.get_signing_key_from_jwt(token).key

    @router.api_route("/login", methods=["GET", "POST"])
    async def login(request: Request) -> RedirectResponse:
        p = await _params(request)
        platform = platforms.get(p.get("iss", ""))
        if platform is None or not p.get("login_hint") or not p.get("target_link_uri"):
            raise HTTPException(400, "Unknown issuer or missing login parameters")
        if p.get("client_id", platform.client_id) != platform.client_id:
            raise HTTPException(400, "Unknown client_id")
        state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
        pending[state] = (platform.issuer, nonce, time.monotonic() + state_ttl)
        query = {"scope": "openid", "response_type": "id_token", "response_mode": "form_post",
                 "prompt": "none", "client_id": platform.client_id, "redirect_uri": redirect_uri,
                 "login_hint": p["login_hint"], "state": state, "nonce": nonce}
        if "lti_message_hint" in p:
            query["lti_message_hint"] = p["lti_message_hint"]
        response = RedirectResponse(f"{platform.auth_url}?{urlencode(query)}", status_code=302)
        response.set_cookie(STATE_COOKIE, state, max_age=int(state_ttl), httponly=True,
                            secure=True, samesite="none")
        return response

    @router.post("/launch")
    async def launch(request: Request) -> Any:
        form = await _params(request)
        state = form.get("state", "")
        issuer, nonce, expires = pending.pop(state, ("", "", 0.0))
        cookie = request.cookies.get(STATE_COOKIE, "")
        fresh = bool(issuer) and time.monotonic() <= expires
        if not fresh or not hmac.compare_digest(cookie, state):
            raise HTTPException(401, "Unknown, expired or foreign state")
        platform, token = platforms[issuer], form.get("id_token", "")
        try:
            key = await run_in_threadpool(resolve_key, platform, token)
            claims = validate_id_token(token, platform, key, nonce)
        except (LtiError, jwt.PyJWTError) as exc:
            raise HTTPException(401, "Invalid LTI launch") from exc
        result = to_launch(claims, secret)
        if on_launch is not None:
            return on_launch(result)
        return {"learner_key": result.learner_key, "role": "teacher" if result.is_teacher else "learner",
                "context_id": result.context_id, "resource_link_id": result.resource_link_id}

    return router
