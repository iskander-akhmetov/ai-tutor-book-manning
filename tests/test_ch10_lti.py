import time
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("fastapi")
jwt = pytest.importorskip("jwt")
rsa = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.rsa")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient as FastAPITestClient  # noqa: E402

from aitutor.serve.lti import (  # noqa: E402
    AGS_ENDPOINT,
    LTI,
    MEMBERSHIP,
    LtiError,
    Platform,
    create_lti_router,
    is_teacher,
    pseudonym,
    score_payload,
    scores_url,
    to_launch,
    validate_id_token,
)

ISS = "https://moodle.school.example"
CLIENT_ID = "tutor-client-1"
SECRET = b"test-secret"
PLATFORM = Platform(issuer=ISS, client_id=CLIENT_ID, auth_url=f"{ISS}/mod/lti/auth.php",
                    jwks_url=f"{ISS}/mod/lti/certs.php", deployment_ids=frozenset({"1"}))


@pytest.fixture(scope="module")
def keys():
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private, private.public_key()


def make_token(private, nonce="n-1", **overrides):
    now = int(time.time())
    claims = {
        "iss": ISS, "aud": CLIENT_ID, "sub": "42", "iat": now, "exp": now + 300, "nonce": nonce,
        LTI + "message_type": "LtiResourceLinkRequest",
        LTI + "version": "1.3.0",
        LTI + "deployment_id": "1",
        LTI + "target_link_uri": "https://tutor.example/lti/launch",
        LTI + "resource_link": {"id": "rl-7"},
        LTI + "context": {"id": "hist-101", "title": "Roman History"},
        LTI + "roles": [MEMBERSHIP + "Learner"],
        AGS_ENDPOINT: {"lineitem": f"{ISS}/mod/lti/services.php/2/lineitems/9/lineitem?type_id=1"},
    }
    claims.update(overrides)
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, private, algorithm="RS256")


def test_valid_launch_is_reduced_to_pseudonym_role_and_context(keys):
    private, public = keys
    claims = validate_id_token(make_token(private), PLATFORM, public, "n-1")
    launch = to_launch(claims, SECRET)
    assert launch.learner_key == pseudonym(ISS, "42", SECRET)
    assert "42" not in launch.learner_key and len(launch.learner_key) == 32
    assert not launch.is_teacher
    assert (launch.context_id, launch.resource_link_id, launch.deployment_id) == ("hist-101", "rl-7", "1")


@pytest.mark.parametrize("overrides, nonce", [
    ({"aud": "someone-else"}, "n-1"),
    ({"iss": "https://evil.example"}, "n-1"),
    ({"exp": int(time.time()) - 3600}, "n-1"),
    ({}, "other-nonce"),
    ({LTI + "deployment_id": "99"}, "n-1"),
    ({LTI + "version": "1.1"}, "n-1"),
    ({LTI + "message_type": "LtiDeepLinkingRequest"}, "n-1"),
    ({LTI + "resource_link": None}, "n-1"),
    ({"sub": None}, "n-1"),
    ({"aud": [CLIENT_ID, "other"]}, "n-1"),
])
def test_invalid_launches_are_rejected(keys, overrides, nonce):
    private, public = keys
    with pytest.raises(LtiError):
        validate_id_token(make_token(private, **overrides), PLATFORM, public, nonce)


def test_token_signed_by_another_key_is_rejected(keys):
    _, public = keys
    stranger = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with pytest.raises(LtiError):
        validate_id_token(make_token(stranger), PLATFORM, public, "n-1")


def test_role_mapping():
    assert is_teacher([MEMBERSHIP + "Instructor"])
    assert is_teacher([MEMBERSHIP + "Learner", MEMBERSHIP + "Administrator"])
    assert not is_teacher([MEMBERSHIP + "Learner", MEMBERSHIP + "Mentor"])
    assert not is_teacher([])


def test_pseudonym_depends_on_secret():
    assert pseudonym(ISS, "42", b"a") != pseudonym(ISS, "42", b"b")


def test_scores_url_keeps_query():
    assert scores_url("https://lms/x/lineitems/9/lineitem?type_id=1") == "https://lms/x/lineitems/9/lineitem/scores?type_id=1"
    assert scores_url("https://lms/x/lineitems/9/") == "https://lms/x/lineitems/9/scores"


def test_score_payload_marks_unreviewed_grades_pending_manual(keys):
    private, public = keys
    launch = to_launch(validate_id_token(make_token(private), PLATFORM, public, "n-1"), SECRET)
    when = datetime(2026, 10, 4, 12, 0, tzinfo=timezone.utc)
    body = score_payload(launch, 3, 4, reviewed=False, now=when)
    assert body == {"userId": "42", "scoreGiven": 3, "scoreMaximum": 4, "activityProgress": "Completed",
                    "gradingProgress": "PendingManual", "timestamp": "2026-10-04T12:00:00.000+00:00"}
    assert score_payload(launch, 3, 4, reviewed=True, comment="ok")["gradingProgress"] == "FullyGraded"


def _client(public):
    app = FastAPI()
    app.include_router(create_lti_router({ISS: PLATFORM}, redirect_uri="https://tutor.example/lti/launch",
                                         secret=SECRET, key_resolver=lambda p, t: public))
    return FastAPITestClient(app, base_url="https://testserver")


def test_login_redirects_with_oidc_parameters(keys):
    client = _client(keys[1])
    r = client.post("/lti/login", data={"iss": ISS, "login_hint": "42", "lti_message_hint": "m",
                                        "target_link_uri": "https://tutor.example/lti/launch"},
                    follow_redirects=False)
    assert r.status_code == 302
    url = urlsplit(r.headers["location"])
    q = {k: v[0] for k, v in parse_qs(url.query).items()}
    assert f"{url.scheme}://{url.netloc}{url.path}" == PLATFORM.auth_url
    assert q["scope"] == "openid" and q["response_type"] == "id_token"
    assert q["response_mode"] == "form_post" and q["prompt"] == "none"
    assert q["client_id"] == CLIENT_ID and q["login_hint"] == "42" and q["lti_message_hint"] == "m"
    assert q["state"] and q["nonce"]


def test_login_rejects_unknown_issuer(keys):
    r = _client(keys[1]).get("/lti/login", params={"iss": "https://x", "login_hint": "1",
                                                   "target_link_uri": "https://t"})
    assert r.status_code == 400


def test_full_launch_round_trip_and_replay(keys):
    private, public = keys
    client = _client(public)
    r = client.get("/lti/login", params={"iss": ISS, "login_hint": "42",
                                         "target_link_uri": "https://tutor.example/lti/launch"},
                   follow_redirects=False)
    q = {k: v[0] for k, v in parse_qs(urlsplit(r.headers["location"]).query).items()}
    token = make_token(private, nonce=q["nonce"], **{LTI + "roles": [MEMBERSHIP + "Instructor"]})
    ok = client.post("/lti/launch", data={"id_token": token, "state": q["state"]})
    assert ok.status_code == 200
    assert ok.json() == {"learner_key": pseudonym(ISS, "42", SECRET), "role": "teacher",
                         "context_id": "hist-101", "resource_link_id": "rl-7"}
    replay = client.post("/lti/launch", data={"id_token": token, "state": q["state"]})
    assert replay.status_code == 401


def test_launch_without_state_cookie_is_rejected(keys):
    private, public = keys
    client = _client(public)
    r = client.get("/lti/login", params={"iss": ISS, "login_hint": "42", "target_link_uri": "https://t"},
                   follow_redirects=False)
    q = {k: v[0] for k, v in parse_qs(urlsplit(r.headers["location"]).query).items()}
    client.cookies.clear()
    bad = client.post("/lti/launch", data={"id_token": make_token(private, nonce=q["nonce"]), "state": q["state"]})
    assert bad.status_code == 401
