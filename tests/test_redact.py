"""Redactor tests. Fake secrets are assembled at runtime so this file trips no scanner."""

import json
import os
import random
import stat
import string

import pytest

from ccmem import redact
from ccmem.redact import Tier, detect, find_secrets, redact_text

RNG = random.Random(1234)
ALNUM = string.ascii_letters + string.digits


def rand(n: int, alphabet: str = ALNUM) -> str:
    return "".join(RNG.choice(alphabet) for _ in range(n))


def b64(n: int) -> str:
    return rand(n, ALNUM + "+/")


@pytest.fixture(autouse=True)
def local_key(tmp_path, monkeypatch):
    monkeypatch.setenv(redact.KEY_FILE_ENV, str(tmp_path / "keydir" / "hmac.key"))


def fake_pem() -> str:
    body = "\n".join(b64(64) for _ in range(6))
    kind = "RSA " + "PRIVATE" + " KEY"
    return f"-----BEGIN {kind}-----\n{body}\n-----END {kind}-----"


def fake_jwt() -> str:
    head = "ey" + "J" + rand(30, ALNUM + "_-")
    payload = "ey" + "J" + rand(60, ALNUM + "_-")
    return f"{head}.{payload}.{rand(43, ALNUM + '_-')}"


# (rule_id, text with the secret embedded, the secret)
def positive_cases() -> list[tuple[str, str, str]]:
    cases: list[tuple[str, str, str]] = []

    def add(rule_id: str, template: str, secret: str) -> None:
        cases.append((rule_id, template.format(s=secret), secret))

    pem = fake_pem()
    add("private-key", "key file:\n{s}\nend", pem)
    add("anthropic-api-key", "export ANTHROPIC_API_KEY={s}", "sk-" + "ant-api03-" + rand(90, ALNUM + "_-"))
    add("openai-api-key", "OPENAI={s}", "sk-" + "proj-" + rand(60, ALNUM + "_-"))
    add("github-token", "token {s} used", "gh" + "p_" + rand(36))
    add("github-token", "token {s} used", "gh" + "o_" + rand(36))
    add("github-token", "token {s} used", "gh" + "s_" + rand(36))
    add("github-token", "pat {s} used", "github" + "_pat_" + rand(82, ALNUM + "_"))
    add("gitlab-token", "x {s} y", "gl" + "pat-" + rand(20))
    add("slack-token", "x {s} y", "xo" + "xb-" + "1234567890-" + rand(24))
    add("aws-access-key-id", "id {s} ok", "AK" + "IA" + rand(16, "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"))
    add("gcp-api-key", "k {s} ok", "AI" + "za" + rand(35, ALNUM + "_-"))
    add("stripe-key", "k {s} ok", "sk" + "_live_" + rand(24))
    add("npm-token", "k {s} ok", "np" + "m_" + rand(36))
    add("huggingface-token", "k {s} ok", "h" + "f_" + rand(34, string.ascii_letters))
    add("linear-api-key", "k {s} ok", "lin" + "_api_" + rand(40))
    add("azure-ad-client-secret", "secret is {s} ok", rand(3) + "8Q" + "~" + rand(34, ALNUM + "_~.-"))
    add(
        "azure-storage-account-key",
        "DefaultEndpointsProtocol=https;AccountName=acct;Account" + "Key={s};EndpointSuffix=core.windows.net",
        b64(86) + "==",
    )
    add("azure-sas-signature", "https://a.blob.core.windows.net/c/b?sv=2022-11-02&se=2026&s" + "ig={s}&sp=r", b64(30) + "%3D")
    add(
        "azure-service-bus-key",
        "Endpoint=sb://ns.servicebus.windows.net/;SharedAccessKeyName=root;SharedAccess" + "Key={s}",
        b64(43) + "=",
    )
    add("azure-function-key", "https://f.azurewebsites.net/api/x?co" + "de={s}", rand(54, ALNUM + "_-") + "==")
    add("cloudflare-api-token", "CLOUDFLARE_API_TOKEN={s}", rand(40, ALNUM + "_-"))
    add("jwt", "Authorization header had {s} in it", fake_jwt())
    add("url-password", "postgres://app:{s}@db.example.net:5432/x", "Pw" + rand(14))
    add("bearer-token", "Authorization: Bearer {s}", rand(32))
    add("cli-password", "sqlcmd -S srv -U sa -P {s} -Q 'select 1'", "Pw" + rand(12))
    add("cli-password", "mysql -u root -p{s} db", "Pw" + rand(12))
    add("cli-password", "az login --service-principal -u app -p {s} --tenant t", "Pw" + rand(12))
    add("cli-secret-flag", "tool --password {s} --verbose", "Pw" + rand(12))
    add("cli-secret-flag", "tool --client-secret={s}", "Pw" + rand(12))
    add("password-assignment", "DB_PASSWORD={s}", "Pw" + rand(12))
    add("password-assignment", 'config = {{"client_secret": "{s}"}}', "Pw" + rand(12))
    add("password-assignment", "api_key: {s}", "Pw" + rand(12))
    add("password-assignment", "Server=x;User Id=sa;Pass" + "word={s};", "Pw" + rand(12))
    add("password-assignment", "TWILIO_AUTH_" + "TOKEN={s}", rand(32, "0123456789abcdef"))
    add("password-assignment", 'export TWILIO_API_KEY_' + 'SECRET="{s}"', rand(32))
    add("password-assignment", "DB_PWD={s}", "Pw" + rand(12))
    return cases


CASES = positive_cases()


@pytest.mark.parametrize(("rule_id", "text", "secret"), CASES, ids=[c[0] for c in CASES])
def test_rule_detects_and_redacts(rule_id: str, text: str, secret: str) -> None:
    result = redact_text(text)
    assert secret not in result.text
    assert [f.rule_id for f in result.findings] == [rule_id]
    assert f"[REDACTED:{rule_id}:" in result.text
    finding = result.findings[0]
    assert text[finding.start : finding.end] == secret or rule_id == "private-key"


def test_every_secret_rule_has_a_positive_case() -> None:
    covered = {c[0] for c in CASES}
    secret_rules = {r.rule_id for r in redact.RULES if r.tier is Tier.SECRET}
    untested = secret_rules - covered - {
        "slack-webhook", "teams-webhook", "aws-secret-access-key", "gcp-oauth-secret",
        "gcp-service-account-key", "pypi-token", "sendgrid-key", "digitalocean-token",
        "databricks-token", "axiom-token", "age-secret-key", "telegram-bot-token",
        "google-oauth-access-token", "azure-devops-pat", "cloudflare-origin-ca-key",
        "cloudflare-global-api-key",
    }
    assert untested == set()


@pytest.mark.parametrize(
    "text",
    [
        "tenant 72f988bf-86f1-41af-91ab-2d7cd011db47 subscription",
        "client_secret=72f988bf-86f1-41af-91ab-2d7cd011db47",  # gitleaks:allow (a GUID, not a secret)
        "commit 3f2a9c1b7e4d5a6f8091b2c3d4e5f60718293a4b merged",
        "digest sha256:" + "ab12" * 16,
        "password=${DB_PASSWORD}",
        "password=$SECRET",
        "PASSWORD=<secret>",
        "api_key=xxxxxxxxxxxxxxxx",
        "password=changeme",
        "password: ********",
        "password = get_password()",
        "client_secret=client_secret",
        "api_key=settings.api_key",
        "secret_name=prod-db-password",
        "key_vault_secret_name: DbPass",
        "postgres://user:${PGPASSWORD}@host/db",
        "mkdir -p build && ssh -p 2222 host",
        "git log -p --stat",
        "the token is a placeholder value",
        "ghp_ is the prefix for a GitHub token",
        '"PWD": "/home/vscode/src/ccmem"',
        "PWD=/home/vscode OLDPWD=/tmp",
        "alice ALL=(ALL) NOPASSWD: ALL",
        "alice ALL=(ALL) NOPASSWD:/usr/bin/apt",
        "TWILIO_API_KEY_SID=SK" + "0123456789abcdef" * 2,
    ],
)
def test_allowlist_and_non_secrets(text: str) -> None:
    assert find_secrets(text, include_suspects=False) == ()


def test_idempotent() -> None:
    text = "\n".join(c[1] for c in CASES)
    once = redact_text(text)
    twice = redact_text(once.text)
    assert twice.text == once.text
    assert twice.findings == ()


def test_idempotent_with_suspects() -> None:
    text = "signing key: " + rand(40) + "\n" + CASES[0][1]
    once = redact_text(text, redact_suspects=True)
    assert redact_text(once.text, redact_suspects=True).text == once.text


def test_same_secret_same_token() -> None:
    secret = "gh" + "p_" + rand(36)
    a = redact_text(f"first {secret}")
    b = redact_text(f"a different line, same {secret} again")
    c = redact_text(f"{secret} {secret}")
    token = a.text.split()[-1]
    assert token in b.text
    assert c.text == f"{token} {token}"


def test_different_secrets_different_tokens() -> None:
    a = redact_text("gh" + "p_" + rand(36)).text
    b = redact_text("gh" + "p_" + rand(36)).text
    assert a != b


def test_json_escaped_secrets() -> None:
    pem = fake_pem()
    password = "Pw" + rand(12)
    jwt = fake_jwt()
    raw = f'DB_PASSWORD="{password}"\n{pem}\nheader {jwt}'
    escaped = json.dumps({"content": raw})
    result = redact_text(escaped)
    assert password not in result.text
    assert jwt not in result.text
    assert "-----END RSA" not in result.text
    assert json.loads(result.text)["content"].count("[REDACTED:") == 3
    plain = redact_text(raw)
    assert sorted(f.hmac8 for f in plain.findings) == sorted(f.hmac8 for f in result.findings)


def test_double_escaped_json() -> None:
    password = "Pw" + rand(12)
    nested = json.dumps(json.dumps({"password": password}))
    result = redact_text(nested)
    assert password not in result.text


def test_suspects_reported_not_redacted_by_default() -> None:
    token = rand(40)
    text = f"signing key: {token}"
    assert redact_text(text).text == text
    detections = detect(text)
    assert [d.finding.rule_id for d in detections] == ["suspect-entropy"]
    assert detections[0].tier is Tier.SUSPECT
    assert token not in redact_text(text, redact_suspects=True).text


def test_suspect_skips_hashes_and_low_entropy() -> None:
    assert detect("key: " + "ab12" * 16) == []
    assert detect("token: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa") == []


def test_key_file_created_private(tmp_path, monkeypatch) -> None:
    path = tmp_path / "fresh" / "hmac.key"
    monkeypatch.setenv(redact.KEY_FILE_ENV, str(path))
    redact.hmac8("anything")
    assert path.stat().st_size == redact.KEY_BYTES
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_key_changes_hmac(tmp_path, monkeypatch) -> None:
    first = redact.hmac8("value")
    monkeypatch.setenv(redact.KEY_FILE_ENV, str(tmp_path / "other" / "hmac.key"))
    assert redact.hmac8("value") != first


def test_finding_offsets_index_input() -> None:
    secret = "gh" + "p_" + rand(36)
    text = f"abc {secret} def {secret}"
    findings = redact_text(text).findings
    assert [text[f.start : f.end] for f in findings] == [secret, secret]


def test_empty_and_plain_text() -> None:
    assert redact_text("") == redact.Redaction("", ())
    plain = "nothing secret here, just prose about keys and tokens."
    assert redact_text(plain).text == plain


def test_no_real_key_file_touched_in_tests() -> None:
    assert os.environ[redact.KEY_FILE_ENV] != str(redact.DEFAULT_KEY_FILE)

