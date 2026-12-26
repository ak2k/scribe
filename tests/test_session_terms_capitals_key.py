"""The terms hook refuses a long run of capitals and digits, the shape of some keys."""

from __future__ import annotations

from scribe.session_terms import extract_terms


def test_a_long_run_of_capitals_and_digits_is_not_a_term() -> None:
    # Built at run time, so no key-shaped run is in the file.
    access_id = "ASIA" + "Q7" * 8
    # 16 characters, the shortest usual TOTP secret.
    totp = "JBSWY3DP" * 2
    text = (
        f"{access_id} {totp} aws_access_key_id:{access_id} {totp}@forge.example "
        f"keys/{totp}/run.py token:keys/{access_id} "
        # Kept: one short, no digit, no capital, short directories, an underscore.
        f"{totp[:15]} docs/CONTRIBUTINGGUIDE/a.md build/1234567890123456/b.py "
        "CI/K8S/S3/EC2/IAM/VPC SHA256SUMS MAX_KEYTERM_CHARS2 ISO8601TIMESTAMPS_UTC src/README"
    )

    assert extract_terms(text) == [
        totp[:15],
        "a.md",
        "docs/CONTRIBUTINGGUIDE/a.md",
        "b.py",
        "CI/K8S/S3/EC2/IAM/VPC",
        "SHA256SUMS",
        "MAX_KEYTERM_CHARS2",
        "ISO8601TIMESTAMPS_UTC",
        "src/README",
    ]
