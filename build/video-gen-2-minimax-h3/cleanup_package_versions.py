#!/usr/bin/env python3
"""Delete only the selected profile's temporary MiniMax H3 package versions.

Every delete uses ``github.token`` through ``gh api`` with the user-namespace
package endpoint ``/users/slaid099/packages/container/video-gen-2/versions``.
The token is never GHCR_PAT, versions are listed with pagination, and a version
is deleted only when its complete tag list is exactly one of the selected
profile's temporary tags. The profile's final version and the preserved
``ltx-2.5`` version are never deleted, and neither is the package itself. The
operation is idempotent.

The temporary and final tag sets come from ``h3_profile.py`` (default
``full``). Cleanup of one profile neither counts nor deletes the other
profile's tags: Full keeps deleting its seven temporary tags, while Lite can
only satisfy its own six-tag contract and leaves every Full tag alone.

The build job runs with ``--require-final`` once the profile's final tag has
been verified. The ``cleanup_only`` dispatch deliberately omits that flag so it
can also remove leftovers from a build that failed before publishing the final
tag. ``--only-tag`` deletes one temporary version (the candidate tag) before
the final tag is promoted, while every other temporary tag is still in use.
``--check`` deletes nothing: the build job runs it first to prove that
``github.token`` can read the package at all.
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional

import h3_profile

OWNER = "slaid099"
PACKAGE = "video-gen-2"
# Backward-compatible Full aliases; every function uses the selected profile.
FINAL_TAG = h3_profile.PROFILES["full"].final_tag
PRESERVED_TAG = "ltx-2.5"
TEMP_TAGS = h3_profile.PROFILES["full"].temp_tags
PAGE_SIZE = 100
MAX_PAGES = 100
SETTINGS_URL = (
    "https://github.com/users/slaid099/packages/container/video-gen-2/settings"
)
VERSIONS_PATH = f"/users/{OWNER}/packages/container/{PACKAGE}/versions"


class CleanupError(RuntimeError):
    """A guard or an API failure that must stop cleanup before any delete."""


def contract(profile=None):
    """Return the selected profile contract, defaulting to full."""
    if isinstance(profile, h3_profile.Profile):
        return profile
    try:
        return h3_profile.resolve_profile(profile, require_marker=False)
    except h3_profile.ProfileError as exc:
        raise CleanupError(str(exc)) from exc


@dataclass(frozen=True)
class PackageState:
    """Identity of the versions that cleanup must never touch."""

    final_id: Optional[str]
    final_name: Optional[str]
    preserved_id: str
    preserved_name: str


def gh_bin():
    """Return the gh executable, overridable for tests."""
    return os.environ.get("GH_BIN", "gh")


def api_call(method, path):
    """Call gh api with github.token only and return its stdout."""
    token = os.environ.get("GH_TOKEN")
    if not token:
        raise CleanupError(
            "GH_TOKEN must be set to ${{ github.token }}; no package version "
            "was deleted"
        )
    if os.environ.get("GHCR_PAT") == token:
        raise CleanupError(
            "GH_TOKEN equals GHCR_PAT; package deletion requires github.token. "
            "No package version was deleted."
        )
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GHCR_PAT", "GITHUB_TOKEN"}
    }
    environment["GH_TOKEN"] = token
    command = [gh_bin(), "api"]
    if method != "GET":
        command.extend(["-X", method])
    command.append(path)
    result = subprocess.run(
        command, capture_output=True, text=True, env=environment, check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        if "HTTP 403" in detail:
            raise CleanupError(
                f"github.token cannot access {PACKAGE} package versions "
                f"(HTTP 403). Repository slaid099/image-mirror needs Admin "
                f"under the package's Manage Actions access: {SETTINGS_URL}. "
                "No package version was deleted."
            )
        if "HTTP 404" in detail:
            raise CleanupError(
                f"github.token cannot see {PACKAGE} package versions "
                f"(HTTP 404). Verify the package and its Manage Actions "
                f"access: {SETTINGS_URL}. No package version was deleted."
            )
        raise CleanupError(f"gh api {method} {path} failed: {detail}")
    return result.stdout


def tags_of(version):
    """Return a version's complete tag list in stable order."""
    metadata = version.get("metadata") or {}
    container = metadata.get("container") or {}
    return sorted(container.get("tags") or [])


def ids_with_tag(versions, tag):
    """Return every version id that carries one tag."""
    return [
        str(version["id"]) for version in versions if tag in tags_of(version)
    ]


def version_by_id(versions, version_id):
    """Return one version by id or None."""
    for version in versions:
        if str(version["id"]) == version_id:
            return version
    return None


def load_versions():
    """Load every package version with pagination and fail closed on a page."""
    versions = []
    for page in range(1, MAX_PAGES + 1):
        output = api_call(
            "GET", f"{VERSIONS_PATH}?per_page={PAGE_SIZE}&page={page}",
        )
        try:
            page_items = json.loads(output)
        except json.JSONDecodeError as exc:
            raise CleanupError(
                f"unexpected package version response (page {page}): {exc}"
            ) from exc
        if not isinstance(page_items, list):
            raise CleanupError(
                f"unexpected package version response (page {page})"
            )
        versions.extend(page_items)
        if len(page_items) < PAGE_SIZE:
            break
    else:
        raise CleanupError(
            f"package version pagination did not end after {MAX_PAGES} pages"
        )
    ids = [str(version.get("id")) for version in versions]
    if len(ids) != len(set(ids)):
        raise CleanupError("package version ids repeat between pages")
    return versions


def preconditions(versions, require_final, selected=None):
    """Check the versions cleanup must preserve and return their identity.

    ``ltx-2.5`` must exist exactly once and ``latest`` must be absent in both
    modes. The selected profile's final tag must exist exactly once in build
    mode; the cleanup-only dispatch allows it to be absent so a failed first
    build can still drop its temporary versions, but a present final tag is
    always held to the exact one-tag contract. The other profile's final tag is
    not inspected or touched.
    """
    selected = contract(selected)
    final_tag = selected.final_tag
    final_ids = ids_with_tag(versions, final_tag)
    if len(final_ids) > 1:
        raise CleanupError(
            f"expected at most one package version carrying {final_tag}, "
            f"found {len(final_ids)}; refusing cleanup"
        )
    if require_final and not final_ids:
        raise CleanupError(
            f"expected exactly one package version carrying {final_tag}, "
            "found 0; refusing cleanup"
        )
    final_id = final_ids[0] if final_ids else None
    final_name = None
    if final_id is not None:
        final = version_by_id(versions, final_id)
        if tags_of(final) != [final_tag]:
            raise CleanupError(
                f"package version {final_id} carries {tags_of(final)}, "
                f"expected exactly [{final_tag}]; refusing cleanup"
            )
        final_name = str(final.get("name"))

    preserved_ids = ids_with_tag(versions, PRESERVED_TAG)
    if len(preserved_ids) != 1:
        raise CleanupError(
            f"expected exactly one package version carrying {PRESERVED_TAG}, "
            f"found {len(preserved_ids)}; refusing cleanup"
        )
    preserved = version_by_id(versions, preserved_ids[0])
    if final_id is not None and final_id == preserved_ids[0]:
        raise CleanupError(
            f"{final_tag} and {PRESERVED_TAG} point at the same package "
            "version; refusing cleanup"
        )
    if ids_with_tag(versions, "latest"):
        raise CleanupError(
            f"{PACKAGE}:latest must stay absent; refusing cleanup"
        )
    return PackageState(
        final_id=final_id,
        final_name=final_name,
        preserved_id=preserved_ids[0],
        preserved_name=str(preserved.get("name")),
    )


def delete_exact_tag_version(tag, state, versions, selected=None):
    """Delete one version whose complete tag list is exactly one temp tag."""
    selected = contract(selected)
    if tag not in selected.temp_tags:
        raise CleanupError(
            f"refusing to delete {tag}: not one of "
            f"{list(selected.temp_tags)} for the {selected.name} profile"
        )
    ids = ids_with_tag(versions, tag)
    if not ids:
        print(f"Already absent: {tag}", flush=True)
        return False
    if len(ids) != 1:
        raise CleanupError(
            f"refusing to delete: {len(ids)} package versions carry {tag}"
        )
    version_id = ids[0]
    protected = {state.preserved_id}
    if state.final_id is not None:
        protected.add(state.final_id)
    if version_id in protected:
        raise CleanupError(
            f"refusing to delete package version {version_id}: it is the "
            f"{selected.final_tag} or {PRESERVED_TAG} version"
        )
    snapshot = version_by_id(versions, version_id)
    if snapshot is None:
        raise CleanupError(
            f"refusing to delete package version {version_id}: it is missing "
            "from the loaded version list"
        )
    if tags_of(snapshot) != [tag]:
        raise CleanupError(
            f"refusing to delete package version {version_id}: complete tag "
            f"list is {tags_of(snapshot)}, expected exactly [{tag}]"
        )
    fresh = load_versions()
    current = version_by_id(fresh, version_id)
    if current is None:
        raise CleanupError(
            f"package version {version_id} disappeared before deletion"
        )
    if tags_of(current) != [tag]:
        raise CleanupError(
            f"refusing to delete package version {version_id}: complete tag "
            f"list is {tags_of(current)}, expected exactly [{tag}]"
        )
    if len(ids_with_tag(fresh, tag)) != 1:
        raise CleanupError(
            f"refusing to delete: {tag} moved to another package version"
        )
    for protected_tag, protected_id in (
        (selected.final_tag, state.final_id),
        (PRESERVED_TAG, state.preserved_id),
    ):
        if protected_id is None:
            continue
        if protected_id == version_id:
            raise CleanupError(
                f"refusing to delete package version {version_id}: it is the "
                f"{protected_tag} version"
            )
    api_call("DELETE", f"{VERSIONS_PATH}/{version_id}")
    print(
        f"Deleted package version {version_id} carrying only {tag}", flush=True
    )
    return True


def assert_final_state(versions, state, allowed_temp=(), selected=None):
    """Prove the selected profile's temporary tags are gone and the rest is intact.

    ``allowed_temp`` names temporary tags that this call is not responsible for
    deleting yet; ``--only-tag`` removes the candidate before promotion while
    the weight-group tags are still needed.
    """
    selected = contract(selected)
    problems = []
    for tag in selected.temp_tags:
        if tag in allowed_temp:
            continue
        remaining = ids_with_tag(versions, tag)
        if remaining:
            problems.append(f"{tag} still present on {remaining}")
    final_tag = selected.final_tag
    final_ids = ids_with_tag(versions, final_tag)
    if state.final_id is None:
        if final_ids:
            problems.append(
                f"{final_tag} appeared during cleanup on {final_ids}"
            )
    elif final_ids != [state.final_id]:
        problems.append(
            f"{final_tag} is {final_ids}, expected [{state.final_id}]"
        )
    else:
        final = version_by_id(versions, state.final_id)
        if tags_of(final) != [final_tag]:
            problems.append(f"{final_tag} version has tags {tags_of(final)}")
        if str(final.get("name")) != state.final_name:
            problems.append(
                f"{final_tag} digest changed from {state.final_name} to "
                f"{final.get('name')}"
            )
    preserved_ids = ids_with_tag(versions, PRESERVED_TAG)
    if preserved_ids != [state.preserved_id]:
        problems.append(
            f"{PRESERVED_TAG} is {preserved_ids}, "
            f"expected [{state.preserved_id}]"
        )
    else:
        preserved = version_by_id(versions, state.preserved_id)
        if str(preserved.get("name")) != state.preserved_name:
            problems.append(
                f"{PRESERVED_TAG} digest changed from {state.preserved_name} "
                f"to {preserved.get('name')}"
            )
    if ids_with_tag(versions, "latest"):
        problems.append(f"{PACKAGE}:latest must stay absent")
    if problems:
        raise CleanupError(
            "final package state is wrong: " + "; ".join(problems)
        )


def check_access(selected=None):
    """Prove github.token can read the versions, without deleting anything.

    The build job runs this before spending an hour on downloads: a token that
    cannot see the package would otherwise only fail in the promote job, after
    the whole image has been built and verified.
    """
    selected = contract(selected)
    versions = load_versions()
    state = preconditions(versions, require_final=False, selected=selected)
    present = [
        tag for tag in selected.temp_tags if ids_with_tag(versions, tag)
    ]
    print(
        json.dumps(
            {
                "package": f"{OWNER}/{PACKAGE}",
                "profile": selected.name,
                "checked": True,
                "final_present": state.final_id is not None,
                "final_digest": state.final_name,
                "preserved_digest": state.preserved_name,
                "temporary_tags_present": present,
                "versions": len(versions),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return present


def assert_absent(selected=None):
    """Refuse to start when a selected-profile temporary version still exists.

    A tag is not a reliable existence signal on GHCR: after a promotion the
    deleted candidate tag keeps resolving for as long as its manifest is the
    live final manifest. The package versions API is authoritative here, so a
    ghost tag does not block a rebuild while a real leftover version does.
    Only the selected profile's temporary tags matter; the other profile can
    be published and untouched at the same time.
    """
    selected = contract(selected)
    versions = load_versions()
    problems = []
    present = [
        tag for tag in selected.temp_tags if ids_with_tag(versions, tag)
    ]
    if present:
        problems.append(
            f"temporary tags are still present: {present}; run the workflow "
            "with cleanup_only=true first"
        )
    if ids_with_tag(versions, "latest"):
        problems.append(f"{PACKAGE}:latest must stay absent")
    if problems:
        raise CleanupError("; ".join(problems))
    print(
        json.dumps(
            {
                "package": f"{OWNER}/{PACKAGE}",
                "profile": selected.name,
                "asserted_absent": True,
                "temporary_tags_present": [],
                "versions": len(versions),
            },
            sort_keys=True,
        ),
        flush=True,
    )


def cleanup(require_final=True, selected=None):
    """Run the guarded, idempotent cleanup and print a machine-readable summary."""
    selected = contract(selected)
    versions = load_versions()
    state = preconditions(
        versions, require_final=require_final, selected=selected
    )
    if state.final_id is None:
        print(
            f"{selected.final_tag} is absent; cleaning the {selected.name} "
            f"temporary versions only and preserving {PRESERVED_TAG} version "
            f"{state.preserved_id}",
            flush=True,
        )
    else:
        print(
            f"Preserving {selected.final_tag} version {state.final_id} and "
            f"{PRESERVED_TAG} version {state.preserved_id}",
            flush=True,
        )
    deleted = []
    for tag in selected.temp_tags:
        if delete_exact_tag_version(tag, state, versions, selected):
            deleted.append(tag)
        versions = load_versions()
    assert_final_state(versions, state, selected=selected)
    print(
        json.dumps(
            {
                "package": f"{OWNER}/{PACKAGE}",
                "profile": selected.name,
                "deleted": deleted,
                "final_present": state.final_id is not None,
                "final_version_id": state.final_id,
                "final_digest": state.final_name,
                "preserved_version_id": state.preserved_id,
                "preserved_digest": state.preserved_name,
                "verified": True,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return deleted


def cleanup_tag(tag, require_final=False, selected=None):
    """Delete one temporary version while the other tags stay in use.

    The candidate tag is removed before the final tag is promoted, so the final
    version owns exactly one tag and the merge helper can publish it. The
    weight-group tags must survive until the promotion has read them.
    """
    selected = contract(selected)
    if tag not in selected.temp_tags:
        raise CleanupError(
            f"refusing to delete {tag}: not one of "
            f"{list(selected.temp_tags)} for the {selected.name} profile"
        )
    versions = load_versions()
    state = preconditions(
        versions, require_final=require_final, selected=selected
    )
    deleted = []
    if delete_exact_tag_version(tag, state, versions, selected):
        deleted.append(tag)
    versions = load_versions()
    assert_final_state(
        versions, state,
        allowed_temp=[other for other in selected.temp_tags if other != tag],
        selected=selected,
    )
    print(
        json.dumps(
            {
                "package": f"{OWNER}/{PACKAGE}",
                "profile": selected.name,
                "deleted": deleted,
                "only_tag": tag,
                "final_present": state.final_id is not None,
                "final_version_id": state.final_id,
                "final_digest": state.final_name,
                "preserved_version_id": state.preserved_id,
                "preserved_digest": state.preserved_name,
                "verified": True,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return deleted


def main():
    """Fail closed with a readable error and a non-zero exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile", default=None,
        help="image profile whose tags are cleaned (default: full)",
    )
    parser.add_argument(
        "--require-final",
        action="store_true",
        help="require the verified final version of the selected profile",
    )
    parser.add_argument(
        "--only-tag",
        default=None,
        help="delete exactly one temporary version of the selected profile",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="only prove github.token can read the versions; delete nothing",
    )
    parser.add_argument(
        "--assert-absent",
        action="store_true",
        help="fail unless no version carries a selected-profile temporary tag "
             "and latest is absent; deletes nothing",
    )
    args = parser.parse_args()
    try:
        selected = contract(args.profile)
        if args.assert_absent:
            if args.only_tag or args.check:
                raise CleanupError(
                    "--assert-absent is exclusive with --check and --only-tag"
                )
            assert_absent(selected)
        elif args.check:
            if args.only_tag:
                raise CleanupError("--check and --only-tag are exclusive")
            check_access(selected)
        elif args.only_tag:
            cleanup_tag(args.only_tag, selected=selected)
        else:
            cleanup(require_final=args.require_final, selected=selected)
    except CleanupError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
