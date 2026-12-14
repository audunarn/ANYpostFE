"""Release checks for GitHub Actions. Only the standard library is needed."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request

DIST = Path("dist")
PROJECT = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf8"))["project"]
VERSION = PROJECT["version"]
TAG = "v" + VERSION
WHEEL = f"anypostfe-{VERSION}-py3-none-any.whl"
SDIST = f"anypostfe-{VERSION}.tar.gz"
HOSTS = {"testpypi": "test.pypi.org", "pypi": "pypi.org"}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def output(key, value):
    with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
        print(f"{key}={value}", file=stream)


def identity():
    env = os.environ
    require(PROJECT["name"] == "ANYpostFE" and PROJECT["license"] == "MPL-2.0",
            "unexpected project or license")
    require(env["GITHUB_REPOSITORY"] == "audunarn/ANYpostFE", "wrong repository")
    require(env["GITHUB_REF"] == "refs/tags/" + TAG, f"select tag {TAG}")
    sha = env["GITHUB_SHA"]
    for ref in ("HEAD", "refs/tags/" + TAG + "^{commit}"):
        require(subprocess.check_output(["git", "rev-parse", ref], text=True).strip() == sha,
                "checkout/tag mismatch")
    subprocess.run(["git", "merge-base", "--is-ancestor", sha, "origin/main"], check=True)
    if env["GITHUB_EVENT_NAME"] == "release":
        release = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text())["release"]
        require(release["tag_name"] == TAG and not release["draft"] and not release["prerelease"],
                "expected published stable release")


def stage():
    repo = os.environ["GITHUB_REPOSITORY"]
    sha = os.environ["GITHUB_SHA"]
    repo_id = int(os.environ["GITHUB_REPOSITORY_ID"])

    def api(path):
        return json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/actions/{path}"]))

    runs = api(f"workflows/publish.yml/runs?event=workflow_dispatch&status=success&head_sha={sha}&per_page=100")
    for run in runs["workflow_runs"]:
        if (run["head_sha"] == sha and run["head_branch"] == TAG
                and run["event"] == "workflow_dispatch" and run["conclusion"] == "success"
                and run["repository"]["id"] == repo_id
                and (run.get("head_repository") or {}).get("id") == repo_id
                and run["path"].split("@")[0] == ".github/workflows/publish.yml"):
            jobs = api(f"runs/{run['id']}/jobs")["jobs"]
            if any(j["name"] == "Verify testpypi installation" and j["conclusion"] == "success"
                   for j in jobs):
                output("run_id", run["id"])
                return
    raise SystemExit("no successful TestPyPI installation for this tag and SHA")


def digests():
    require({p.name for p in DIST.iterdir()} == {WHEEL, SDIST}, "unexpected distributions")
    return {name: hashlib.sha256((DIST / name).read_bytes()).hexdigest() for name in (WHEEL, SDIST)}


def remote(host):
    try:
        with urllib.request.urlopen(f"https://{host}/pypi/anypostfe/{VERSION}/json", timeout=15) as response:
            files = json.load(response)["urls"]
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {}
        raise
    require(all(not f["yanked"] for f in files), "yanked files")
    return {f["filename"]: f["digests"]["sha256"] for f in files}


def compare(index, wait):
    local = digests()
    for attempt in range(24 if wait else 1):
        published = remote(HOSTS[index])
        require(published.items() <= local.items(), "unexpected index file or conflicting SHA-256")
        missing = local.keys() - published.keys()
        if not wait:
            Path("upload").mkdir()
            for name in missing:
                shutil.copyfile(DIST / name, Path("upload") / name)
            output("missing", len(missing))
            return
        if not missing:
            print(index, local)
            Path("wheel.txt").write_text(f"ANYpostFE=={VERSION} --hash=sha256:{local[WHEEL]}\n")
            return
        time.sleep(5)
    raise SystemExit(f"{index} missing {missing}")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "identity":
        identity()
    elif command == "stage":
        stage()
    elif command == "plan":
        if sys.argv[2] == "pypi":
            compare("testpypi", True)
        compare(sys.argv[2], False)
    elif command == "verify":
        compare(sys.argv[2], True)
    else:
        raise SystemExit("unknown command")
