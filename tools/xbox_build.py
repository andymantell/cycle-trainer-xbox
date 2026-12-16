#!/usr/bin/env python3
r"""A local Xbox package (.msix) from a commit, on the Windows laptop: the
quick way round CI's ~40 minutes for an Xbox test (tools/xbox.py install).

    python tools/xbox_build.py <sha-or-ref> --version 0.1.800.156 [--lean] [--src DIR] [--out DIR]

--lean leaves the photo materials (~90% of the 560 MB) out of the package,
so it packages and installs in seconds; then send them into the game's
LocalState with `tools/xbox.py sync-assets <src>/game/assets/materials`,
which only sends the files that changed. For tests only: Andy's rides
want a full package (CI's, or a build without --lean).

Steps, each timed: fetch and check out <ref> in --src (one persistent
checkout, so the compile is incremental: its build-uwp stays), the photo
materials (tools/materials.py: only the layers whose inputs changed are
made, the rest come from ~/.cache/cycle-trainer-materials/built), the
version into the manifest, configure, compile + package + sign. Prints
MSIX=<path> at the end.

CMake: the one Visual Studio ships (3.30) can't configure WindowsStore
here (its SDK detection fails), so this uses CMake from PyPI in a venv
that lasts: ~\code\trailhead-tools\cmake-venv (XBOX_TOOLS to move it;
made on first use, or again if anything has deleted it). Not under %TEMP%:
a temp cleanup emptied the last one and broke the build.

Signing: the package must be signed by a certificate with subject
CN=CycleTrainerDev (the manifest's Publisher), as in CI. Its .pfx and
password come from XBOX_SIGN_PFX and XBOX_SIGN_PASSWORD (never in the repo).
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import time

CMAKE_VERSION = "4.5.1"
HERE = os.path.dirname(os.path.abspath(__file__))


def tools_dir():
    """Where the build's own tools and checkout live: XBOX_TOOLS, else
    ~/code/trailhead-tools (Andy's choice: under code, not AppData)."""
    return os.environ.get("XBOX_TOOLS") or os.path.join(os.path.expanduser("~"), "code", "trailhead-tools")


def cmake_exe():
    """CMake from PyPI in a lasting venv, (re)made if it's missing or broken."""
    venv = os.path.join(tools_dir(), "cmake-venv")
    exe = os.path.join(venv, "Scripts" if os.name == "nt" else "bin", "cmake.exe" if os.name == "nt" else "cmake")
    try:
        if os.path.exists(exe) and CMAKE_VERSION in subprocess.check_output([exe, "--version"], text=True):
            return exe
    except (OSError, subprocess.CalledProcessError):
        pass
    print(f"making the CMake {CMAKE_VERSION} venv in {venv}", flush=True)
    shutil.rmtree(venv, ignore_errors=True)
    subprocess.check_call([sys.executable, "-m", "venv", venv])
    py = os.path.join(venv, "Scripts" if os.name == "nt" else "bin", "python")
    subprocess.check_call([py, "-m", "pip", "install", "--quiet", f"cmake=={CMAKE_VERSION}"])
    return exe


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", help="the commit, branch or tag to build")
    ap.add_argument("--version", required=True, help="the package version, a.b.c.d, higher than what's installed")
    ap.add_argument("--src", default=os.path.join(tools_dir(), "build-src"), help="the persistent checkout to build in")
    ap.add_argument("--out", default=None, help="where the package goes (default: <src>/package-<version>)")
    ap.add_argument("--lean", action="store_true", help="no photo materials in the package (send them with xbox.py sync-assets)")
    ap.add_argument("--remote", default="https://github.com/andymantell/cycle-trainer-xbox.git")
    a = ap.parse_args()
    if not re.fullmatch(r"\d+\.\d+\.\d+\.\d+", a.version):
        sys.exit("--version is four numbers: 0.1.800.156")
    pfx, pw = os.environ.get("XBOX_SIGN_PFX"), os.environ.get("XBOX_SIGN_PASSWORD")
    if not pfx or not pw:
        sys.exit("set XBOX_SIGN_PFX (the CN=CycleTrainerDev .pfx) and XBOX_SIGN_PASSWORD")
    t0 = time.time()

    def mark(what):
        print(f"[{time.time() - t0:.0f}s] {what}", flush=True)

    cm = cmake_exe()
    mark(f"cmake {cm}")
    src = a.src
    if not os.path.isdir(os.path.join(src, ".git")):
        subprocess.check_call(["git", "clone", "-q", a.remote, src])
    git = ["git", "-C", src]
    subprocess.check_call(git + ["fetch", "-q", "origin", "+refs/heads/*:refs/remotes/origin/*", "+refs/pull/*/head:refs/remotes/pr/*"])
    subprocess.check_call(git + ["checkout", "-q", "-f", a.ref])
    subprocess.check_call(git + ["clean", "-fdq", "-e", "game/assets/materials", "-e", "build-uwp", "-e", "package-*"])
    sha = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    mark(f"checked out {sha}")

    subprocess.check_call([sys.executable, os.path.join(src, "tools", "materials.py"), "--out",
                           os.path.join(src, "game", "assets", "materials"), "--size", "2048"])
    mark("materials")

    manifest = os.path.join(src, "game", "uwp", "Package.appxmanifest")
    text = open(manifest, encoding="utf-8").read()
    open(manifest, "w", encoding="utf-8", newline="").write(text.replace('Version="0.1.0.0"', f'Version="{a.version}"', 1))
    try:
        build = os.path.join(src, "build-uwp")
        subprocess.check_call([cm, "-S", os.path.join(src, "game"), "-B", build, "-A", "x64", "-DCMAKE_SYSTEM_NAME=WindowsStore",
                               "-DCMAKE_SYSTEM_VERSION=10.0", f"-DTRAINER_VERSION={a.version} {sha}",
                               f"-DTRAINER_LEAN_PACKAGE={'ON' if a.lean else 'OFF'}"], stdout=subprocess.DEVNULL)
        mark("configured")
        out = os.path.abspath(a.out or os.path.join(src, f"package-{a.version}"))
        shutil.rmtree(out, ignore_errors=True)
        subprocess.check_call([cm, "--build", build, "--config", "Release", "--target", "CycleTrainer", "--", "/m", "/v:minimal",
                               "/p:AppxPackageSigningEnabled=true", f"/p:PackageCertificateKeyFile={pfx}",
                               f"/p:PackageCertificatePassword={pw}", "/p:AppxBundle=Never", "/p:UapAppxPackageBuildMode=SideloadOnly",
                               "/p:GenerateAppxPackageOnBuild=true", f"/p:AppxPackageDir={out}{os.sep}"])
    finally:
        subprocess.call(git + ["checkout", "-q", "--", "game/uwp/Package.appxmanifest"])
    msix = glob.glob(os.path.join(out, "**", "*.msix"), recursive=True)
    if len(msix) != 1:
        sys.exit(f"expected one .msix in {out}, found {len(msix)}")
    mark(f"built {os.path.basename(msix[0])} ({os.path.getsize(msix[0]) / 1048576:.0f} MB)")
    print(f"MSIX={msix[0]}")
    if a.lean:
        print(f"ASSETS={os.path.join(src, 'game', 'assets', 'materials')}")


if __name__ == "__main__":
    main()
