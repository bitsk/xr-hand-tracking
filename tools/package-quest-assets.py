#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the optional ARM64 model DEB from a locally supplied Quest asset bundle."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--packages', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True)
    args = parser.parse_args()
    source = args.sources / 'xr-hand-tracking'
    location = os.environ.get('XR_HAND_ASSET_BUNDLE')
    if not location:
        parser.error('Set XR_HAND_ASSET_BUNDLE to a local original-model bundle')
    bundle = Path(location)
    dsp_files = {'libhexagon_skel.so', 'libc++.so.1', 'libc++abi.so.1'}
    if {p.name for p in (bundle / 'dsp').iterdir()} != dsp_files:
        parser.error('Expected the Quest backend DSP skeleton and its two C++ libraries')
    args.output.mkdir(parents=True, exist_ok=True)
    args.packages.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp) / 'root'
        assets = stage / 'usr/lib/xr-hand-assets-quest'
        subprocess.run([source / 'tools/xr-hand-import-assets', '--from-bundle', bundle,
                        '--destination', assets], check=True)
        lock = assets / 'assets.lock.json'
        lock.write_text(json.dumps(json.loads(lock.read_text()), indent=2, sort_keys=True) + '\n')
        control = source / 'backends/quest/assets-package'
        shutil.copytree(control, stage / 'DEBIAN')
        doc = stage / 'usr/share/doc/xr-hand-assets-quest'
        doc.mkdir(parents=True)
        shutil.copyfile(source / 'backends/quest/NOTICE', doc / 'copyright')
        # A private build directory or checkout may use umask 077. Normalize
        # package paths so installing the DEB preserves standard system access.
        stage.chmod(0o755)
        for path in stage.rglob('*'):
            executable = path.parent == stage / 'DEBIAN' and path.name in ('postinst', 'postrm')
            path.chmod(0o755 if path.is_dir() or executable else 0o644)
        installed_kib = sum((path.stat().st_size + 1023) // 1024 if path.is_file() else 1
                            for path in (stage / 'usr').rglob('*')) + 1
        with (stage / 'DEBIAN/control').open('a') as fields:
            fields.write(f'Installed-Size: {installed_kib}\n')
        # The data directory is private to the root-owned inference service.
        assets.chmod(0o700)
        env = dict(os.environ, SOURCE_DATE_EPOCH=os.environ.get('SOURCE_DATE_EPOCH', '0'))
        subprocess.run(['dpkg-deb', '--root-owner-group', '--build', stage, tmp],
                       env=env, check=True)
        deb, = Path(tmp).glob('*.deb')
        deb.replace(args.packages / deb.name)


if __name__ == '__main__':
    main()
