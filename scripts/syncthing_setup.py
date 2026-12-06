"""Sync each pod's runs/ folder to your computer with Syncthing: pod k -> <repo>/sync/pod<k>.

On pod k (Linux; scripts/pod_start.sh calls this for you):
    python3 scripts/syncthing_setup.py pod 3 --local-id <your computer's device ID>
  installs Syncthing (pinned version, checksum checked), starts it in the background, shares
  <repo>/runs as the Send Only folder "curl-pod3" with your computer and prints this pod's device ID.

On your computer (Syncthing installed and running):
    py scripts\\syncthing_setup.py my-id                  # your device ID, to give to the pods
    py scripts\\syncthing_setup.py local 3 --pod-id <the ID pod 3 printed>
  adds pod 3 as a device and the Receive Only folder "curl-pod3" at <repo>\\sync\\pod3.

On either side:
    python3 scripts/syncthing_setup.py status             # connections and what is still to sync

The pod only sends and your computer only receives, so nothing you do locally can change a pod's runs.
Model checkpoints other than the two that run_experiment.py keeps are not synced (see write_stignore).
Only the Python standard library is used.
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import ssl
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import run_experiment as rx  # noqa: E402  (stdlib only; gives the checkpoint steps to keep)

# Pinned release, checksum from the release's sha256sum.txt.asc on GitHub.
VERSION = 'v2.1.7'
ASSET = 'syncthing-linux-amd64-%s' % VERSION
URL = 'https://github.com/syncthing/syncthing/releases/download/%s/%s.tar.gz' % (VERSION, ASSET)
SHA256 = '2edc416e7ed136b7c858ed5f3f02a3b8316589605e54c380228ceea7acbf0142'
POD_HOME = Path.home() / '.curl-syncthing'       # binary, config, keys, database and log on the pod
POD_GUI = '127.0.0.1:8389'                       # REST API on the pod, reachable only from the pod
SYNC_PORT = 22000                                 # Syncthing's default listening port
ID_RE = re.compile(r'^[A-Z2-7]{56}$')


def folder_id(k):
    return 'curl-pod%d' % k


def normalize_id(text):
    """Accept a device ID with or without dashes/spaces, any case; return the dashed form."""
    raw = re.sub(r'[\s-]', '', text or '').upper()
    if not ID_RE.match(raw):
        sys.exit('ERROR: %r is not a Syncthing device ID (8 groups of 7 letters/digits, e.g. '
                 'ABCDEFG-HIJKLMN-...). Copy it again from the Syncthing GUI (Actions > Show ID).' % text)
    return '-'.join(raw[i:i + 7] for i in range(0, 56, 7))


class Api:
    """Minimal Syncthing REST client (X-API-Key header)."""

    def __init__(self, base, key):
        self.base, self.key = base.rstrip('/'), key
        # Your own Syncthing on localhost may use HTTPS with its self-signed certificate.
        self.ctx = ssl._create_unverified_context() if self.base.startswith('https') else None

    def call(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode('utf-8')
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={'X-API-Key': self.key, 'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=15, context=self.ctx) as r:
            raw = r.read()
        return json.loads(raw) if raw.strip() else None

    def get(self, path, missing=None):
        try:
            return self.call('GET', path)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return missing
            raise

    def alive(self):
        try:
            return bool(self.call('GET', '/rest/system/status').get('myID'))
        except (OSError, ValueError, urllib.error.URLError):
            return False


# ---------------------------------------------------------------- shared configuration steps

def device_entry(template, device_id):
    """One entry of a folder's device list, in the shape this Syncthing version uses."""
    entry = dict(template) if template else {'introducedBy': '', 'encryptionPassword': ''}
    key = next((k for k in entry if k.lower() in ('deviceid', 'id')), 'deviceID')
    entry[key] = device_id
    return entry


def add_device(api, device_id, name, addresses):
    dev = api.get('/rest/config/defaults/device') or {}
    dev.update(deviceID=device_id, name=name, addresses=addresses)
    api.call('POST', '/rest/config/devices', dev)


def add_folder(api, fid, label, path, kind, my_id, other_id, **extra):
    """Add the folder, or replace it if it exists (POST is add-or-replace), shared with other_id only."""
    path = Path(path)
    (path / '.stfolder').mkdir(parents=True, exist_ok=True)   # Syncthing's folder marker
    old = api.get('/rest/config/folders/%s' % fid)
    if old and Path(old.get('path', '')).resolve() != path.resolve():
        sys.exit('ERROR: folder %s already exists in this Syncthing with path %s, not %s. Remove it in the '
                 'Syncthing GUI (Edit > Remove) or use another --dir, then run this again.'
                 % (fid, old.get('path'), path))
    folder = api.get('/rest/config/defaults/folder') or {}
    template = (folder.get('devices') or [None])[0]
    folder.update(id=fid, label=label, path=str(path), type=kind, paused=False,
                  devices=[device_entry(template, my_id), device_entry(template, other_id)], **extra)
    api.call('POST', '/rest/config/folders', folder)
    check = api.get('/rest/config/folders/%s' % fid) or {}
    shared = json.dumps(check.get('devices', []))
    if check.get('type') != kind or other_id not in shared:
        sys.exit('ERROR: Syncthing did not keep the folder settings (type %s, devices %s). Set the folder up '
                 'in the GUI instead (docs/pod_run_guide.md, "by hand").' % (check.get('type'), shared))


def write_stignore(runs):
    """Ignore patterns for the pod's runs/ folder. Checkpoints are large and train.py writes one per
    evaluation; run_experiment.py prunes all but the final one and the one at 100k environment steps
    after training, so only those two are synced. Everything else (logs, eval.log, timing.csv,
    robustness.csv, args.json, tensorboard files, part logs) is synced."""
    lines = ['// Written by scripts/syncthing_setup.py; .stignore itself is never synced.',
             '// Sync only the checkpoints run_experiment.py keeps (final, and 100k environment steps).']
    for task in rx.TASKS:
        s = rx.settings(task, smoke=False)
        for step in sorted({s['decisions'], s['step_100k']}, reverse=True):
            lines.append('!/study/%s_*/**/*_%d.pt' % (task, step))
    lines += ['/study/**/*.pt', '/smoke/**/*.pt',
              '// Half-written files (run_part.py writes the status blocks to *.tmp, then renames them).',
              '*.tmp', '']
    (runs / '.stignore').write_text('\n'.join(lines), encoding='utf-8')


# ---------------------------------------------------------------- pod side

def install_syncthing():
    """Download the pinned release, check its SHA-256, keep only the syncthing binary."""
    binary = POD_HOME / 'bin' / 'syncthing'
    stamp = POD_HOME / 'bin' / 'VERSION'
    if binary.is_file() and stamp.is_file() and stamp.read_text().strip() == VERSION:
        return binary
    print('Downloading Syncthing %s from GitHub ...' % VERSION, flush=True)
    (POD_HOME / 'bin').mkdir(parents=True, exist_ok=True)
    tgz = POD_HOME / ('%s.tar.gz' % ASSET)
    urllib.request.urlretrieve(URL, tgz)
    digest = hashlib.sha256(tgz.read_bytes()).hexdigest()
    if digest != SHA256:
        tgz.unlink()
        sys.exit('ERROR: checksum mismatch for %s (got %s, expected %s). Not installing it.' % (URL, digest, SHA256))
    with tarfile.open(tgz) as tar:
        # Read the one top-level "syncthing" binary; nothing else is extracted.
        member = next((m for m in tar.getmembers()
                       if m.isfile() and m.name.count('/') == 1 and m.name.endswith('/syncthing')), None)
        if member is None:
            sys.exit('ERROR: no syncthing binary inside %s' % tgz)
        binary.write_bytes(tar.extractfile(member).read())
    binary.chmod(0o755)
    stamp.write_text(VERSION)
    tgz.unlink()
    print('Installed %s (sha256 OK)' % binary)
    return binary


def pod_api():
    key_file = POD_HOME / 'apikey'
    if not key_file.is_file():
        POD_HOME.mkdir(parents=True, exist_ok=True)
        key_file.write_text(secrets.token_urlsafe(32))
        key_file.chmod(0o600)
    return Api('http://' + POD_GUI, key_file.read_text().strip())


def start_syncthing(api, binary):
    if api.alive():
        print('Syncthing is already running on this pod.')
        return
    log = open(POD_HOME / 'syncthing.log', 'a')
    env = dict(os.environ, STNODEFAULTFOLDER='1', STNOUPGRADE='1')
    subprocess.Popen([str(binary), 'serve', '--home=%s' % (POD_HOME / 'config'), '--no-browser',
                      '--no-upgrade', '--gui-address=%s' % POD_GUI, '--gui-apikey=%s' % api.key],
                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                     start_new_session=True)    # keeps running after this script and the SSH session end
    for _ in range(90):
        if api.alive():
            print('Syncthing started (log: %s)' % (POD_HOME / 'syncthing.log'))
            return
        time.sleep(1)
    sys.exit('ERROR: Syncthing did not answer within 90 s; read %s' % (POD_HOME / 'syncthing.log'))


def vast_env(name):
    """vast.ai sets PUBLIC_IPADDR and VAST_TCP_PORT_<port> for the container's main process; an SSH
    session may not see them, so also look in /proc/1/environ and /etc/environment."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        for item in Path('/proc/1/environ').read_bytes().split(b'\0'):
            k, _, v = item.decode('utf-8', 'replace').partition('=')
            if k == name and v:
                return v
    except OSError:
        pass
    try:
        for line in Path('/etc/environment').read_text().splitlines():
            k, _, v = line.strip().partition('=')
            if k.replace('export ', '').strip() == name and v.strip():
                return v.strip().strip('"\'')
    except OSError:
        pass
    return None


def pod(args):
    k, local_id = args.part, normalize_id(args.local_id)
    if args.api:
        api = Api(args.api, args.apikey)
    else:
        api = pod_api()
        start_syncthing(api, install_syncthing())
    my_id = api.call('GET', '/rest/system/status')['myID']
    if my_id == local_id:
        sys.exit('ERROR: --local-id is this pod\'s own ID. Give the ID of your computer (py scripts\\'
                 'syncthing_setup.py my-id on your computer).')
    for f in api.get('/rest/config/folders', []):
        if f.get('id') == 'default':      # the "Default Folder" Syncthing may create on first start
            api.call('DELETE', '/rest/config/folders/default')
    add_device(api, local_id, 'my-computer', ['dynamic'])
    runs = REPO / 'runs'
    runs.mkdir(exist_ok=True)
    write_stignore(runs)
    add_folder(api, folder_id(k), 'CURL pod %d' % k, runs, 'sendonly', my_id, local_id,
               fsWatcherEnabled=True, fsWatcherDelayS=10, rescanIntervalS=600)
    ip, port = vast_env('PUBLIC_IPADDR'), vast_env('VAST_TCP_PORT_%d' % SYNC_PORT)
    address = ' --pod-address tcp://%s:%s' % (ip, port) if ip and port else ''
    print('\n' + '=' * 78)
    print('Pod %d shares %s as folder %s (Send Only) with your computer.' % (k, runs, folder_id(k)))
    print('This pod\'s device ID:\n\n    %s\n' % my_id)
    print('On your computer, in the repository folder (PowerShell), run once:\n')
    print('    py scripts\\syncthing_setup.py local %d --pod-id %s%s\n' % (k, my_id, address))
    if not address:
        print('(No direct address found: the pod was not started with "-p %d:%d", so Syncthing will connect '
              'through a relay. That works; it is only slower.)' % (SYNC_PORT, SYNC_PORT))
    print('=' * 78)
    (REPO / 'runs' / 'pods').mkdir(exist_ok=True)
    (REPO / 'runs' / 'pods' / ('syncthing_pod%d.txt' % k)).write_text(
        'pod %d device ID: %s\nlocal command: py scripts\\syncthing_setup.py local %d --pod-id %s%s\n'
        % (k, my_id, k, my_id, address), encoding='utf-8')


# ---------------------------------------------------------------- your computer

def default_homes():
    if os.name == 'nt':
        return [Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local')) / 'Syncthing']
    if sys.platform == 'darwin':
        return [Path.home() / 'Library' / 'Application Support' / 'Syncthing']
    state = Path(os.environ.get('XDG_STATE_HOME', Path.home() / '.local' / 'state'))
    return [state / 'syncthing', Path.home() / '.config' / 'syncthing']


def local_api(args):
    """The REST API of the Syncthing running on this computer, read from its config.xml."""
    if args.api and args.apikey:
        return Api(args.api, args.apikey)
    homes = [Path(args.home)] if args.home else default_homes()
    config = next((h / 'config.xml' for h in homes if (h / 'config.xml').is_file()), None)
    if config is None:
        sys.exit('ERROR: no Syncthing config.xml in %s. Install and start Syncthing once, or pass --home '
                 '<folder with config.xml>, or --api URL --apikey KEY (GUI: Actions > Settings > GUI).'
                 % ', '.join(map(str, homes)))
    gui = ET.parse(config).getroot().find('gui')
    address, key = gui.findtext('address', '127.0.0.1:8384'), gui.findtext('apikey', '')
    if not key:
        sys.exit('ERROR: %s has no GUI API key. In the Syncthing GUI: Actions > Settings > GUI > '
                 'Generate (API key), Save, then run this again.' % config)
    if address.startswith(('unix', '/')):
        sys.exit('ERROR: the Syncthing GUI listens on a unix socket; pass --api http://... --apikey ...')
    address = re.sub(r'^(https?://)', '', address)
    host, _, port = address.rpartition(':')
    if host in ('0.0.0.0', '', '[::]', '::'):
        host = '127.0.0.1'
    scheme = 'https' if gui.get('tls', 'false').lower() == 'true' else 'http'
    api = Api('%s://%s:%s' % (scheme, host, port), key)
    if not api.alive():
        sys.exit('ERROR: Syncthing is not answering at %s. Start Syncthing (or SyncTrayzor) and run this '
                 'again.' % api.base)
    return api


def my_id(args):
    print(local_api(args).call('GET', '/rest/system/status')['myID'])


def local(args):
    k, pod_id = args.part, normalize_id(args.pod_id)
    api = local_api(args)
    me = api.call('GET', '/rest/system/status')['myID']
    if me == pod_id:
        sys.exit('ERROR: --pod-id is this computer\'s own ID; give the ID the pod printed.')
    addresses = ([args.pod_address] if args.pod_address else []) + ['dynamic']
    add_device(api, pod_id, 'curl-pod%d' % k, addresses)
    target = Path(args.dir).resolve() / ('pod%d' % k)
    add_folder(api, folder_id(k), 'CURL pod %d' % k, target, 'receiveonly', me, pod_id,
               fsWatcherEnabled=False, rescanIntervalS=3600, ignorePerms=True)
    print('Pod %d (%s...) added. Folder %s (Receive Only) -> %s' % (k, pod_id[:7], folder_id(k), target))
    old = [d.get('deviceID', '') for d in api.get('/rest/config/devices', [])
           if d.get('name') == 'curl-pod%d' % k and d.get('deviceID') != pod_id]
    if old:
        print('An earlier pod %d (%s) is still listed as a device but no longer shares this folder; remove it '
              'in the Syncthing GUI if that pod is gone.' % (k, ', '.join(x[:7] + '...' for x in old)))
    print('Files appear there once the pod connects (usually within a minute; check with: '
          'py scripts\\syncthing_setup.py status).')


# ---------------------------------------------------------------- status

def status(args):
    api = pod_api() if (args.side == 'pod' or (args.side is None and (POD_HOME / 'apikey').is_file())) \
        else local_api(args)
    if not api.alive():
        sys.exit('Syncthing is not running here.')
    me = api.call('GET', '/rest/system/status')['myID']
    devices = {}
    for d in api.get('/rest/config/devices', []):
        dev_id = d.get('deviceID') or d.get('id', '?')
        devices[dev_id] = d.get('name') or dev_id[:7]
    conns = (api.get('/rest/system/connections') or {}).get('connections', {})
    print('This device: %s' % me)
    for dev_id, name in sorted(devices.items(), key=lambda x: x[1]):
        if dev_id == me:
            continue
        c = conns.get(dev_id, {})
        print('  device %-12s %s  %s' % (name, 'connected' if c.get('connected') else 'NOT connected',
                                         c.get('address', '') if c.get('connected') else ''))
    for f in api.get('/rest/config/folders', []):
        st = api.get('/rest/db/status?folder=%s' % f['id']) or {}
        print('  folder %-12s %-11s %-9s local %s files, %s files (%.1f MB) still to receive  %s' % (
            f['id'], f.get('type'), st.get('state', '?'), st.get('localFiles', '?'), st.get('needFiles', '?'),
            st.get('needBytes', 0) / 1e6, f.get('path')))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    sp = sub.add_parser('pod', help='on pod k: install, start and share runs/ with your computer')
    sp.add_argument('part', type=int, help='pod / part number, 1-5')
    sp.add_argument('--local-id', required=True, help='device ID of your computer')
    sl = sub.add_parser('local', help='on your computer: receive pod k into <dir>/pod<k>')
    sl.add_argument('part', type=int, help='pod / part number, 1-5')
    sl.add_argument('--pod-id', required=True, help='device ID that pod printed')
    sl.add_argument('--pod-address', default=None, help='direct address the pod printed, tcp://IP:PORT')
    sl.add_argument('--dir', default=str(REPO / 'sync'), help='parent folder of pod1 ... pod5 (default <repo>/sync)')
    sub.add_parser('my-id', help='print this computer\'s device ID')
    ss = sub.add_parser('status', help='connections and sync progress of this side')
    ss.add_argument('--side', choices=('pod', 'local'), default=None)
    for q in (sp, sl, sub.choices['my-id'], ss):
        q.add_argument('--home', default=None, help='(local) folder with Syncthing\'s config.xml, if not the default')
        q.add_argument('--api', default=None, help='use the Syncthing REST API at this URL (skips install/start)')
        q.add_argument('--apikey', default=None, help='API key for --api')
    a = p.parse_args()
    if getattr(a, 'part', None) is not None and not 1 <= a.part <= 99:
        p.error('part must be a positive number (1-5 for five pods)')
    if a.api and not a.apikey:
        p.error('--api needs --apikey')
    {'pod': pod, 'local': local, 'my-id': my_id, 'status': status}[a.mode](a)


if __name__ == '__main__':
    main()
