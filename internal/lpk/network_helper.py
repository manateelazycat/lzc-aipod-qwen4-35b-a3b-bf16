"""Short-lived, authenticated optical-network transaction. Python stdlib only.

Adapted from GLM 41c56da. Runs in the DeepSeek image using runc, host networking,
NET_ADMIN and NET_RAW; the NVIDIA runtime hook is not invoked for this helper.
The inference process never receives these capabilities. No SSH or host tools
are needed; netlink works even in the pruned runtime without ip/nmcli/netplan.
"""
import base64
import errno
import fcntl
import hashlib
import hmac
import ipaddress
import json
import os
import platform
from pathlib import Path
import re
import select
import signal
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

IFACE = re.compile(r"^mgbe[0-3]_0$")
ETHERTYPE = 0x88B7
TARGET_MTU = 8966
MACSEC_OVERHEAD = 34
DISCOVERY_INTERVAL = .4
DISCOVERY_PEER_TIMEOUT = 2.0


def attributes(data):
    result = {}
    while len(data) >= 4:
        length, kind = struct.unpack_from("HH", data)
        if length < 4 or length > len(data):
            break
        result[kind & 0x3FFF] = data[4:length]
        data = data[(length + 3) & ~3:]
    return result


def attribute(kind, data):
    raw = struct.pack("HH", len(data) + 4, kind) + data
    return raw + bytes((-len(raw)) % 4)


class Kernel:
    def request(self, kind, body, flags=0x301):
        with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, socket.NETLINK_ROUTE) as sock:
            sock.settimeout(3)
            sock.bind((0, 0))
            sock.send(struct.pack("IHHII", 16 + len(body), kind, flags, 1, 0) + body)
            result = []
            while True:
                packet = sock.recv(65536)
                while len(packet) >= 16:
                    size, msg, _, _, _ = struct.unpack_from("IHHII", packet)
                    if size < 16 or size > len(packet):
                        raise RuntimeError("Invalid netlink response")
                    data = packet[16:size]
                    if msg == 3:
                        return result
                    if msg == 2:
                        code = struct.unpack_from("i", data)[0]
                        if code:
                            raise OSError(-code, os.strerror(-code))
                        return result
                    result.append(data)
                    packet = packet[(size + 3) & ~3:]

    def snapshot(self):
        links = {}
        for data in self.request(18, struct.pack("BxHiII", 0, 0, 0, 0, 0)):
            _, _, index, flags, _ = struct.unpack_from("BxHiII", data)
            attrs = attributes(data[16:])
            name = attrs.get(3, b"").rstrip(b"\0").decode()
            links[index] = {"name": name, "index": index,
                            "mac": attrs.get(1, b"").hex(":"),
                            "mtu": struct.unpack("I", attrs.get(4, bytes(4)))[0],
                            "up": bool(flags & 1), "carrier": bool(flags & 0x10000),
                            "addresses": []}
        for data in self.request(22, struct.pack("BBBBI", socket.AF_INET, 0, 0, 0, 0)):
            family, prefix, _, _, index = struct.unpack_from("BBBBI", data)
            attrs = attributes(data[8:])
            raw = attrs.get(2, attrs.get(1))
            if family == socket.AF_INET and raw and index in links:
                links[index]["addresses"].append(socket.inet_ntoa(raw) + "/" + str(prefix))
        routes = []
        for data in self.request(26, bytes([socket.AF_INET]) + bytes(11)):
            family, prefix, _, _, _, _, _, _, _ = struct.unpack_from("BBBBBBBBI", data)
            attrs = attributes(data[12:])
            if family != socket.AF_INET or 4 not in attrs:
                continue
            index = struct.unpack("I", attrs[4])[0]
            metrics = attributes(attrs.get(8, b""))
            routes.append({"network": socket.inet_ntoa(attrs.get(1, bytes(4))) + "/" + str(prefix),
                           "interface": links.get(index, {}).get("name", ""),
                           "metric": struct.unpack("I", attrs.get(6, bytes(4)))[0],
                           "mtu": struct.unpack("I", metrics.get(2, bytes(4)))[0]})
        return {"interfaces": list(links.values()), "routes": routes}

    def up(self, interface, enabled):
        index = socket.if_nametoindex(interface)
        self.request(16, struct.pack("BxHiII", 0, 0, index, int(enabled), 1), 5)

    def mtu(self, interface, value):
        index = socket.if_nametoindex(interface)
        body = struct.pack("BxHiII", 0, 0, index, 0, 0)
        self.request(16, body + attribute(4, struct.pack("I", value)), 5)

    def address(self, interface, cidr, add):
        addr = ipaddress.IPv4Interface(cidr)
        body = struct.pack("BBBBI", socket.AF_INET, addr.network.prefixlen, 0, 0,
                           socket.if_nametoindex(interface))
        body += attribute(1, addr.ip.packed) + attribute(2, addr.ip.packed)
        body += attribute(4, addr.network.broadcast_address.packed)
        self.request(20 if add else 21, body, 0x605 if add else 5)

    def check_address_free(self, interface, cidr):
        target = ipaddress.IPv4Interface(cidr).ip.packed
        with socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0806)) as sock:
            sock.bind((interface, 0))
            mac = next(i["mac"] for i in self.snapshot()["interfaces"] if i["name"] == interface)
            source = bytes.fromhex(mac.replace(":", ""))
            arp = struct.pack("!HHBBH6s4s6s4s", 1, 0x0800, 6, 4, 1, source, bytes(4), bytes(6), target)
            frame = bytes([255]) * 6 + source + b"\x08\x06" + arp
            for _ in range(2):
                sock.send(frame)
                deadline = time.monotonic() + .25
                while time.monotonic() < deadline:
                    if not select.select([sock], [], [], max(0, deadline - time.monotonic()))[0]:
                        break
                    response, address = sock.recvfrom(2048)
                    if address[2] == socket.PACKET_OUTGOING or len(response) < 42:
                        continue
                    if response[28:32] == target and response[22:28] != source:
                        raise ValueError("光口 IPv4 已被其他设备占用: " + str(ipaddress.IPv4Address(target)))

    def route(self, interface, peer, mtu, add, replace=False, metric=19371):
        body = struct.pack("BBBBBBBBI", socket.AF_INET, 32, 0, 0, 254, 4, 253, 1, 0)
        body += attribute(1, ipaddress.IPv4Address(peer).packed)
        body += attribute(4, struct.pack("I", socket.if_nametoindex(interface)))
        body += attribute(6, struct.pack("I", metric))
        body += attribute(8, attribute(2, struct.pack("I", mtu)))
        self.request(24 if add else 25, body, (0x505 if replace else 0x605) if add else 5)

    def neighbor(self, interface, peer, mac):
        body = struct.pack("BxxxiHBB", socket.AF_INET, socket.if_nametoindex(interface), 0x80, 0, 1)
        body += attribute(1, ipaddress.IPv4Address(peer).packed)
        body += attribute(2, bytes.fromhex(mac.replace(":", "")))
        self.request(28, body, 0x505)


def tmr_ready():
    try:
        return Path("/sys/module/lzc_mgbe_zc/initstate").read_text().strip() == "live"
    except OSError:
        return False


def arp_neighbor_macs(interface):
    macs = []
    try:
        for line in Path("/proc/net/arp").read_text().splitlines()[1:]:
            cols = line.split()
            if len(cols) >= 6 and cols[5] == interface and cols[2] != "0x0":
                raw = cols[3].replace(":", "")
                if len(raw) == 12 and raw != "000000000000":
                    val = bytes.fromhex(raw)
                    if val not in macs:
                        macs.append(val)
    except (OSError, ValueError):
        pass
    return macs


def atomic_write(path, data, mode=0o600):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "wb") as stream:
        os.fchmod(stream.fileno(), mode)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def usable(cidr):
    addr = ipaddress.IPv4Interface(cidr)
    return (not addr.ip.is_loopback and not addr.ip.is_multicast and not addr.ip.is_unspecified
            and addr.ip not in (addr.network.network_address, addr.network.broadcast_address))


class Transaction:
    def __init__(self, config, kernel=None):
        self.config = config
        self.kernel = kernel or Kernel()
        self.secret = config["secret"].encode()
        self.peer = config["peerSerial"]
        self.lock = threading.RLock()
        self.peers = {}
        self.hint_macs = []
        self.discovery_errors = {}
        self.plan = []
        self.verified = []
        self.changes = []
        self.finished = False
        self.persisted = False
        self.stop = threading.Event()
        self.state = Path(config.get("stateDir", "/state"))
        self.netplan = Path(config.get("netplanDir", "/netplan"))
        self.state.mkdir(parents=True, exist_ok=True)
        self.journal = self.state / ("pending-" + config["job"] + ".json")
        self.saved_files = {}
        self.file_hashes = {}
        # One host lock coordinates every model using this optical convention.
        # Transaction ownership and recovery journals stay in the model directory.
        lock_dir = Path(config.get("sharedLockDir", str(self.state)))
        lock_dir.mkdir(parents=True, exist_ok=True)
        self.state_lock = (lock_dir / "lock").open("a")
        self.compatibility_locks = []
        try:
            fcntl.flock(self.state_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Existing GLM, DeepSeek41 and Vision releases predate the common
            # lock. Hold their exact lock files too, so either old or new
            # helpers reject a concurrent transaction before any mutation.
            directories = {str(self.state), *config.get("compatLockDirs", [])}
            directories.discard(str(lock_dir))
            for directory in sorted(directories):
                folder = Path(directory)
                folder.mkdir(parents=True, exist_ok=True)
                stream = (folder / "lock").open("a")
                self.compatibility_locks.append(stream)
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            for stream in self.compatibility_locks:
                stream.close()
            self.state_lock.close()
            raise
        # A crashed/canceled controller must not leave provisional addresses.
        for path in self.state.glob("pending-*.json"):
            previous = json.loads(path.read_text())
            if not previous.get("finished"):
                self.undo(previous["changes"])
                self.restore_files(previous.get("savedFiles", {}), previous.get("fileHashes", {}))
            path.unlink()
        self.write_journal()

    def write_journal(self):
        atomic_write(self.journal, json.dumps({"changes": self.changes, "finished": self.finished,
                                             "savedFiles": self.saved_files,
                                             "fileHashes": self.file_hashes}).encode())

    def signed(self, value):
        body = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        return hmac.digest(self.secret, body, "sha256") + body

    def decode(self, data):
        if len(data) < 33 or not hmac.compare_digest(data[:32], hmac.digest(self.secret, data[32:], "sha256")):
            raise ValueError("Invalid peer signature")
        value = json.loads(data[32:])
        if value.get("serial") != self.peer or value.get("job") != self.config["job"]:
            raise ValueError("Unexpected optical peer")
        return value

    def snapshot(self):
        with self.lock:
            snap = self.kernel.snapshot()
            version_file = Path(self.config.get("driverVersionFile", "/proc/driver/nvidia/version"))
            driver = version_file.read_bytes() if version_file.is_file() else b""
            if self.config.get("driverSignatureRequired") and not driver:
                raise RuntimeError("NVIDIA driver identity is unavailable; compiled cache cannot be safely selected")
            hardware = b""
            if self.config.get("hardwareSignatureRequired"):
                model = Path(self.config.get("hardwareModelFile", "/proc/device-tree/model")).read_bytes()
                memory = Path(self.config.get("hardwareMemoryFile", "/proc/meminfo")).read_text()
                total = next(int(line.split()[1]) for line in memory.splitlines() if line.startswith("MemTotal:"))
                architecture = self.config.get("hardwareArchitecture", platform.machine())
                if b"Thor" not in model or architecture != "aarch64" or total < 110 * 1024 * 1024:
                    raise RuntimeError("Unsupported Thor hardware identity for compiled cache")
                hardware = model + b"\n" + architecture.encode() + b"\n" + str(total).encode()
            snap.update({"serial": self.config["serial"], "peers": self.fresh_peers(snap),
                         "socketLimits": self.tcp_socket_limits(),
                         "driverSignature": hashlib.sha256(driver).hexdigest() if driver else "",
                         "hardwareSignature": hashlib.sha256(hardware).hexdigest() if hardware else "",
                         "discoveryErrors": dict(self.discovery_errors),
                         "plan": self.plan, "verified": self.verified, "finished": self.finished,
                         "tmrReady": tmr_ready()})
            return snap

    def fresh_peers(self, snapshot):
        # Keep the last authenticated pairing internally for the two sequential
        # MTU writes, which can briefly drop the other end's carrier. Discovery
        # snapshots and IPv4 application must only use live, current-MAC peers.
        links = {link["name"]: link for link in snapshot["interfaces"]}
        now = time.monotonic()
        fresh = []
        for _, peer in sorted(self.peers.items()):
            link = links.get(peer["interface"])
            if (link is None or not link["up"] or not link["carrier"]
                    or peer["localMac"] != link["mac"]
                    or now - peer["seenAt"] > DISCOVERY_PEER_TIMEOUT):
                continue
            fresh.append({k: v for k, v in peer.items() if k not in ("localMac", "seenAt")})
        return fresh

    def discovery_link(self, name):
        with self.lock:
            link = self.allowed().get(name)
            if link is None:
                raise ValueError("Optical discovery interface became unavailable or protected: " + name)
            return link

    def record_peer(self, name, peer):
        with self.lock:
            link = self.discovery_link(name)
            if not link["up"] or not link["carrier"]:
                return
            now = time.monotonic()
            self.peers = {key: row for key, row in self.peers.items()
                          if row["interface"] != name or (row["localMac"] == link["mac"]
                              and now - row["seenAt"] <= DISCOVERY_PEER_TIMEOUT)}
            key = name + ":" + peer["interface"]
            self.peers[key] = {"interface": name, "peerInterface": peer["interface"],
                               "peerMac": peer["mac"], "peerPort": peer["port"],
                               "localMac": link["mac"], "seenAt": now}

    def allowed(self):
        snap = self.kernel.snapshot()
        excluded = {r["interface"] for r in snap["routes"] if r["network"] == "0.0.0.0/0"}
        for link in snap["interfaces"]:
            if any(str(ipaddress.IPv4Interface(a).ip) == self.config["managementIP"] for a in link["addresses"]):
                excluded.add(link["name"])
        return {link["name"]: link for link in snap["interfaces"]
                if IFACE.fullmatch(link["name"]) and link["name"] not in excluded}

    def ensure_nm_optical_guard(self, allowed_names):
        conf_dir = self.config.get("nmConfDir")
        if conf_dir and Path(conf_dir).is_dir():
            guard = Path(conf_dir) / "95-lzc-mgbe-optical.conf"
            content = (
                "# Managed by LazyCat AI Pod optical guard\n"
                "[main]\n"
                "no-auto-default=mgbe0_0,mgbe1_0,mgbe2_0,mgbe3_0\n\n"
                "[connection-lzc-mgbe-preserve-mac]\n"
                "match-device=interface-name:mgbe0_0;interface-name:mgbe1_0;interface-name:mgbe2_0;interface-name:mgbe3_0\n"
                "ethernet.cloned-mac-address=preserve\n\n"
                "[device-lzc-mgbe-optical]\n"
                "match-device=interface-name:mgbe0_0;interface-name:mgbe1_0;interface-name:mgbe2_0;interface-name:mgbe3_0\n"
                "ignore-carrier=1\n"
            ).encode()
            if not guard.exists() or guard.read_bytes().startswith(b"# Managed by LazyCat AI Pod"):
                atomic_write(guard, content, 0o644)
        conn_dir = self.config.get("nmConnectionsDir")
        if conn_dir and Path(conn_dir).is_dir():
            for profile in Path(conn_dir).glob("*.nmconnection"):
                try:
                    text = profile.read_text(errors="ignore")
                except OSError:
                    continue
                bound = None
                auto_profile = False
                for line in text.splitlines():
                    s = line.strip()
                    if s.startswith("interface-name="):
                        bound = s.split("=", 1)[1].strip()
                    elif s.startswith("id="):
                        cid = s.split("=", 1)[1].strip().lower()
                        if cid.startswith("wired connection") or cid.startswith("auto mgbe"):
                            auto_profile = True
                if auto_profile and bound in allowed_names:
                    profile.unlink(missing_ok=True)
        for name, link in allowed_names.items():
            for cidr in list(link.get("addresses", [])):
                try:
                    if ipaddress.IPv4Interface(cidr).ip.is_link_local:
                        self.kernel.address(name, cidr, False)
                except (OSError, ValueError):
                    pass

    def start_discovery(self):
        links = self.allowed()
        if not links:
            raise RuntimeError("没有可用于双机推理的光口（管理口不会用于修复）")
        self.ensure_nm_optical_guard(links)
        # Discovery only brings administratively DOWN links up. A paired link
        # may later need a brief down/up if its driver requires it for MTU repair.
        for name, link in links.items():
            if not link["up"]:
                self.changes.append({"kind": "up", "interface": name, "addresses": link["addresses"]})
                self.write_journal()
                self.kernel.up(name, True)
        for name in links:
            thread = threading.Thread(target=self.discover, args=(name,), daemon=True)
            thread.start()

    def discover(self, name):
        try:
            with socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(ETHERTYPE)) as sock:
                sock.bind((name, 0))
                next_send = 0
                while not self.stop.is_set():
                    try:
                        if time.monotonic() >= next_send:
                            link = self.discovery_link(name)
                            if not link["up"] or not link["carrier"]:
                                self.stop.wait(.2)
                                continue
                            source = bytes.fromhex(link["mac"].replace(":", ""))
                            payload = self.signed({"serial": self.config["serial"], "job": self.config["job"],
                                                   "interface": name, "mac": source.hex(":"),
                                                   "port": self.config["port"]})
                            frame_tail = source + struct.pack("!H", ETHERTYPE) + struct.pack("!H", len(payload)) + payload
                            dests = [bytes([255]) * 6]
                            for cand in [*arp_neighbor_macs(name), *list(getattr(self, "hint_macs", ()))]:
                                if cand not in dests:
                                    dests.append(cand)
                            for dest in dests:
                                if dest != source:
                                    sock.send(dest + frame_tail)
                            next_send = time.monotonic() + DISCOVERY_INTERVAL
                        if not select.select([sock], [], [], .2)[0]:
                            continue
                        packet, address = sock.recvfrom(4096)
                    except OSError as error:
                        if error.errno not in (errno.ENETDOWN, errno.ENETUNREACH, errno.ENOBUFS,
                                               errno.EAGAIN, errno.EINTR):
                            raise
                        self.stop.wait(.2)
                        continue
                    if address[2] == socket.PACKET_OUTGOING or len(packet) < 50:
                        continue
                    length = struct.unpack_from("!H", packet, 14)[0]
                    try:
                        peer = self.decode(packet[16:16 + length])
                        if not IFACE.fullmatch(peer["interface"]) or peer["mac"] != packet[6:12].hex(":"):
                            continue
                    except (ValueError, KeyError):
                        continue
                    self.record_peer(name, peer)
        except Exception as error:
            with self.lock:
                self.discovery_errors[name] = str(error)
            print("Optical discovery", name, str(error), flush=True)

    def set_link_mtu(self, name, requested):
        link = self.allowed().get(name)
        if link is None:
            raise ValueError("Invalid or protected optical interface")
        try:
            self.kernel.mtu(name, requested)
        except OSError as error:
            if error.errno != errno.EBUSY or not link["up"]:
                raise
            # Some MGBE drivers accept MTU changes only while the link is down.
            # Always restore its administrative state, including failed writes.
            self.kernel.up(name, False)
            try:
                self.kernel.mtu(name, requested)
            finally:
                self.kernel.up(name, True)

    def set_effective_mtu(self, name, target):
        # NVIDIA MGBE can subtract 34 bytes for MACsec. Persist the requested
        # value that actually produces the target, rather than assuming equality.
        requested = target + MACSEC_OVERHEAD if target <= TARGET_MTU else target
        for _ in range(3):
            try:
                self.set_link_mtu(name, requested)
            except OSError as error:
                if error.errno != errno.EINVAL or requested == target:
                    raise
                requested = target
                self.set_link_mtu(name, requested)
            link = self.allowed().get(name)
            if link is None:
                raise ValueError("Optical interface became protected during MTU repair")
            actual = link["mtu"]
            if actual == target:
                return requested
            adjustment = target - actual
            if actual <= 0 or abs(adjustment) > 64:
                break
            requested += adjustment
        raise RuntimeError("光口 " + name + " MTU 自动修复未生效: 目标 " + str(target) + ", 实际 " + str(actual))

    def _match_peer(self, peers, name, peer_interface):
        all_for_name = [p for p in peers if p["interface"] == name]
        if len(all_for_name) == 1 and all_for_name[0]["peerInterface"] == peer_interface:
            return all_for_name[0]
        if len(all_for_name) > 1 and name == peer_interface:
            same = [p for p in all_for_name if p["peerInterface"] == peer_interface]
            if len(same) == 1 and len({p["peerInterface"] for p in all_for_name}) == len(all_for_name):
                return same[0]
        raise ValueError("Optical link is not paired with the selected device")

    def configure_ipv4_arp_sysctl(self):
        if not isinstance(self.kernel, Kernel):
            return
        base = Path("/proc/sys/net/ipv4/conf")
        if not base.is_dir():
            return
        for target in ("all", "mgbe0_0", "mgbe1_0", "mgbe2_0", "mgbe3_0"):
            for key, want in (("arp_ignore", "1"), ("arp_announce", "2"), ("rp_filter", "0")):
                p = base / target / key
                try:
                    if p.exists() and p.read_text().strip() != want:
                        p.write_text(want + "\n")
                except OSError:
                    pass

    def repair_mtu(self, links, target):
        if target != TARGET_MTU or not links or self.plan:
            raise ValueError("Invalid optical MTU repair request")
        allowed = self.allowed()
        names = set()
        for row in links:
            name = row["interface"]
            if name not in allowed or name in names:
                raise ValueError("Invalid or protected optical interface")
            names.add(name)
            matched = self._match_peer(self.peers.values(), name, row["peerInterface"])
            if matched["peerPort"] != row["peerPort"]:
                raise ValueError("Optical link is not paired with the selected device")
            # The controller already verified reciprocal pairing and carrier.
            # Repairing the other end may briefly drop carrier here; the
            # controller waits for both links to recover before IPv4 probes.
            if allowed[name]["mtu"] <= 0:
                raise ValueError("无法读取光口 MTU: " + name)
        for row in links:
            name = row["interface"]
            link = self.allowed()[name]
            if link["mtu"] == target:
                continue
            change = {"kind": "mtu", "interface": name, "mtu": target,
                      "previousMTU": link["mtu"], "previousUp": link["up"]}
            self.changes.append(change)
            self.write_journal()
            # Keep the journal even on error: the driver may have changed the
            # link before an ACK/read-back failure, so rollback must recheck it.
            change["requestedMTU"] = self.set_effective_mtu(name, target)
            self.write_journal()

    def apply(self, plan):
        if self.plan:
            if self.plan != plan:
                raise ValueError("Network plan cannot change during a transaction")
            return
        allowed = self.allowed()
        peers = self.fresh_peers(self.kernel.snapshot())
        names = set()
        for row in plan:
            name = row["interface"]
            if name not in allowed or name in names:
                raise ValueError("Invalid or protected optical interface")
            names.add(name)
            matched = self._match_peer(peers, name, row["peerInterface"])
            if row["peerPort"] != matched["peerPort"]:
                raise ValueError("Unexpected peer probe port")
            local = ipaddress.IPv4Interface(row["localCIDR"])
            peer = ipaddress.IPv4Address(row["peerIP"])
            if not usable(row["localCIDR"]) or peer == local.ip or (peer not in local.network and not row.get("directRoute")):
                raise ValueError("Invalid optical IPv4 pair")
            if not 1500 <= row["mtu"] <= min(allowed[name]["mtu"], 9000):
                raise ValueError("Invalid probe MTU")
            if row["localCIDR"] not in allowed[name]["addresses"]:
                # Check the local host again at the mutation boundary.
                snapshot = self.kernel.snapshot()
                for link in snapshot["interfaces"]:
                    if link["name"] != name and any(ipaddress.IPv4Interface(a).network.overlaps(local.network)
                                                    for a in link["addresses"]):
                        raise ValueError("Optical subnet conflicts with an existing interface")
                for route in snapshot["routes"]:
                    network = ipaddress.IPv4Network(route["network"], strict=False)
                    if network.prefixlen and route["interface"] != name and network.overlaps(local.network):
                        raise ValueError("Optical subnet conflicts with an existing route")
        self.plan = plan
        self.configure_ipv4_arp_sysctl()
        for row in plan:
            name, cidr = row["interface"], row["localCIDR"]
            if cidr not in allowed[name]["addresses"]:
                self.kernel.check_address_free(name, cidr)
                change = {"kind": "address", "interface": name, "cidr": cidr}
                self.changes.append(change)
                self.write_journal()
                try:
                    self.kernel.address(name, cidr, True)
                except Exception:
                    self.changes.remove(change)
                    self.write_journal()
                    raise
            if row.get("directRoute"):
                self.ensure_route(row, row["mtu"])
            if (tmr_ready() or isinstance(self.kernel, Kernel)) and hasattr(self.kernel, "neighbor"):
                peer_mac = next((p["peerMac"] for p in peers if p["interface"] == name and p["peerInterface"] == row["peerInterface"]), "")
                if peer_mac:
                    try:
                        self.kernel.neighbor(name, row["peerIP"], peer_mac)
                    except OSError:
                        pass

    def ensure_route(self, row, mtu):
        previous = None
        previous_metric = 19371
        for route in self.kernel.snapshot()["routes"]:
            if route["network"] != row["peerIP"] + "/32":
                continue
            if route["interface"] != row["interface"]:
                raise ValueError("Optical peer conflicts with an existing host route")
            if 0 < route.get("mtu", 0) <= mtu:
                return
            if route.get("metric") not in (19370, 19371):
                raise ValueError("Optical peer has a host route managed by another application")
            previous = route["mtu"]
            previous_metric = route.get("metric", 19371)
        change = {"kind": "route", "interface": row["interface"], "peerIP": row["peerIP"], "mtu": mtu}
        if previous is not None:
            owned = previous_metric == 19370 or any(
                c["kind"] == "route" and c["interface"] == row["interface"] and c["peerIP"] == row["peerIP"]
                for c in self.changes)
            path = self.netplan / ("99-deepseek-v41-1017-tensorfold-zig-thor-tp2-auto-" + self.config["pair"] + "-" + row["interface"] + ".yaml")
            if path.exists() and path.read_text().startswith("# Managed by DeepSeek optical auto-repair\n# State: "):
                metadata = json.loads(base64.b64decode(path.read_text().splitlines()[1][len("# State: "):]))
                owned |= any(c["peerIP"] == row["peerIP"] and c["mtu"] == previous for c in metadata["routes"])
            if not owned:
                raise ValueError("Refusing to replace an optical route owned by another application")
            change.update({"kind": "replaceRoute", "previousMTU": previous, "previousMetric": previous_metric})
        self.changes.append(change)
        self.write_journal()
        try:
            if previous is not None and previous_metric != 19371:
                try:
                    self.kernel.route(row["interface"], row["peerIP"], previous, False, metric=previous_metric)
                except (OSError, TypeError):
                    pass
                self.kernel.route(row["interface"], row["peerIP"], mtu, True, replace=True)
            else:
                self.kernel.route(row["interface"], row["peerIP"], mtu, True, replace=previous is not None)
        except Exception:
            self.changes.remove(change)
            self.write_journal()
            raise

    def probe(self, row):
        # Repair path MTU before the bulk TCP probe, otherwise jumbo failures
        # could prevent reaching the fallback that would repair them.
        verified_mtu = None
        for mtu in dict.fromkeys([row["mtu"], 1500]):
            value = {"serial": self.config["serial"], "job": self.config["job"], "padding": ""}
            value["padding"] = "0" * (mtu - 28 - len(self.signed(value)))
            payload = self.signed(value)
            # Exact IPv4 packet size, including 20-byte IP and 8-byte UDP headers.
            payload = payload.ljust(mtu - 28, b" ")
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.settimeout(.8)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, row["interface"].encode() + b"\0")
                sock.setsockopt(socket.IPPROTO_IP, 10, 2)  # IP_MTU_DISCOVER / IP_PMTUDISC_DO
                sock.bind((str(ipaddress.IPv4Interface(row["localCIDR"]).ip), 0))
                try:
                    sock.sendto(payload, (row["peerIP"], row["peerPort"]))
                    response, source = sock.recvfrom(10000)
                except (OSError, TimeoutError):
                    continue
                if response == payload and source[0] == row["peerIP"]:
                    if mtu < row["mtu"]:
                        self.ensure_route(row, mtu)
                    verified_mtu = mtu
                    break
        if verified_mtu is None:
            raise RuntimeError("光口 MTU 数据包验证失败: " + row["interface"])
        request = self.signed({"serial": self.config["serial"], "job": self.config["job"], "probe": True})
        with socket.socket() as sock:
            sock.settimeout(2)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, row["interface"].encode() + b"\0")
            sock.bind((str(ipaddress.IPv4Interface(row["localCIDR"]).ip), 0))
            sock.connect((row["peerIP"], row["peerPort"]))
            sock.sendall(struct.pack("!I", len(request)) + request)
            response = receive(sock, 4)
            peer = self.decode(receive(sock, struct.unpack("!I", response)[0]))
            if peer.get("localIP") != row["peerIP"]:
                raise ValueError("TCP probe reached an unexpected address")
            data = os.urandom(65536)
            sock.sendall(data)
            if receive(sock, len(data)) != data:
                raise ValueError("TCP data verification failed")
        return {**row, "mtu": verified_mtu, "tcpVerified": True}

    def persist(self):
        if len(self.verified) != len(self.plan) or not self.plan:
            raise ValueError("Unverified network cannot be persisted")
        if self.persisted:
            return
        self.prepare_tcp_buffers()
        # Only this application's additions are saved. Existing NM/Netplan
        # profiles, default routes, DNS and management addresses are untouched.
        additions = {}
        for change in self.changes:
            if change["kind"] in ("address", "route", "replaceRoute", "mtu"):
                additions.setdefault(change["interface"], []).append(change)
        for name, changes in additions.items():
            path = self.netplan / ("99-deepseek-v41-1017-tensorfold-zig-thor-tp2-auto-" + self.config["pair"] + "-" + name + ".yaml")
            existing = path.read_bytes() if path.exists() else None
            marker = "# Managed by DeepSeek optical auto-repair\n"
            if existing is not None and not existing.startswith(marker.encode()):
                raise ValueError("Refusing to replace a Netplan file owned by another application")
            # Keep previously committed additions in the application-owned file.
            old = {"addresses": [], "routes": []}
            if existing:
                line = existing.decode().splitlines()[1]
                if not line.startswith("# State: "):
                    raise ValueError("Invalid application-owned Netplan state")
                old = json.loads(base64.b64decode(line[len("# State: "):]))
            addresses = sorted(set(old["addresses"] + [c["cidr"] for c in changes if c["kind"] == "address"]))
            mtu = next((c["requestedMTU"] for c in reversed(changes) if c["kind"] == "mtu"), old.get("mtu"))
            routes = {c["peerIP"]: c for c in old["routes"]}
            routes.update({c["peerIP"]: c for c in changes if c["kind"] in ("route", "replaceRoute")})
            routes = list(routes.values())
            metadata = base64.b64encode(json.dumps({"addresses": addresses, "routes": routes, "mtu": mtu}).encode()).decode()
            text = (marker + "# State: " + metadata + "\nnetwork:\n  version: 2\n  ethernets:\n    " + name + ":\n"
                    "      dhcp4: false\n      dhcp6: false\n"
                    "      networkmanager:\n        passthrough:\n          ethernet.cloned-mac-address: preserve\n")
            if mtu is not None:
                text += "      mtu: " + str(mtu) + "\n"
            if addresses:
                text += "      addresses:\n" + "".join("        - " + address + "\n" for address in addresses)
            if routes:
                text += "      routes:\n"
                for route in routes:
                    text += ("        - to: " + route["peerIP"] + "/32\n          scope: link\n"
                             "          metric: 19371\n          mtu: " + str(route["mtu"]) + "\n")
            self.saved_files[str(path)] = base64.b64encode(existing).decode() if existing is not None else None
            data = text.encode()
            self.file_hashes[str(path)] = hashlib.sha256(data).hexdigest()
            self.write_journal()
            atomic_write(path, data)
        if self.config.get("runtimeTuning"):
            self.persist_runtime_tuning()
        self.persisted = True

    def runtime_check(self):
        if not self.config.get("runtimeTuning"):
            raise ValueError("Runtime optical tuning was not authorized for this transaction")
        links = self.allowed()
        if len(links) != 4:
            raise ValueError("Four non-management Thor optical interfaces are required")
        rows = {}
        for name, link in links.items():
            fec = (Path(self.config["fecDir"]) / name).read_text().strip()
            napi = (Path(self.config["napiDir"]) / name).read_text().strip()
            if fec not in ("enabled", "disabled") or napi not in ("0", "1"):
                raise ValueError("Unsupported Thor FEC or NAPI control")
            rows[name] = {"fec": fec, "napi": napi, "up": link["up"], "carrier": link.get("carrier", True)}
        return rows

    def write_fec(self, name, state):
        path = Path(self.config["fecDir"]) / name
        path.write_text("enable\n" if state == "enabled" else "disable\n")
        if path.read_text().strip() != state:
            raise ValueError("Thor BASE-R FEC write was not applied")

    def tune_runtime(self, action):
        rows = self.runtime_check()
        if self.delegated_runtime_policy():
            if isinstance(self.kernel, Kernel):
                for name, row in rows.items():
                    if row["napi"] != "1":
                        (Path(self.config["napiDir"]) / name).write_text("1")
                        row["napi"] = "1"
            if any(row["napi"] != "1" or (row["fec"] != "enabled" and not (row["up"] and row.get("carrier") and isinstance(self.kernel, Kernel))) for row in rows.values()):
                raise ValueError("Delegated optical policy must enable FEC and threaded NAPI")
            return  # The administrator's policy owns NAPI and IRQ placement.
        for name, row in rows.items():
            if action == "runtime_down" and (row["fec"] != "enabled" or not row["up"]):
                # Preserve healthy carrier-up DAC links that already negotiated without FEC.
                if row["up"] and row.get("carrier") and isinstance(self.kernel, Kernel):
                    continue
                self.changes.append({"kind": "runtime-link", "interface": name, "previousUp": row["up"]})
                self.write_journal()
                if row["up"]: self.kernel.up(name, False)
            elif action == "runtime_set":
                if row["fec"] != "enabled" and not (row["up"] and row.get("carrier") and isinstance(self.kernel, Kernel)):
                    if row["up"]: raise ValueError("FEC changes require the optical interface down")
                    self.changes.append({"kind": "fec", "interface": name, "previousFEC": row["fec"]})
                    self.write_journal(); self.write_fec(name, "enabled")
                if row["napi"] != "1":
                    self.changes.append({"kind": "napi", "interface": name, "previousNAPI": row["napi"], "requestedNAPI": "1"})
                    self.write_journal()
                    path = Path(self.config["napiDir"]) / name; path.write_text("1")
                    if path.read_text().strip() != "1": raise ValueError("NAPI mode write was not applied")
            elif action == "runtime_up" and not row["up"]:
                self.kernel.up(name, True)
        if action == "runtime_up" and isinstance(self.kernel, Kernel):
            fec_changed = {c["interface"]: c["previousFEC"] for c in self.changes if c["kind"] == "fec"}
            if fec_changed:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    allowed = self.allowed()
                    if all(allowed.get(n, {}).get("carrier") for n in fec_changed):
                        break
                    time.sleep(0.2)
                allowed = self.allowed()
                for name, prev_fec in fec_changed.items():
                    if not allowed.get(name, {}).get("carrier") and prev_fec == "disabled":
                        self.kernel.up(name, False)
                        self.write_fec(name, "disabled")
                        self.kernel.up(name, True)

    def delegated_runtime_policy(self):
        # Recognize only the explicit system-policy delegate, together with
        # this application's marked companion files. Unknown scripts retain
        # the ordinary refusal; a matching filename alone grants no ownership.
        if not all(self.config.get(key) for key in
                   ("udevDir", "dispatcherDir", "legacyTuningDropInDir", "pair")):
            return False
        name = "99-tensorfold-zig-optical-" + self.config["pair"]
        irq = Path(self.config["udevDir"]) / (name + "-irq.sh")
        delegate = ("#!/bin/sh\n"
                    "# Delegate optical reinitialization to the validated project policy.\n"
                    "set -eu\n"
                    'case "${1:-}" in mgbe[0-3]_0) systemctl --no-block start nvethernet-throughput.service ;; esac\n').encode()
        marker = b"# Managed by TensorFold Zig optical transaction\n"
        companions = [(irq.with_name(name + ".rules"), marker),
                      (Path(self.config["dispatcherDir"]) / name, b"#!/bin/sh\n" + marker),
                      (Path(self.config["legacyTuningDropInDir"]) / "99-tensorfold-zig-optical.conf", marker)]
        return (irq.is_file() and irq.read_bytes() == delegate
                and all(path.is_file() and path.read_bytes().startswith(prefix)
                        for path, prefix in companions))

    def persist_runtime_tuning(self):
        rows = self.runtime_check()
        if self.delegated_runtime_policy():
            if any(row["napi"] != "1" or (row["fec"] != "enabled" and not (row["up"] and row.get("carrier") and isinstance(self.kernel, Kernel))) for row in rows.values()):
                raise ValueError("Delegated optical policy must enable FEC and threaded NAPI")
            return  # Preserve all four existing boot-policy files byte for byte.
        if any(r["napi"] != "1" or (r["fec"] != "enabled" and not (r["up"] and r.get("carrier") and isinstance(self.kernel, Kernel))) for r in rows.values()):
            raise ValueError("Cannot persist unverified runtime optical settings")
        marker = "# Managed by TensorFold Zig optical transaction\n"
        path = Path(self.config["udevDir"]) / ("99-tensorfold-zig-optical-" + self.config["pair"] + ".rules")
        previous = path.read_bytes() if path.exists() else None
        if previous is not None and not previous.startswith(marker.encode()):
            raise ValueError("Refusing to replace an unrelated udev rule")
        irq_path = path.with_name(path.stem + "-irq.sh")
        irq_script = marker + r"""#!/bin/sh
set -eu
port=$1
case "$port" in mgbe[0-3]_0) ;; *) exit 1 ;; esac
rail=${port#mgbe}; rail=${rail%_0}
cpus=$(awk 'BEGIN {FS=","} {for(i=1;i<=NF;i++){n=split($i,r,"-");hi=(n==2?r[2]:r[1]);for(c=r[1];c<=hi;c++)if(c>=1 && c<=5)print c}}' /sys/devices/system/cpu/online)
count=$(printf '%s\n' "$cpus" | awk 'NF{n++} END{print n+0}')
[ "$count" -gt 0 ] || exit 1
printf '1' > "/sys/class/net/$port/threaded"
rows=$(awk -v port="$port" '$NF ~ ("^" port "[.](vm[0-3]|common_irq)$") {gsub(":", "", $1);name=$NF;sub("^" port "[.]", "", name);print $1, name}' /proc/interrupts)
[ "$(printf '%s\n' "$rows" | awk 'NF{n++} END{print n+0}')" -eq 5 ] || exit 0
printf '%s\n' "$rows" | while read -r irq name; do
  case "$name" in vm[0-3]) q=${name#vm}; offset=$((rail * 4 + q)) ;; common_irq) offset=$((rail + 3)) ;; *) exit 1 ;; esac
  slot=$((offset % count + 1))
  cpu=$(printf '%s\n' "$cpus" | sed -n "${slot}p")
  printf '%s' "$cpu" > "/proc/irq/$irq/smp_affinity_list"
  [ "$(cat "/proc/irq/$irq/effective_affinity_list")" = "$cpu" ] || exit 1
done
"""
        text = marker
        for name in sorted(rows):
            if name not in [f"mgbe{i}_0" for i in range(4)]:
                raise ValueError("Unexpected optical interface for boot persistence")
            # Do not override per-port pcs_baser_fec in model udev rules; AI Pod owns
            # authoritative per-port BASE-R FEC policy across direct and switch fabrics.
            text += ('ACTION=="add", SUBSYSTEM=="net", KERNEL=="' + name + '", '
                     'ATTR{threaded}="1", '
                     'RUN+="/bin/sh /etc/udev/rules.d/' + irq_path.name + ' %k"\n')
        for target, data in [(irq_path, irq_script.encode()), (path, text.encode())]:
            previous = target.read_bytes() if target.exists() else None
            if previous is not None and not previous.startswith(marker.encode()):
                raise ValueError("Refusing to replace an unrelated optical boot file")
            self.saved_files[str(target)] = base64.b64encode(previous).decode() if previous is not None else None
            self.file_hashes[str(target)] = hashlib.sha256(data).hexdigest()
            self.write_journal(); atomic_write(target, data)
        # nvethernet resets threaded NAPI and requests its IRQs during open(),
        # after the udev add event. Reapply only these optical settings once NM
        # has activated the interface; keep early FEC setup in the udev rule.
        dispatcher = Path(self.config["dispatcherDir"]) / ("99-tensorfold-zig-optical-" + self.config["pair"])
        prefix = "#!/bin/sh\n" + marker
        script = prefix + r'''set -eu
[ "$#" -eq 2 ] || exit 0
case "$1:$2" in mgbe[0-3]_0:up|mgbe[0-3]_0:reapply|mgbe[0-3]_0:legacy-post) ;; *) exit 0 ;; esac
port=$1
if [ "$2" = legacy-post ]; then
  # The legacy service flaps links while setting coalescing. Its successful
  # exit does not mean carrier negotiation has completed. Unlike stale NM up
  # events, its ordered post-hook must wait and fail rather than silently skip.
  attempt=0
  while [ "$(cat "/sys/class/net/$port/operstate")" != up ]; do
    attempt=$((attempt + 1))
    [ "$attempt" -le 60 ] || { printf 'TensorFold Zig carrier wait failed for %s\n' "$port" >&2; exit 1; }
    sleep 0.5
  done
else
  [ "$(cat "/sys/class/net/$port/operstate")" = up ] || exit 0
fi
rail=${port#mgbe}; rail=${rail%_0}; cpu=$((4 + rail))
set -- $(awk -v port="$port" '$NF ~ ("^" port "[.](vm[0-3]|common_irq)$") {gsub(":", "", $1); print $1}' /proc/interrupts)
[ "$#" -eq 5 ] || { printf 'TensorFold Zig unexpected IRQ layout for %s\n' "$port" >&2; exit 1; }
/bin/sh /etc/udev/rules.d/IRQ_SCRIPT "$port"
printf 'TensorFold Zig restored %s NAPI and IRQ affinity\n' "$port" >&2
'''.replace('IRQ_SCRIPT', irq_path.name)
        previous = dispatcher.read_bytes() if dispatcher.exists() else None
        if previous is not None and (not previous.startswith(prefix.encode()) or dispatcher.stat().st_mode & 0o777 != 0o755):
            raise ValueError("Refusing to replace an unrelated NetworkManager dispatcher")
        data = script.encode()
        self.saved_files[str(dispatcher)] = base64.b64encode(previous).decode() if previous is not None else None
        self.file_hashes[str(dispatcher)] = hashlib.sha256(data).hexdigest()
        self.write_journal(); atomic_write(dispatcher, data, 0o755)

        # Existing target throughput tuning restarts nvethernet-fix after NM
        # activation. Preserve its other settings, then apply our owned policy.
        dropin = Path(self.config["legacyTuningDropInDir"]) / "99-tensorfold-zig-optical.conf"
        previous = dropin.read_bytes() if dropin.exists() else None
        if previous is not None and not previous.startswith(marker.encode()):
            raise ValueError("Refusing to replace an unrelated optical tuning drop-in")
        data = (marker + "[Service]\n" + "".join(
            "ExecStartPost=/etc/NetworkManager/dispatcher.d/" + dispatcher.name + " " + name + " legacy-post\n"
            for name in sorted(rows))).encode()
        self.saved_files[str(dropin)] = base64.b64encode(previous).decode() if previous is not None else None
        self.file_hashes[str(dropin)] = hashlib.sha256(data).hexdigest()
        self.write_journal(); atomic_write(dropin, data)

    def tcp_socket_limits(self):
        if not self.config.get("tcpSocketMaxBytes"):
            return {}
        root = Path(self.config["socketLimitsDir"])
        return {name: int((root / name).read_text().strip()) for name in ("rmem_max", "wmem_max")}

    def prepare_tcp_buffers(self):
        target = self.config.get("tcpSocketMaxBytes", 0)
        if not target:
            return
        if target != 16 * 1024 * 1024:
            raise ValueError("Unsupported native TCP socket buffer floor")
        root = Path(self.config["socketLimitsDir"])
        before = self.tcp_socket_limits()
        for name, value in before.items():
            if value < target:
                self.changes.append({"kind": "socket-buffer", "name": name,
                                     "previousValue": value, "requestedValue": target})
                self.write_journal()
                (root / name).write_text(str(target))
        current = self.tcp_socket_limits()
        if any(value < target for value in current.values()):
            raise RuntimeError("Native TCP socket buffer floor was not applied")
        path = Path(self.config["sysctlDir"]) / "99-deepseek-v41-1017-tensorfold-zig-thor-tp2-tcp-buffers.conf"
        if not any(value < target for value in before.values()) and not path.exists():
            return  # Preserve larger administrator-managed settings.
        marker = b"# Managed by DeepSeek optical auto-repair: TCP buffer floor\n"
        previous = path.read_bytes() if path.exists() else None
        if previous is not None and not previous.startswith(marker):
            raise ValueError("Refusing to replace a TCP buffer file owned by another application")
        data = marker + "".join("net.core." + name + " = " + str(value) + "\n" for name, value in current.items()).encode()
        self.saved_files[str(path)] = base64.b64encode(previous).decode() if previous is not None else None
        self.file_hashes[str(path)] = hashlib.sha256(data).hexdigest()
        self.write_journal()
        atomic_write(path, data)

    def restore_files(self, files, hashes):
        for name, before in files.items():
            path = Path(name)
            netplan_owned = path.parent == self.netplan and path.name.startswith("99-deepseek-v41-1017-tensorfold-zig-thor-tp2-auto-")
            socket_owned = bool(self.config.get("tcpSocketMaxBytes")) and path == Path(self.config["sysctlDir"]) / "99-deepseek-v41-1017-tensorfold-zig-thor-tp2-tcp-buffers.conf"
            udev_owned = bool(self.config.get("udevDir")) and path.parent == Path(self.config["udevDir"]) and path.name in ["99-tensorfold-zig-optical-" + self.config["pair"] + suffix for suffix in [".rules", "-irq.sh"]]
            dispatcher_owned = bool(self.config.get("dispatcherDir")) and path == Path(self.config["dispatcherDir"]) / ("99-tensorfold-zig-optical-" + self.config["pair"])
            dropin_owned = bool(self.config.get("legacyTuningDropInDir")) and path == Path(self.config["legacyTuningDropInDir"]) / "99-tensorfold-zig-optical.conf"
            if not (netplan_owned or socket_owned or udev_owned or dispatcher_owned or dropin_owned):
                raise ValueError("Invalid rollback path")
            if path.exists():
                current = path.read_bytes()
                # A crash may happen after journaling but before the file write.
                if before is not None and current == base64.b64decode(before):
                    continue
                if hashlib.sha256(current).hexdigest() != hashes.get(name):
                    raise RuntimeError("Netplan file changed externally; rollback will not overwrite it")
            if before is None:
                path.unlink(missing_ok=True)
            else:
                atomic_write(path, base64.b64decode(before), 0o755 if dispatcher_owned else 0o600)

    def undo(self, changes):
        errors = []
        for row in reversed(changes):
            if row["kind"] == "socket-buffer":
                if row["name"] not in ("rmem_max", "wmem_max"):
                    raise ValueError("Invalid socket buffer rollback key")
                path = Path(self.config["socketLimitsDir"]) / row["name"]
                current = int(path.read_text().strip())
                if current == row["requestedValue"]:
                    path.write_text(str(row["previousValue"]))
                elif current != row["previousValue"]:
                    errors.append("TCP buffer limit changed outside this transaction")
                continue
            if row["kind"] == "irq":
                root = Path(self.config["irqRoot"])
                path = root / row["irq"] / "smp_affinity_list"
                current = path.read_text().strip()
                if current == row["requestedAffinity"]:
                    path.write_text(row["previousAffinity"])
                elif current != row["previousAffinity"]:
                    errors.append("Optical IRQ affinity changed outside this transaction")
                continue
            if not IFACE.fullmatch(row["interface"]):
                raise ValueError("Invalid rollback interface")
            try:
                if row["kind"] in ("runtime-link", "fec", "napi"):
                    link = self.allowed().get(row["interface"])
                    if link is None: raise ValueError("Protected runtime tuning rollback interface")
                    if row["kind"] == "runtime-link":
                        self.kernel.up(row["interface"], row["previousUp"])
                    elif row["kind"] == "fec":
                        self.kernel.up(row["interface"], False)
                        self.write_fec(row["interface"], row["previousFEC"])
                    else:
                        path = Path(self.config["napiDir"]) / row["interface"]
                        current = path.read_text().strip()
                        if current == row.get("requestedNAPI", "0"):
                            path.write_text(row["previousNAPI"])
                        elif current != row["previousNAPI"]:
                            errors.append("Optical NAPI mode changed outside this transaction")
                elif row["kind"] == "mtu":
                    link = self.allowed().get(row["interface"])
                    if link is None:
                        raise ValueError("Invalid or protected optical rollback interface")
                    if link["mtu"] != row["previousMTU"]:
                        self.set_effective_mtu(row["interface"], row["previousMTU"])
                    link = self.allowed()[row["interface"]]
                    if link["up"] != row["previousUp"]:
                        self.kernel.up(row["interface"], row["previousUp"])
                elif row["kind"] == "address":
                    self.kernel.address(row["interface"], row["cidr"], False)
                elif row["kind"] == "route":
                    self.kernel.route(row["interface"], row["peerIP"], row["mtu"], False)
                elif row["kind"] == "replaceRoute":
                    self.kernel.route(row["interface"], row["peerIP"], row["previousMTU"], True, replace=True)
                elif row["kind"] == "up":
                    link = self.allowed().get(row["interface"])
                    if link and sorted(link["addresses"]) == sorted(row.get("addresses", [])):
                        self.kernel.up(row["interface"], False)
            except OSError as error:
                if error.errno not in (errno.EADDRNOTAVAIL, errno.ESRCH, errno.ENODEV):
                    errors.append(str(error))
        if errors:
            raise RuntimeError("Rollback failed: " + "; ".join(errors))

    def pin_optical_irqs(self):
        if not self.config.get("irqAffinity") or self.delegated_runtime_policy():
            return
        import re
        root = Path(self.config["irqRoot"])
        online = Path(self.config.get("onlineCPUPath", "/sys/devices/system/cpu/online")).read_text().strip()
        cpus = []
        for group in online.split(","):
            limits = group.split("-")
            if len(limits) > 2 or not all(x.isdigit() for x in limits):
                raise ValueError("Invalid online CPU mask")
            first, last = int(limits[0]), int(limits[-1])
            if first > last or last > 4095:
                raise ValueError("Invalid online CPU range")
            cpus.extend(cpu for cpu in range(first, last + 1) if cpu != 0)
        if not cpus or len(set(cpus)) != len(cpus):
            raise ValueError("An unambiguous online CPU other than CPU0 is required")
        rows = []
        for line in Path(self.config["interruptsPath"]).read_text().splitlines():
            match = re.search(r'^\s*(\d+):.*\b(mgbe([0-3])_0\.(vm[0-3]|common_irq))\s*$', line)
            if match:
                number, name, rail, queue = match.groups()
                offset = int(rail) * 4 + int(queue[2:]) if queue.startswith("vm") else int(rail) + 3
                rows.append((number, name, str(cpus[offset % len(cpus)])))
        if len(rows) != 20:
            raise ValueError("The validated Thor optical IRQ layout is unavailable")
        for number, name, target in rows:
            path = root / number / "smp_affinity_list"
            before = path.read_text().strip()
            if before != target:
                self.changes.append({"kind": "irq", "irq": number, "name": name,
                                     "previousAffinity": before, "requestedAffinity": target})
                self.write_journal()
                path.write_text(target)
            if path.read_text().strip() != target or (root/number/"effective_affinity_list").read_text().strip() != target:
                raise ValueError("The optical IRQ CPU placement was not applied")

    def rollback(self):
        self.undo(self.changes)
        self.restore_files(self.saved_files, self.file_hashes)
        self.changes = []
        self.saved_files = {}
        self.file_hashes = {}
        self.finished = True
        self.write_journal()

    def action(self, value):
        with self.lock:
            action = value["action"]
            if action in ("runtime_check", "runtime_down", "runtime_set", "runtime_up"):
                self.tune_runtime(action)
                return self.snapshot()
            if action == "snapshot":
                for raw_mac in (value.get("peerMacs") or []):
                    cleaned = str(raw_mac).replace(":", "").strip()
                    if len(cleaned) == 12:
                        try:
                            mb = bytes.fromhex(cleaned)
                            if mb not in self.hint_macs:
                                self.hint_macs.append(mb)
                        except ValueError:
                            pass
                return self.snapshot()
            if action == "reset_discovery":
                if self.plan:
                    raise ValueError("Cannot reset optical discovery after applying a plan")
                self.peers.clear()
            elif action == "rollback":
                self.rollback()
            elif action == "repair_mtu":
                self.repair_mtu(value["links"], value["mtu"])
            elif action == "apply":
                self.apply(value["plan"])
            elif action == "verify":
                row = self.plan[value["index"]]
                if not any(r["interface"] == row["interface"] for r in self.verified):
                    self.verified.append(self.probe(row))
            elif action == "persist":
                self.persist()
                self.pin_optical_irqs()
            elif action == "finish":
                if not self.persisted:
                    raise ValueError("Network transaction has not been persisted")
                self.finished = True
                self.write_journal()
            else:
                raise ValueError("Unknown network action")
            return self.snapshot()


def receive(sock, size):
    if not 0 <= size <= 65536:
        raise ValueError("Invalid probe length")
    result = bytearray()
    while len(result) < size:
        chunk = sock.recv(size - len(result))
        if not chunk:
            raise EOFError("Incomplete optical probe")
        result.extend(chunk)
    return bytes(result)


def serve(config):
    tx = Transaction(config)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Signed request URLs are never logged.

        def do_GET(self):
            try:
                path = urlsplit(self.path)
                if path.path == "/health":
                    result = {"ok": True}
                elif path.path.startswith("/action/"):
                    encoded = path.path[len("/action/"):]
                    query = parse_qs(path.query)
                    stamp = query["time"][0]
                    signature = query["sig"][0]
                    expected = hmac.new(tx.secret, (stamp + ":" + encoded).encode(), hashlib.sha256).hexdigest()
                    if abs(time.time() - int(stamp)) > 120 or not hmac.compare_digest(signature, expected):
                        raise ValueError("Invalid network action signature")
                    value = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
                    result = tx.action(value)
                else:
                    raise ValueError("Unknown endpoint")
                result = {"ok": True, **result}
            except Exception as error:
                result = {"ok": False, "error": str(error)}
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    class Server(ThreadingHTTPServer):
        def get_request(self):
            sock, address = super().get_request()
            sock.settimeout(3)
            return sock, address

    # HTTP management and TCP optical probes share one port. A four-byte probe
    # length starts with zero, unlike an HTTP request method.
    class Multiplexer(Server):
        def finish_request(self, sock, address):
            if sock.recv(1, socket.MSG_PEEK) != b"\0":
                return super().finish_request(sock, address)
            try:
                tx.decode(receive(sock, struct.unpack("!I", receive(sock, 4))[0]))
                response = tx.signed({"serial": config["serial"], "job": config["job"],
                                      "localIP": sock.getsockname()[0]})
                sock.sendall(struct.pack("!I", len(response)) + response)
                sock.sendall(receive(sock, 65536))
            except (OSError, ValueError, EOFError):
                pass

    server = Multiplexer(("0.0.0.0", config["port"]), Handler)
    try:
        tx.start_discovery()
    except Exception:
        tx.rollback()
        server.server_close()
        raise

    def udp():
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("0.0.0.0", config["port"]))
            sock.setsockopt(socket.IPPROTO_IP, 8, 1)  # IP_PKTINFO
            sock.setsockopt(socket.IPPROTO_IP, 10, 2)
            sock.settimeout(.5)
            while not tx.stop.is_set():
                try:
                    data, ancillary, _, address = sock.recvmsg(10000, 128)
                    # Padding is outside the signature and carries no commands.
                    tx.decode(data.rstrip(b" "))
                    sock.sendmsg([data], ancillary, 0, address)
                except (OSError, ValueError):
                    continue

    threading.Thread(target=udp, daemon=True).start()

    def terminate(*_):
        tx.stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)

    def watchdog():
        if not tx.stop.wait(config.get("lifetime", 240)):
            terminate()

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        server.serve_forever(poll_interval=.2)
    finally:
        with tx.lock:
            if not tx.finished:
                tx.rollback()
        tx.stop.set()
        server.server_close()


if __name__ == "__main__":
    serve(json.loads(os.environ.get("QWEN4_BF16_NETWORK_CONFIG") or os.environ["DSV41_NETWORK_CONFIG"]))
