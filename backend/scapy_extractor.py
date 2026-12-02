"""Task 3: Real-Time Scapy Network Flow Feature Extractor & Platform Detector.

Can be run both standalone via CLI (`python -m backend.scapy_extractor --mode live`)
and controlled interactively from the Flask web UI (supporting live Scapy sniffing
when privileges/pcap are available, as well as real Scapy packet crafting/replay for
cross-platform testing without Npcap/root).
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
from scapy.all import IP, TCP, UDP, Ether, Raw, conf, sniff  # type: ignore

conf.verb = 0  # Suppress noisy Scapy routing warnings during packet crafting

from backend.feature_catalog import FEATURE_MAP, LINUX_FEATURES, PI_FEATURES

BASE_DIR = Path(__file__).resolve().parent.parent
CAPTURED_DIR = BASE_DIR / "data" / "captured"
CAPTURED_DIR.mkdir(parents=True, exist_ok=True)


def detect_hardware_platform() -> Dict[str, Any]:
    """Detect whether execution environment is a Raspberry Pi, Linux Server, or Dev Host."""
    sys_name = platform.system()
    machine = platform.machine().lower()
    model_str = ""
    cpu_info = ""

    device_tree_model = Path("/proc/device-tree/model")
    if device_tree_model.exists():
        try:
            model_str = device_tree_model.read_text(errors="ignore").strip("\x00\n ")
        except OSError:
            pass

    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        try:
            cpu_info = cpuinfo_path.read_text(errors="ignore")
        except OSError:
            pass

    is_pi = (
        "raspberry pi" in model_str.lower()
        or "raspberry pi" in cpu_info.lower()
        or "bcm27" in cpu_info.lower()
        or "bcm28" in cpu_info.lower()
    )

    if is_pi:
        detected = "pi"
        label = f"Raspberry Pi ({model_str or machine})"
    elif sys_name == "Linux":
        detected = "linux"
        label = f"Linux Server ({machine})"
    else:
        # Windows / macOS dev workstation defaults to Linux Server profile unless user switches
        detected = "linux"
        label = f"{sys_name} Host ({machine}) -> Linux Server Profile"

    return {
        "os": sys_name,
        "arch": machine,
        "detected_platform": detected,
        "display_label": label,
        "cpu_count": os.cpu_count() or 1,
        "feature_count": len(PI_FEATURES if detected == "pi" else LINUX_FEATURES),
    }


@dataclass
class FlowAccumulator:
    """Tracks directional packets and running statistics for a single 5-tuple flow."""

    initiator_ip: str
    responder_ip: str
    dst_port: int
    protocol: int
    first_ts: float
    last_ts: float
    fwd_timestamps: List[float] = field(default_factory=list)
    all_timestamps: List[float] = field(default_factory=list)
    fwd_lengths: List[int] = field(default_factory=list)
    bwd_lengths: List[int] = field(default_factory=list)
    fwd_hdr_bytes: int = 0
    bwd_hdr_bytes: int = 0
    fin_cnt: int = 0
    syn_cnt: int = 0
    rst_cnt: int = 0
    psh_cnt: int = 0
    ack_cnt: int = 0
    urg_cnt: int = 0
    fwd_psh_cnt: int = 0
    fwd_urg_cnt: int = 0
    init_win_fwd: int = -1
    init_win_bwd: int = -1
    act_data_pkt_fwd: int = 0
    min_seg_size_fwd: Optional[int] = None

    def update(self, pkt: Any, ts: float) -> None:
        if not pkt.haslayer(IP):
            return
        ip = pkt[IP]
        pkt_len = len(pkt)
        is_fwd = ip.src == self.initiator_ip

        self.last_ts = max(self.last_ts, ts)
        self.all_timestamps.append(ts)

        ip_hdr = int(getattr(ip, "ihl", 5) or 5) * 4
        l4_hdr = 0
        payload_len = 0

        if pkt.haslayer(TCP):
            tcp = pkt[TCP]
            l4_hdr = int(getattr(tcp, "dataofs", 5) or 5) * 4
            flags = int(tcp.flags)
            payload_len = len(tcp.payload)
            if flags & 0x01:
                self.fin_cnt += 1
            if flags & 0x02:
                self.syn_cnt += 1
            if flags & 0x04:
                self.rst_cnt += 1
            if flags & 0x08:
                self.psh_cnt += 1
                if is_fwd:
                    self.fwd_psh_cnt += 1
            if flags & 0x10:
                self.ack_cnt += 1
            if flags & 0x20:
                self.urg_cnt += 1
                if is_fwd:
                    self.fwd_urg_cnt += 1

            if is_fwd:
                if self.init_win_fwd == -1:
                    self.init_win_fwd = int(tcp.window)
                if payload_len > 0:
                    self.act_data_pkt_fwd += 1
                if self.min_seg_size_fwd is None or l4_hdr < self.min_seg_size_fwd:
                    self.min_seg_size_fwd = l4_hdr
            else:
                if self.init_win_bwd == -1:
                    self.init_win_bwd = int(tcp.window)
        elif pkt.haslayer(UDP):
            l4_hdr = 8

        if is_fwd:
            self.fwd_lengths.append(pkt_len)
            self.fwd_timestamps.append(ts)
            self.fwd_hdr_bytes += ip_hdr + l4_hdr
        else:
            self.bwd_lengths.append(pkt_len)
            self.bwd_hdr_bytes += ip_hdr + l4_hdr

    def to_feature_dict(self, target_platform: str) -> Dict[str, Any]:
        """Extract exact Task 2 feature subset for 'linux' or 'pi'."""
        dur_s = max(self.last_ts - self.first_ts, 1e-6)
        dur_us = int(round((self.last_ts - self.first_ts) * 1_000_000))

        fwd_cnt = len(self.fwd_lengths)
        bwd_cnt = len(self.bwd_lengths)
        tot_cnt = max(fwd_cnt + bwd_cnt, 1)

        fwd_sum = sum(self.fwd_lengths)
        bwd_sum = sum(self.bwd_lengths)
        all_lengths = self.fwd_lengths + self.bwd_lengths

        fwd_max = max(self.fwd_lengths) if self.fwd_lengths else 0
        fwd_min = min(self.fwd_lengths) if self.fwd_lengths else 0
        min_len = min(all_lengths) if all_lengths else 0
        max_len = max(all_lengths) if all_lengths else 0
        mean_len = round((fwd_sum + bwd_sum) / tot_cnt, 4)

        full_values: Dict[str, Any] = {
            "Destination Port": self.dst_port,
            "Flow Duration": dur_us,
            "Total Fwd Packets": fwd_cnt,
            "Total Backward Packets": bwd_cnt,
            "Total Length of Fwd Packets": fwd_sum,
            "Total Length of Bwd Packets": bwd_sum,
            "Fwd Packet Length Max": fwd_max,
            "Fwd Packet Length Min": fwd_min,
            "Flow Bytes/s": round((fwd_sum + bwd_sum) / dur_s, 4),
            "Flow Packets/s": round(tot_cnt / dur_s, 4),
            "Fwd Header Length": self.fwd_hdr_bytes,
            "Min Packet Length": min_len,
            "Max Packet Length": max_len,
            "Packet Length Mean": mean_len,
            "FIN Flag Count": self.fin_cnt,
            "SYN Flag Count": self.syn_cnt,
            "RST Flag Count": self.rst_cnt,
            "PSH Flag Count": self.psh_cnt,
            "ACK Flag Count": self.ack_cnt,
            "Init_Win_bytes_forward": self.init_win_fwd,
        }

        if target_platform == "linux":
            fwd_arr = np.array(self.fwd_lengths, dtype=np.float64)
            bwd_arr = np.array(self.bwd_lengths, dtype=np.float64)
            all_arr = np.array(all_lengths, dtype=np.float64)

            all_ts = np.sort(np.array(self.all_timestamps, dtype=np.float64)) * 1_000_000.0
            iats = np.diff(all_ts) if len(all_ts) > 1 else np.array([0.0])
            fwd_ts = np.sort(np.array(self.fwd_timestamps, dtype=np.float64)) * 1_000_000.0
            fwd_iats = np.diff(fwd_ts) if len(fwd_ts) > 1 else np.array([0.0])

            full_values.update(
                {
                    "Fwd Packet Length Mean": round(float(fwd_arr.mean()), 4) if len(fwd_arr) else 0.0,
                    "Fwd Packet Length Std": round(float(fwd_arr.std()), 4) if len(fwd_arr) > 1 else 0.0,
                    "Bwd Packet Length Max": int(bwd_arr.max()) if len(bwd_arr) else 0,
                    "Bwd Packet Length Min": int(bwd_arr.min()) if len(bwd_arr) else 0,
                    "Bwd Packet Length Mean": round(float(bwd_arr.mean()), 4) if len(bwd_arr) else 0.0,
                    "Bwd Packet Length Std": round(float(bwd_arr.std()), 4) if len(bwd_arr) > 1 else 0.0,
                    "Flow IAT Mean": round(float(iats.mean()), 4),
                    "Flow IAT Std": round(float(iats.std()), 4) if len(iats) > 1 else 0.0,
                    "Flow IAT Max": int(round(float(iats.max()))),
                    "Flow IAT Min": int(round(float(iats.min()))),
                    "Fwd IAT Total": int(round(float(fwd_iats.sum()))),
                    "Fwd IAT Mean": round(float(fwd_iats.mean()), 4),
                    "Fwd IAT Max": int(round(float(fwd_iats.max()))),
                    "Fwd IAT Min": int(round(float(fwd_iats.min()))),
                    "Fwd PSH Flags": self.fwd_psh_cnt,
                    "Fwd URG Flags": self.fwd_urg_cnt,
                    "Bwd Header Length": self.bwd_hdr_bytes,
                    "Fwd Packets/s": round(fwd_cnt / dur_s, 4),
                    "Bwd Packets/s": round(bwd_cnt / dur_s, 4),
                    "Packet Length Std": round(float(all_arr.std()), 4) if len(all_arr) > 1 else 0.0,
                    "URG Flag Count": self.urg_cnt,
                    "Down/Up Ratio": round(bwd_cnt / max(fwd_cnt, 1), 4),
                    "Average Packet Size": mean_len,
                    "Init_Win_bytes_backward": self.init_win_bwd,
                    "act_data_pkt_fwd": self.act_data_pkt_fwd,
                    "min_seg_size_forward": self.min_seg_size_fwd or 0,
                }
            )
            cols = LINUX_FEATURES
        else:
            cols = PI_FEATURES

        return {c: full_values.get(c, 0) for c in cols}


def _build_scapy_demo_flow(profile: str) -> Tuple[List[Any], str]:
    """Craft real Scapy Ether/IP/TCP packets representing realistic benign or attack flows."""
    base_t = time.time()
    src_ip = f"192.168.1.{random.randint(10, 200)}"
    dst_ip = "10.0.0.50"
    sport = random.randint(20000, 60000)
    pkts: List[Any] = []

    if profile == "PortScan":
        dport = random.choice([21, 22, 23, 80, 443, 3306, 8080])
        p1 = Ether() / IP(src=src_ip, dst=dst_ip) / TCP(sport=sport, dport=dport, flags="S", window=1024)
        p1.time = base_t
        p2 = Ether() / IP(src=dst_ip, dst=src_ip) / TCP(sport=dport, dport=sport, flags="RA", window=0)
        p2.time = base_t + random.uniform(0.0002, 0.0012)
        pkts = [p1, p2]
    elif profile == "DoS_SYN_Flood":
        dport = 80
        for i in range(random.randint(6, 12)):
            p = Ether() / IP(src=src_ip, dst=dst_ip) / TCP(sport=sport, dport=dport, flags="S", window=512)
            p.time = base_t + i * random.uniform(0.0001, 0.0005)
            pkts.append(p)
    elif profile == "SSH_BruteForce":
        dport = 22
        for i in range(6):
            is_fwd = i % 2 == 0
            s, d = (src_ip, dst_ip) if is_fwd else (dst_ip, src_ip)
            sp, dp = (sport, dport) if is_fwd else (dport, sport)
            flg = "S" if i == 0 else ("SA" if i == 1 else "PA")
            payload = Raw(b"SSH-2.0-OpenSSH_probe" * random.randint(1, 3)) if i >= 2 else b""
            p = Ether() / IP(src=s, dst=d) / TCP(sport=sp, dport=dp, flags=flg, window=29200) / payload
            p.time = base_t + i * random.uniform(0.008, 0.025)
            pkts.append(p)
    else:  # BENIGN HTTP/HTTPS
        dport = random.choice([80, 443])
        p_syn = Ether() / IP(src=src_ip, dst=dst_ip) / TCP(sport=sport, dport=dport, flags="S", window=64240)
        p_syn.time = base_t
        p_sa = Ether() / IP(src=dst_ip, dst=src_ip) / TCP(sport=dport, dport=sport, flags="SA", window=29200)
        p_sa.time = base_t + 0.004
        p_req = Ether() / IP(src=src_ip, dst=dst_ip) / TCP(sport=sport, dport=dport, flags="PA", window=64240) / Raw(b"GET /index.html HTTP/1.1\r\nHost: app.local\r\n\r\n")
        p_req.time = base_t + 0.007
        p_resp = Ether() / IP(src=dst_ip, dst=src_ip) / TCP(sport=dport, dport=sport, flags="PA", window=29200) / Raw(b"HTTP/1.1 200 OK\r\nContent-Length: 512\r\n" + b"A" * 420)
        p_resp.time = base_t + 0.022
        p_fin = Ether() / IP(src=src_ip, dst=dst_ip) / TCP(sport=sport, dport=dport, flags="FA", window=64240)
        p_fin.time = base_t + 0.035
        pkts = [p_syn, p_sa, p_req, p_resp, p_fin]

    return pkts, f"{src_ip}:{sport} -> {dst_ip}:{pkts[0][TCP].dport}"


class RealTimeScapyExtractor:
    """Thread-safe Scapy flow extractor with live sniff and Scapy packet-craft replay modes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        hw = detect_hardware_platform()
        self.platform: str = hw["detected_platform"]
        self.mode: str = "scapy_replay"
        self.iface: Optional[str] = None
        self.csv_path: Path = CAPTURED_DIR / f"flows_{self.platform}.csv"

        self.packets_seen: int = 0
        self.flows_logged: int = 0
        self.last_error: Optional[str] = None
        self.recent_flows: Deque[Dict[str, Any]] = deque(maxlen=60)
        self.active_flows: Dict[Tuple[str, str, int, int, int], FlowAccumulator] = {}

    def _flow_key(self, pkt: Any) -> Optional[Tuple[Tuple[str, str, int, int, int], int]]:
        if not pkt.haslayer(IP):
            return None
        ip = pkt[IP]
        if pkt.haslayer(TCP):
            sport, dport, proto = int(pkt[TCP].sport), int(pkt[TCP].dport), 6
        elif pkt.haslayer(UDP):
            sport, dport, proto = int(pkt[UDP].sport), int(pkt[UDP].dport), 17
        else:
            return None

        ep1 = (ip.src, sport)
        ep2 = (ip.dst, dport)
        ordered = (ep1, ep2) if ep1 <= ep2 else (ep2, ep1)
        return (ordered[0][0], ordered[1][0], ordered[0][1], ordered[1][1], proto), dport

    def _process_packet(self, pkt: Any, ts_override: Optional[float] = None) -> None:
        key_info = self._flow_key(pkt)
        if key_info is None:
            return
        key, dport = key_info
        ts = float(ts_override if ts_override is not None else getattr(pkt, "time", time.time()))
        ip = pkt[IP]

        with self._lock:
            self.packets_seen += 1
            if key not in self.active_flows:
                self.active_flows[key] = FlowAccumulator(
                    initiator_ip=ip.src,
                    responder_ip=ip.dst,
                    dst_port=dport,
                    protocol=key[4],
                    first_ts=ts,
                    last_ts=ts,
                )
            self.active_flows[key].update(pkt, ts)

    def _flush_flow(self, flow: FlowAccumulator, flow_label: str) -> Dict[str, Any]:
        feats = flow.to_feature_dict(self.platform)
        cols = LINUX_FEATURES if self.platform == "linux" else PI_FEATURES
        csv_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            if not csv_exists:
                writer.writeheader()
            writer.writerow(feats)

        record = {
            "timestamp": time.strftime("%H:%M:%S"),
            "flow_id": flow_label,
            "platform": self.platform,
            "feature_count": len(cols),
            "features": feats,
        }
        with self._lock:
            self.flows_logged += 1
            self.recent_flows.appendleft(record)
        return record

    def _flush_expired_flows(self, timeout_s: float = 2.0) -> None:
        now = time.time()
        expired: List[Tuple[Tuple[str, str, int, int, int], FlowAccumulator]] = []
        with self._lock:
            for k, acc in list(self.active_flows.items()):
                if now - acc.last_ts >= timeout_s or len(acc.all_timestamps) >= 25:
                    expired.append((k, self.active_flows.pop(k)))
        for k, acc in expired:
            self._flush_flow(acc, f"{acc.initiator_ip} -> {acc.responder_ip}:{acc.dst_port}")

    def _worker_loop(self) -> None:
        profiles = ["BENIGN", "BENIGN", "BENIGN", "PortScan", "DoS_SYN_Flood", "SSH_BruteForce"]
        try:
            if self.mode == "live_sniff":
                while not self._stop_event.is_set():
                    sniff(
                        iface=self.iface or None,
                        prn=lambda p: self._process_packet(p),
                        store=False,
                        timeout=1.5,
                    )
                    self._flush_expired_flows(timeout_s=1.5)
            else:
                while not self._stop_event.is_set():
                    prof = random.choice(profiles)
                    pkts, flow_label = _build_scapy_demo_flow(prof)
                    acc = FlowAccumulator(
                        initiator_ip=pkts[0][IP].src,
                        responder_ip=pkts[0][IP].dst,
                        dst_port=int(pkts[0][TCP].dport),
                        protocol=6,
                        first_ts=float(pkts[0].time),
                        last_ts=float(pkts[0].time),
                    )
                    for pkt in pkts:
                        with self._lock:
                            self.packets_seen += 1
                        acc.update(pkt, float(pkt.time))
                    self._flush_flow(acc, f"{flow_label} [{prof}]")
                    self._stop_event.wait(0.85)
        except Exception as exc:
            with self._lock:
                self.last_error = f"Capture error ({self.mode}): {exc}"
                self._running = False
        finally:
            with self._lock:
                self._running = False

    def start(self, target_platform: Optional[str] = None, mode: str = "scapy_replay", iface: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if self._running:
                return self.status()
            if target_platform in ("linux", "pi"):
                self.platform = target_platform
            self.mode = mode if mode in ("live_sniff", "scapy_replay") else "scapy_replay"
            self.iface = iface
            self.csv_path = CAPTURED_DIR / f"flows_{self.platform}.csv"
            self.last_error = None
            self._stop_event.clear()
            self._running = True
            self._thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._thread.start()
        return self.status()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._flush_expired_flows(timeout_s=0.0)
        with self._lock:
            self._running = False
        return self.status()

    def clear_logs(self) -> Dict[str, Any]:
        with self._lock:
            self.packets_seen = 0
            self.flows_logged = 0
            self.recent_flows.clear()
            self.active_flows.clear()
            self.last_error = None
        for p in CAPTURED_DIR.glob("flows_*.csv"):
            try:
                p.unlink()
            except OSError:
                pass
        return self.status()

    def status(self) -> Dict[str, Any]:
        hw = detect_hardware_platform()
        with self._lock:
            csv_rows = 0
            if self.csv_path.exists():
                with open(self.csv_path, "r", encoding="utf-8", errors="ignore") as fh:
                    csv_rows = max(0, sum(1 for _ in fh) - 1)
            return {
                "running": self._running,
                "platform": self.platform,
                "mode": self.mode,
                "iface": self.iface or "default",
                "hardware": hw,
                "packets_seen": self.packets_seen,
                "flows_logged": self.flows_logged,
                "csv_path": str(self.csv_path),
                "csv_rows": csv_rows,
                "last_error": self.last_error,
                "feature_columns": LINUX_FEATURES if self.platform == "linux" else PI_FEATURES,
                "recent_flows": list(self.recent_flows),
            }


EXTRACTOR = RealTimeScapyExtractor()


def run_validation_snippet_demo(feature_name: str) -> Dict[str, Any]:
    """Run a live Scapy packet validation test for any Task 2 feature."""
    if feature_name not in FEATURE_MAP:
        return {"ok": False, "error": f"Unknown feature: {feature_name}"}

    meta = FEATURE_MAP[feature_name]
    pkts, flow_label = _build_scapy_demo_flow("BENIGN")
    acc = FlowAccumulator(
        initiator_ip=pkts[0][IP].src,
        responder_ip=pkts[0][IP].dst,
        dst_port=int(pkts[0][TCP].dport),
        protocol=6,
        first_ts=float(pkts[0].time),
        last_ts=float(pkts[0].time),
    )
    for pkt in pkts:
        acc.update(pkt, float(pkt.time))

    if meta["linux_computable"]:
        extracted = acc.to_feature_dict("linux").get(feature_name)
    elif meta["pi_computable"]:
        extracted = acc.to_feature_dict("pi").get(feature_name)
    else:
        extracted = "Excluded from real-time Scapy extraction (see reason)"

    return {
        "ok": True,
        "feature": feature_name,
        "test_flow": flow_label,
        "packets_inspected": len(pkts),
        "linux_computable": meta["linux_computable"],
        "pi_computable": meta["pi_computable"],
        "extracted_value": extracted,
        "snippet": meta["validation_snippet"],
    }


def main() -> None:
    """CLI entrypoint for standalone Task 3 Scapy extraction."""
    parser = argparse.ArgumentParser(description="Real-Time Scapy Intrusion Feature Extractor")
    parser.add_argument("--platform", choices=["auto", "linux", "pi"], default="auto")
    parser.add_argument("--mode", choices=["live_sniff", "scapy_replay"], default="scapy_replay")
    parser.add_argument("--iface", default=None)
    parser.add_argument("--duration", type=int, default=10, help="Run seconds (0 = until Ctrl+C)")
    args = parser.parse_args()

    hw = detect_hardware_platform()
    target = hw["detected_platform"] if args.platform == "auto" else args.platform
    print(f"[ScapyExtractor] Hardware: {hw['display_label']} | Using profile: {target} ({args.mode})")
    EXTRACTOR.start(target_platform=target, mode=args.mode, iface=args.iface)
    try:
        if args.duration > 0:
            time.sleep(args.duration)
        else:
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        st = EXTRACTOR.stop()
        print(f"[ScapyExtractor] Stopped. Packets={st['packets_seen']}, Flows={st['flows_logged']}, CSV={st['csv_path']}")


if __name__ == "__main__":
    main()
