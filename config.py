"""
config.py -- Unified configuration and parameter registry for Bi-EdgeTrust.

All parameters, seeds, paths, and thresholds reside in this single file.
Display name: Bi-EdgeTrust
Model color: #7030A0
"""
from dataclasses import dataclass, field
from typing import Dict, List
import os

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "CICIoT2023")
CACHE_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "ciciot2023_subsample_0.02.joblib")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
SYNTHETIC_DIR = os.path.join(OUTPUT_DIR, "synthetic")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

for d in (OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR, SYNTHETIC_DIR, LOGS_DIR, REPORTS_DIR):
    os.makedirs(d, exist_ok=True)

# ----------------------------------------------------------------------
# Master Seeds and Styling
# ----------------------------------------------------------------------
MASTER_SEED = 2026
RANDOM_SEED = 2026
SEEDS = [11, 23, 37, 41, 59]

MODEL_NAME = "Bi-EdgeTrust"
MODEL_COLOR = "#7030A0"
COLOR_BI_EDGETRUST = "#7030A0"
ART_PROXY_COLOR = "#C0392B"
BASELINE_COLOR = "#1F5FBF"

# ----------------------------------------------------------------------
# Bi-EdgeTrust equation parameters (Eqs. 1 to 6)
# ----------------------------------------------------------------------
@dataclass
class BiEdgeTrustParams:
    m: int = 14                         # number of behavioral criteria
    rho: float = 0.3                    # historical-trust weight, Eq. (3)
    alpha: float = 0.5                  # classifier-evidence weight, Eq. (3)
    alpha_H: float = 0.4                # Holt level smoothing, Eq. (4)
    beta_H: float = 0.2                 # Holt trend smoothing, Eq. (4)
    h: int = 2                          # forecast horizon (epochs), Eq. (4)
    tau_base: float = 0.35              # sigmoid lower bound, Eq. (5)
    tau_max: float = 0.65               # sigmoid upper bound, Eq. (5)
    kappa: float = 10.0                 # sigmoid steepness, Eq. (5)
    mu: float = 0.5                     # sigmoid midpoint, Eq. (5)
    delta: float = 0.08                 # single hysteresis half-width, Eq. (6)
    promote_confirm: int = 3            # consecutive epochs to confirm promotion
    hard_block_threshold: float = 0.90  # Layer 1 immediate-block threshold on q_t

PARAMS = BiEdgeTrustParams()

# Backward compatibility alias
EdgeTrustParams = BiEdgeTrustParams

# ----------------------------------------------------------------------
# Attack Taxonomy (7 top-level attack families + Benign, 33 sub-attacks)
# ----------------------------------------------------------------------
LABEL_TO_CATEGORY: Dict[str, str] = {
    # DDoS
    "DDoS-ICMP_Flood": "DDoS", "DDoS-UDP_Flood": "DDoS", "DDoS-TCP_Flood": "DDoS",
    "DDoS-PSHACK_Flood": "DDoS", "DDoS-SYN_Flood": "DDoS", "DDoS-RSTFINFlood": "DDoS",
    "DDoS-SynonymousIP_Flood": "DDoS", "DDoS-ACK_Fragmentation": "DDoS",
    "DDoS-UDP_Fragmentation": "DDoS", "DDoS-ICMP_Fragmentation": "DDoS",
    "DDoS-SlowLoris": "DDoS", "DDoS-HTTP_Flood": "DDoS",
    # DoS
    "DoS-UDP_Flood": "DoS", "DoS-SYN_Flood": "DoS", "DoS-TCP_Flood": "DoS",
    "DoS-HTTP_Flood": "DoS",
    # Mirai
    "Mirai-greeth_flood": "Mirai", "Mirai-greip_flood": "Mirai",
    "Mirai-udpplain": "Mirai",
    # Recon
    "Recon-PingSweep": "Recon", "Recon-OSScan": "Recon", "Recon-PortScan": "Recon",
    "VulnerabilityScan": "Recon", "Recon-HostDiscovery": "Recon",
    # Spoofing
    "DNS_Spoofing": "Spoofing", "MITM-ArpSpoofing": "Spoofing",
    # Web-based
    "BrowserHijacking": "Web-based", "Backdoor_Malware": "Web-based", "XSS": "Web-based",
    "Uploading_Attack": "Web-based", "SqlInjection": "Web-based", "CommandInjection": "Web-based",
    # Brute Force
    "DictionaryBruteForce": "BruteForce",
    # Benign
    "BenignTraffic": "Benign", "Benign": "Benign",
}

CATEGORIES: List[str] = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web-based", "BruteForce"]

# ----------------------------------------------------------------------
# 47 raw CICIoT2023 flow features
# ----------------------------------------------------------------------
LABEL_COL = "label"

RAW_FEATURES: List[str] = [
    "flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate", "Srate", "Drate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number",
    "ack_count", "syn_count", "fin_count", "urg_count", "rst_count",
    "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC",
    "TCP", "UDP", "DHCP", "ARP", "ICMP", "IPv", "LLC",
    "Tot sum", "Min", "Max", "AVG", "Std", "Tot size",
    "IAT", "Number", "Magnitue", "Radius", "Covariance", "Variance", "Weight",
]

N_TOP_FEATURES = 14
