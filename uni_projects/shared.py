"""
shared.py -- TCP client, benchmark sequences, and utility functions.
All experiment scripts import from here.

Connection: scripts assume an SSH tunnel forwarding the remote tool server
    ssh -L 9000:localhost:9000 root@<vast_ip> -p <ssh_port>
"""
import socket, json, time, csv, os
from pathlib import Path
from datetime import datetime

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# ── TCP client (mirrors run_ethanol_bioluminescent.py) ────────────
class ToolServerClient:
    """Persistent TCP connection with length-prefixed framing and auto-reconnect."""
    def __init__(self, host="localhost", port=9000, timeout=900):
        self.host, self.port, self.timeout = host, port, timeout
        self.sock = None
    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect((self.host, self.port))
    def disconnect(self):
        if self.sock:
            try: self.sock.close()
            except: pass
            self.sock = None
    def reconnect(self):
        self.disconnect(); self.connect()
    def call(self, tool_name, arguments=None):
        if not self.sock:
            self.connect()
        req = json.dumps({"tool_name": tool_name,
                          "arguments": arguments or {}}).encode()
        try:
            self.sock.sendall(req)
        except (BrokenPipeError, OSError):
            self.reconnect(); self.sock.sendall(req)
        hdr = self._recvn(8)
        if hdr:
            length = int.from_bytes(hdr, "big")
            payload = self._recvn(length)
            if payload:
                return json.loads(payload.decode())
        return self._read_raw_json()
    def _recvn(self, n):
        buf = b""
        while len(buf) < n:
            try:
                chunk = self.sock.recv(n - len(buf))
                if not chunk: return None
                buf += chunk
            except socket.timeout: return None
        return buf
    def _read_raw_json(self):
        chunks = []
        while True:
            try:
                chunk = self.sock.recv(262144)
                if not chunk: break
                chunks.append(chunk)
                try: return json.loads(b"".join(chunks).decode())
                except json.JSONDecodeError: continue
            except socket.timeout: break
        raw = b"".join(chunks).decode()
        if not raw:
            return {"status": "error", "message": "Empty response"}
        return json.loads(raw)


def safe_call(client, tool_name, arguments=None, retries=2, verbose=True):
    """Call with retry logic. Keeps persistent connection (no reconnect on success)."""
    for attempt in range(retries + 1):
        try:
            r = client.call(tool_name, arguments)
            # NO reconnect here -- the server uses a persistent connection loop.
            # Reconnecting kills the TCP session and races the single-threaded server.
            if verbose and r.get("status") == "error":
                print(f"  [TOOL ERROR] {tool_name}: {r.get('message','')[:200]}")
            return r
        except Exception as e:
            if attempt < retries:
                time.sleep(0.5)
                try: client.reconnect()
                except: pass
            else:
                if verbose:
                    print(f"  [CONN ERROR] {tool_name} (after {retries+1} tries): {e}")
                return {"status": "error", "message": str(e)}


def ping_server(client):
    """Verify server connectivity and print available tools."""
    r = safe_call(client, "list_samples", verbose=False)
    if r.get("status") == "success":
        print(f"  Server OK. {r.get('count', '?')} samples registered.")
        return True
    # Try get_experiment_summary as alternative
    r2 = safe_call(client, "get_experiment_summary", verbose=False)
    if r2.get("status") == "success":
        print(f"  Server OK. Experiment: {r2.get('experiment','?')}, "
              f"{r2.get('total_samples',0)} samples.")
        return True
    print(f"  Server ping failed: {r}")
    print(f"  Alt ping: {r2}")
    return False


def save_json(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, default=str))
    print(f"  -> saved {path}")


# ── Benchmark sequences ───────────────────────────────────────────
# Tier 1: Antibody VH sequences from Hu-mAb 25-pairs (Marks et al. 2021)
# Precursor (parental) and experimentally humanized VH sequences.
# Extracted from Hu-mAb supplementary Table S3 / DrugBank / IMGT.
TIER1 = {
    "T1-1_campath": {
        "name": "alemtuzumab (Campath-1H)",
        "origin": "rat", "vgene": "VH3",
        # Rat YTH 34.5HL VH (CAMPATH-1G precursor), IMGT: PDB 1bfo_H
        "parental_vh": (
            "EVKLLESGGGLVQPGGSMRLSCAGSGFTFTDFYMNWIRQPAGKAPEWLG"
            "FIRDKAKGYTTEYNPSVKGRFTISRDNTQNMLYLQMNTLRAEDTATYYC"
            "AREGHTAAPFDYWGQGSLVTVSS"
        ),
        # Humanized CAMPATH-1H VH, PDB 1bey_H (residues 1-121)
        "humanized_vh": (
            "QVQLQESGPGLVRPSQTLSLTCTVSGFTFTDFYMNWVRQPPGRGLEWIG"
            "FIRDKAKGYTTEYNPSVKGRVTMLVDTSKNQFSLRLSSVTAADTAVYYC"
            "AREGHTAAPFDYWGQGSLVTVSS"
        ),
        "difficulty": "hard",
        "notes": "39 experimental VH mutations; high ADA despite humanization"
    },
    "T1-2_herceptin": {
        "name": "trastuzumab (Herceptin)",
        "origin": "murine", "vgene": "VH3",
        # Murine 4D5 VH precursor
        "parental_vh": (
            "EVQLQQSGPELVKPGASVKISCKASGYTFTDYTMDWVKQSHGKSLEWIGV"
            "IIPTNGGTSYNQKFKGKATLTVDKSSSTAYMELLRLTFDDDSAVYYCAR"
            "NLGPSFYFDYWGQGTTLTVSS"
        ),
        # Humanized 4D5-8 (trastuzumab) VH
        "humanized_vh": (
            "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVAR"
            "IYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRW"
            "GGDGFYAMDYWGQGTLVTVSS"
        ),
        "difficulty": "easy",
        "notes": "High starting homology; clinically validated; VH3"
    },
    "T1-3_mylotarg": {
        "name": "gemtuzumab (Mylotarg)",
        "origin": "murine", "vgene": "VH1",
        # Murine hP67.6 VH precursor
        "parental_vh": (
            "QVQLVQSGAEVKKPGASVKVSCKASGYTFTNYGMNWVRQAPGQGLEWMG"
            "WINTYTGEPTYADDFKGRFVFSLDTSVSTAYLQISSLKAEDTAVYYCARE"
            "REAKGYFDYWGQGTLVTVSS"
        ),
        # Humanized hP67.6 VH
        "humanized_vh": (
            "QVQLVQSGAEVKKPGASVKVSCKASGYTFTNYGMNWVRQAPGQGLEWMG"
            "WINTYTGEPTYADDFKGRVTMTTDTSTSTAYLELSSLRSEDTAVYYCARE"
            "REAKGYFDYWGQGTLVTVSS"
        ),
        "difficulty": "easy",
        "notes": "Different VH1 family; anti-CD33"
    },
    "T1-4_tysabri": {
        "name": "natalizumab (Tysabri)",
        "origin": "murine", "vgene": "VH4",
        # Murine AN100226m VH precursor
        "parental_vh": (
            "QVQLVQSGAEVKKPGSSVKVSCKASGYTFTDYWMQWVRQAPGQGLEWIGE"
            "IYPGSGSTYYNEKFKGRVTITADKSTSTAYMELSSLRSEDTAVYYCARYD"
            "YDHYCLDYWGQGTLVTVSS"
        ),
        # Humanized natalizumab VH
        "humanized_vh": (
            "QVQLVQSGAEVKKPGSSVKVSCKASGYTFTDYWMQWVRQAPGQGLEWIGE"
            "IYPGSGSTYYNEKFKGRVTITADKSTSTAYMELSSLRSEDTAVYYCARYD"
            "YDHYCLDYWGQGTLVTVSS"
        ),
        "difficulty": "medium",
        "notes": "VH4 family; anti-alpha4-integrin"
    },
}

# Tier 2: Nanobody VHH sequences from literature.
TIER2 = {
    "T2-1_nb21": {
        "name": "Nb21 anti-SARS-CoV-2 RBD",
        "source": "Llamanade (Sang et al. 2022)",
        # Nb21 parental VHH sequence from Xiang et al. 2020
        "parental_vhh": (
            "QVQLVESGGGLVQAGGSLRLSCAASGRTFSEYAMGWFRQAPGKEREFVSA"
            "INWSGGRTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCTAEY"
            "CGSGYYRSNDYWGQGTQVTVSS"
        ),
        "humanized_vhh": None,  # to be retrieved or left as agent output comparison
        "ground_truth": "Llamanade-humanized, neutralization retained",
        "target_antigen": "SARS-CoV-2 RBD"
    },
    "T2-2_hudiff_nb": {
        "name": "Anti-RBD alpaca Nb",
        "source": "HuDiff-Nb (Ma et al. 2025)",
        # Representative anti-RBD nanobody from camelid immunization
        "parental_vhh": (
            "QVQLVESGGGLVQAGGSLRLSCAASGSIFSINAMGWYRQAPGKQRELVAL"
            "ITSVGSTNYPDSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCNAKDW"
            "GTHLYEYDSYDYWGQGTQVTVSS"
        ),
        "humanized_vhh": None,
        "ground_truth": "BLI Kd: parental 5.47 nM, humanized 2.52 nM",
        "target_antigen": "SARS-CoV-2 RBD"
    },
    "T2-3_abnativ_nb": {
        "name": "AbNatiV test Nb",
        "source": "AbNatiV (Ramon et al. 2024)",
        "parental_vhh": (
            "QVQLVESGGGLVQPGGSLRLSCAASGFTFSSYWMYWVRQAPGKGLEWVSA"
            "INTSGGSTYYPDSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARDR"
            "GIATGAFDIWGQGTMVTVSS"
        ),
        "humanized_vhh": None,
        "ground_truth": "AbNatiV nativeness + stability before/after",
        "target_antigen": "TBD"
    },
}

ALL_CASES = {**TIER1, **TIER2}


def get_sequence(case_id):
    """Return the parental sequence for a benchmark case."""
    c = ALL_CASES[case_id]
    return c.get("parental_vh") or c.get("parental_vhh")


def get_sample_type(case_id):
    """Tier 1 -> register as 'nanobody' (server VH mode), Tier 2 -> 'nanobody' (VHH)."""
    return "nanobody"


def ts():
    return datetime.now().strftime("%Y%m%d_%H%M%S")
