# preprocess/extract_flows.py
from scapy.all import rdpcap, IP
import pandas as pd

def extract_flows_from_pcap(pcap_path, max_packets=5000):
    packets = rdpcap(pcap_path, count=max_packets)

    rows = []
    prev_time = None

    for pkt in packets:
        if IP in pkt:
            timestamp = float(pkt.time)
            size = len(pkt)

            gap = 0.0 if prev_time is None else timestamp - prev_time
            prev_time = timestamp

            rows.append({
                "packet_size": size,
                "gap": gap
            })

    return pd.DataFrame(rows)
