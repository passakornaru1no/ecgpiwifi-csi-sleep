# ECGpiwifi: Contactless Wi-Fi CSI Bio-Radar and Sleep Staging

Non-contact bedside physiological monitor built with two ESP32-C3 microcontrollers and a Raspberry Pi 5. Streams 100 Hz ESP-NOW Channel State Information (CSI) across 52 OFDM subcarriers over 921,600-baud USB CDC to extract thoracic respiration, cardiac ballistocardiography (BCG), and 4-state HMM/Viterbi nocturnal sleep stages.

## Architecture

```text
  [ESP32-C3 TX] --(100 Hz ESP-NOW, 2.4 GHz Ch 11)--> [ESP32-C3 RX + OLED]
                                                              |
                                                     921,600-baud USB CDC
                                                     (52 OFDM Subcarriers)
                                                              |
                                                              v
                                               Raspberry Pi 5 (ARM64 Python)
                                                 |- Hampel Spike Filter
                                                 |- Motion Gatekeeper
                                                 |- Resp Band: 0.15-0.45 Hz
                                                 |- BCG Band:  0.85-2.00 Hz
                                                 |- 30 s Epoch Feature Vector
                                                 |- 4-State HMM + Viterbi
                                                    (Wake / Light / Deep / REM)
```

## Hardware Spec

- **Transmitter / Receiver:** Dual ESP32-C3 nodes running ESP-IDF firmware (`firmware/csi_tx`, `firmware/csi_rx`) with dark-adapted SSD1306 OLED auto-sleep.
- **Edge Processor:** Raspberry Pi 5 (8 GB RAM, ARM64 Linux) connected via persistent udev symlink (`99-esp32.rules`).

## Measured Overnight Benchmarks

| Metric | Measured Value |
|---|---|
| Continuous Overnight Stability | **5+ hours** zero dropped frames |
| CSI Packet Rate and Subcarriers | 100 Hz, 52 active 2.4 GHz OFDM subcarriers |
| USB CDC Serial Transport | 921,600 baud |
| Raspberry Pi 5 Memory Footprint | **~101 MB RAM** (1.2% of 8 GB) |
| Raspberry Pi 5 CPU Utilization | **~1.2%** quad-core average |

## Reproducible Verification

```bash
python3 -m unittest discover -s tests -v
```

No personal overnight recordings or wearable health exports are included in this repository.

## License

MIT License. See [LICENSE](LICENSE).
