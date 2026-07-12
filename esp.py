#!/usr/bin/env python3
# =============================================================================
#  uart_pi.py  —  Raspberry Pi 5
#  UART test interface to ESP32
#
#  Protocol Pi → ESP32 :  <X:{float},Z:{float}>\n   or   PING:{id}\n
#  Protocol ESP32 → Pi :  ACK X=.. Z=..\n  |  PONG:{id}\n  |  ERR ..\n
#
#  Usage:
#    python3 uart_pi.py                             # send mode (default)
#    python3 uart_pi.py --mode ping --count 10
#    python3 uart_pi.py --mode listen
#    python3 uart_pi.py --mode terminal
#    python3 uart_pi.py --mode loopback --count 20
# =============================================================================

import serial
import serial.tools.list_ports
import threading
import time
import argparse
import sys
import math
import random

# ──────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION  ← if Pi UART is different on your board, change here
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_PORT = '/dev/ttyAMA10'   # Pi 5 40-pin header UART
DEFAULT_BAUD = 115200

# ──────────────────────────────────────────────────────────────────────────────
#  ANSI COLOURS
# ──────────────────────────────────────────────────────────────────────────────

_tty = sys.stdout.isatty()
def _c(code, t): return f"\033[{code}m{t}\033[0m" if _tty else t
def green(t):  return _c("92", t)
def red(t):    return _c("91", t)
def yellow(t): return _c("93", t)
def cyan(t):   return _c("96", t)
def grey(t):   return _c("90", t)
def bold(t):   return _c("1",  t)
def ts():      return grey(f"[{time.strftime('%H:%M:%S')}]")

# ──────────────────────────────────────────────────────────────────────────────
#  UART LINK
# ──────────────────────────────────────────────────────────────────────────────

class UARTLink:
    def __init__(self, port=DEFAULT_PORT, baud=DEFAULT_BAUD):
        print(f"[UART] Opening {bold(port)} @ {bold(str(baud))} baud …")
        try:
            self.ser = serial.Serial(
                port          = port,
                baudrate      = baud,
                bytesize      = serial.EIGHTBITS,
                parity        = serial.PARITY_NONE,
                stopbits      = serial.STOPBITS_ONE,
                timeout       = 1.0,
                write_timeout = 2.0,
                xonxoff       = False,
                rtscts        = False,
                dsrdtr        = False,
            )
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
            self._lock = threading.Lock()
            print(green(f"[UART] ✓ Port open"))
        except serial.SerialException as e:
            print(red(f"[UART] ✗ {e}"))
            _list_ports()
            sys.exit(1)

    def send_nav(self, x: float, z: float) -> bool:
        """Send <X:{x},Z:{z}>\n — the main rover nav packet."""
        return self._write(f"<X:{round(x,1)},Z:{round(z,1)}>\n")

    def send_raw(self, text: str) -> bool:
        """Send a plain string + newline (for PING, loopback, etc.)."""
        return self._write(text.rstrip('\n') + '\n')

    def _write(self, msg: str) -> bool:
        with self._lock:
            try:
                self.ser.write(msg.encode('utf-8'))
                self.ser.flush()
                return True
            except serial.SerialTimeoutException:
                print(red("[UART] Write timeout"))
                return False

    def readline_nb(self):
        """Non-blocking read. Returns stripped string or None."""
        with self._lock:
            if self.ser.in_waiting:
                try:
                    return self.ser.readline().decode('utf-8', errors='replace').strip()
                except Exception:
                    return None
        return None

    def readline_b(self, timeout=2.0):
        """Blocking read with timeout. Returns string or None."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.readline_nb()
            if line is not None:
                return line
            time.sleep(0.005)
        return None

    def close(self):
        if self.ser.is_open:
            self.ser.close()
            print(grey("[UART] Port closed."))


def _list_ports():
    ports = list(serial.tools.list_ports.comports())
    print(yellow("\nAvailable ports:"))
    for p in ports:
        print(f"  {p.device:20s}  {p.description}")
    if not ports:
        print("  (none found — check wiring and raspi-config)")

# ──────────────────────────────────────────────────────────────────────────────
#  RECEIVER THREAD  —  colours responses from ESP32
# ──────────────────────────────────────────────────────────────────────────────

class RxThread(threading.Thread):
    def __init__(self, link: UARTLink):
        super().__init__(daemon=True)
        self.link      = link
        self.running   = True
        self.rx_count  = 0
        self.ack_count = 0
        self.err_count = 0

    def run(self):
        while self.running:
            line = self.link.readline_nb()
            if line:
                self.rx_count += 1
                self._print(line)
            time.sleep(0.002)

    def _print(self, line):
        prefix = ts() + " "
        if line.startswith("ACK"):
            self.ack_count += 1
            print(f"{prefix}{green('← ' + line)}")
        elif line.startswith("PONG"):
            print(f"{prefix}{green('← ' + line)}")
        elif line.startswith("ERR"):
            self.err_count += 1
            print(f"{prefix}{red('← ' + line)}")
        elif line.startswith("[ESP32]"):
            print(f"{prefix}{cyan('← ' + line)}")
        else:
            print(f"{prefix}← {line}")

    def stop(self):
        self.running = False

# ──────────────────────────────────────────────────────────────────────────────
#  MODE 1 — SEND
#  Streams simulated <X,Z> packets. Z closes from 80 → 5 cm then resets.
# ──────────────────────────────────────────────────────────────────────────────

def mode_send(link, interval=0.1):
    print(bold("\n── MODE: SEND ──────────────────────────────────────────"))
    print("Streaming nav packets. Watch for green ACKs. Ctrl+C to stop.\n")

    rx = RxThread(link)
    rx.start()

    tx_count = 0
    Z = 80.0
    t = 0.0

    try:
        while True:
            X = round(20.0 * math.sin(t), 1)
            Z = max(5.0, round(Z - 0.5, 1))
            if Z <= 5.0:
                Z = 80.0

            ok = link.send_nav(X, Z)
            tx_count += 1
            sym = green("→") if ok else red("✗")
            pkt = f"<X:{X},Z:{Z}>"
            print(f"{ts()} {sym} {pkt}  {grey(f'tx#{tx_count}')}")
            t += 0.2
            time.sleep(interval)

    except KeyboardInterrupt:
        pass
    finally:
        rx.stop()
        print(f"\n{bold('Summary:')} TX={tx_count}  RX={rx.rx_count}  "
              f"ACK={green(str(rx.ack_count))}  ERR={red(str(rx.err_count)) if rx.err_count else '0'}")

# ──────────────────────────────────────────────────────────────────────────────
#  MODE 2 — LISTEN
# ──────────────────────────────────────────────────────────────────────────────

def mode_listen(link):
    print(bold("\n── MODE: LISTEN ────────────────────────────────────────"))
    print("Printing all ESP32 output. No TX. Ctrl+C to stop.\n")
    rx = RxThread(link)
    rx.start()
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        rx.stop()
        print(f"\nLines received: {rx.rx_count}")

# ──────────────────────────────────────────────────────────────────────────────
#  MODE 3 — PING
# ──────────────────────────────────────────────────────────────────────────────

def mode_ping(link, count=10, interval=1.0):
    print(bold("\n── MODE: PING ──────────────────────────────────────────"))
    print(f"Sending {count} PINGs. Expecting PONG from ESP32.\n")

    sent = received = 0
    latencies = []

    for i in range(1, count + 1):
        t0 = time.time()
        link.send_raw(f"PING:{i}")
        sent += 1
        print(f"  {ts()} → PING:{i} … ", end='', flush=True)

        deadline = time.time() + 2.0
        got = False
        while time.time() < deadline:
            line = link.readline_nb()
            if line and line.startswith("PONG"):
                rtt = (time.time() - t0) * 1000
                latencies.append(rtt)
                received += 1
                print(green(f"{line}  {rtt:.1f} ms"))
                got = True
                break
            time.sleep(0.002)

        if not got:
            print(red("TIMEOUT"))

        time.sleep(max(0, interval - (time.time() - t0)))

    loss = (sent - received) / sent * 100
    print(f"\n{bold('Results:')} {sent} sent / {received} received / "
          f"{red(f'{loss:.0f}% loss') if loss > 0 else green('0% loss')}")
    if latencies:
        print(f"RTT: min={min(latencies):.1f}ms  "
              f"avg={sum(latencies)/len(latencies):.1f}ms  "
              f"max={max(latencies):.1f}ms")
    if received == 0:
        print(red("\n✗ No PONGs received."))
        print(yellow("  Check: GND wire, TX/RX swap, GPIO pin numbers in uart_esp.c"))
    elif received == sent:
        print(green("\n✓ All packets received. UART link is healthy."))

# ──────────────────────────────────────────────────────────────────────────────
#  MODE 4 — TERMINAL
# ──────────────────────────────────────────────────────────────────────────────

def mode_terminal(link):
    print(bold("\n── MODE: TERMINAL ──────────────────────────────────────"))
    print("Type messages to send. Shortcuts: /ping  /nav  /stop")
    print(grey("Type 'quit' to exit.\n"))

    shortcuts = {
        '/ping': lambda: link.send_raw("PING:1"),
        '/nav' : lambda: link.send_nav(10.0, 50.0),
        '/stop': lambda: link.send_nav(0.0, 0.0),
    }

    rx = RxThread(link)
    rx.start()

    try:
        while True:
            try:
                text = input(cyan("you> ")).strip()
            except EOFError:
                break
            if not text:
                continue
            if text.lower() in ('quit', 'exit', 'q'):
                break
            if text in shortcuts:
                shortcuts[text]()
            else:
                link.send_raw(text)
    except KeyboardInterrupt:
        pass
    finally:
        rx.stop()

# ──────────────────────────────────────────────────────────────────────────────
#  MODE 5 — LOOPBACK  (wire Pi GPIO14 TX → GPIO15 RX)
# ──────────────────────────────────────────────────────────────────────────────

def mode_loopback(link, count=20):
    print(bold("\n── MODE: LOOPBACK ──────────────────────────────────────"))
    print("Wire GPIO14 (TX, Pin 8) → GPIO15 (RX, Pin 10) on Pi header.")
    print(f"Sending {count} packets and verifying echo.\n")

    passed = failed = 0

    for i in range(1, count + 1):
        X = round(random.uniform(-50, 50), 1)
        Z = round(random.uniform(10, 100), 1)
        expected = f"<X:{X},Z:{Z}>"

        link.ser.reset_input_buffer()
        link.send_nav(X, Z)
        time.sleep(0.05)

        echo = link.readline_b(timeout=0.5)
        label = grey(f"[{i:03d}]")

        if echo == expected:
            passed += 1
            print(f"{label} {green('PASS')}  {expected}")
        else:
            failed += 1
            print(f"{label} {red('FAIL')}  expected={yellow(expected)}  got={red(str(echo))}")

    print(f"\n{bold('Result:')} {green(str(passed))} passed, "
          f"{red(str(failed)) if failed else green('0')} failed / {count}")
    if failed == 0:
        print(green("✓ Pi UART TX/RX pins are working correctly."))
    elif passed == 0:
        print(red("✗ Nothing echoed back. Check GPIO14→GPIO15 jumper."))
    else:
        print(yellow("⚠ Partial failures — loose connection or noise."))

# ──────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description='Pi 5 ↔ ESP32 UART Interface')
    p.add_argument('--port',     default=DEFAULT_PORT)
    p.add_argument('--baud',     default=DEFAULT_BAUD, type=int)
    p.add_argument('--mode',     default='send',
                   choices=['send', 'listen', 'ping', 'terminal', 'loopback'])
    p.add_argument('--interval', default=0.1, type=float)
    p.add_argument('--count',    default=10,  type=int)
    args = p.parse_args()

    print(bold("\n╔══════════════════════════════════════════╗"))
    print(bold(  "║   Pi 5 ↔ ESP32  UART Interface Utility  ║"))
    print(bold(  "╚══════════════════════════════════════════╝\n"))

    link = UARTLink(port=args.port, baud=args.baud)

    try:
        { 'send'    : lambda: mode_send(link, args.interval),
          'listen'  : lambda: mode_listen(link),
          'ping'    : lambda: mode_ping(link, args.count, args.interval),
          'terminal': lambda: mode_terminal(link),
          'loopback': lambda: mode_loopback(link, args.count),
        }[args.mode]()
    finally:
        link.close()

if __name__ == '__main__':
    main()
