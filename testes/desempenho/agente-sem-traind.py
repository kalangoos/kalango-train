#!/usr/bin/env python3
"""Does a dead or hung kalango-traind delay the agent? Measured with the REAL kalango-agente, the real kalangod
(dry run, throwaway home) and the real LFM3 of the session (modelo.sock; nothing is started on the GPU).

For each condition the agent answers the same request N times; we record
  - turn: from launch to the last line the agent prints (what the person waits for);
  - exit: from that last line to the process ending (the trace flush at exit, at most 400 ms by design).

Conditions (KALANGO_TRAIND_SOCKET):
  sem-socket   the path does not exist (traind never ran)
  socket-morto a socket file whose daemon died (connect refused)
  travado      the real traind, frozen with SIGSTOP (connect lands in the backlog, nobody answers)
  vivo         the real traind, running (the baseline)

Usage: agente-sem-traind.py --agente BIN --kalangod BIN --traind BIN [--n 5]
Everything temporary lives in a folder under the scratch dir given by --tmp (never the person's folders).
"""
import argparse, json, os, signal, socket, statistics, subprocess, sys, tempfile, time

KALANGOD_CFG = """
home = "{home}"
socket = "{sock}"
state_dir = "{home}/estado"
protected_paths = []
approval_requires_tty = false
approval_timeout_s = 5
total_grant_s = 900
dry_run = true
restore_root = "{home}/raiz"
trash_dir = "{home}/raiz/lixeira"

[[callers]]
name = "teste"
max_level = "observar"
allowed_paths = ["{home}/area"]
"""

REQUEST = "Responda apenas com a palavra: pronto."


def wait_for(path, secs=10):
    end = time.time() + secs
    while time.time() < end:
        if os.path.exists(path):
            return True
        time.sleep(0.03)
    return False


def run_once(args, env):
    t0 = time.monotonic()
    p = subprocess.Popen([args.agente, "--json", "perguntar", REQUEST], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, env=env)
    last = t0
    lines = []
    for line in p.stdout:
        last = time.monotonic()
        lines.append(line)
    p.wait()
    end = time.monotonic()
    events = [json.loads(l) for l in lines if l.strip().startswith(b"{")]
    ok = p.returncode == 0 and not any(e.get("tipo") == "erro" for e in events)
    return ok, (last - t0) * 1000, (end - last) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agente", required=True)
    ap.add_argument("--kalangod", required=True)
    ap.add_argument("--traind", required=True, help="the kalango-train binary (its `daemon` subcommand)")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--tmp", required=True)
    args = ap.parse_args()

    base = tempfile.mkdtemp(prefix="agente-sem-traind-", dir=args.tmp)
    home = os.path.join(base, "home")
    for d in ("area", "raiz/etc", "estado", "cfg/kalango", "state", "data", "train", "run"):
        os.makedirs(os.path.join(home if d not in ("run",) else base, d), exist_ok=True)
    os.chmod(os.path.join(base, "run"), 0o700)
    mcp = os.path.join(home, "mcp.sock")
    cfg = os.path.join(home, "kalangod.toml")
    open(cfg, "w").write(KALANGOD_CFG.format(home=home, sock=mcp))
    kalangod = subprocess.Popen([args.kalangod, "servir", "--config", cfg], stderr=subprocess.DEVNULL)
    assert wait_for(mcp), "kalangod did not start"

    real_runtime = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    real_data = os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share"))
    env = dict(os.environ)
    env.update({
        "KALANGOD_SOCKET": mcp, "LANGUAGE": "pt_BR", "HOME": home,
        "XDG_CONFIG_HOME": os.path.join(home, "cfg"), "XDG_STATE_HOME": os.path.join(home, "state"),
        "XDG_DATA_HOME": os.path.join(home, "data"), "XDG_RUNTIME_DIR": real_runtime,
        "KALANGO_MODELOS": os.path.join(real_data, "kalango/modelos"), "KALANGO_MEMORIA_CHAVEIRO": "nao",
    })
    assert os.path.exists(os.path.join(real_runtime, "kalango/modelo.sock")), "the session's LFM3 (modelo.sock) is not up"

    # the real traind, on a socket of its own
    tsock = os.path.join(base, "run", "traind.sock")
    tenv = dict(os.environ, KALANGO_TRAIND_SOCKET=tsock)
    traind = subprocess.Popen([args.traind, "--data-dir", os.path.join(home, "train"), "daemon", "--socket", tsock,
                               "--no-retention"], stderr=subprocess.DEVNULL, env=tenv)
    assert wait_for(tsock), "traind did not start"

    # a socket whose daemon is gone: bound, then the listener closed (the file stays)
    dead = os.path.join(base, "run", "morto.sock")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(dead)
    s.close()

    conditions = [
        ("vivo", tsock, None),
        ("sem-socket", os.path.join(base, "run", "nao-existe.sock"), None),
        ("socket-morto", dead, None),
        ("travado", tsock, "stop"),
    ]
    results = {}
    try:
        run_once(args, dict(env, KALANGO_TRAIND_SOCKET=tsock))  # warm the model's cache
        for name, path, action in conditions:
            if action == "stop":
                os.kill(traind.pid, signal.SIGSTOP)
            turns, exits, oks = [], [], 0
            for _ in range(args.n):
                ok, turn, ex = run_once(args, dict(env, KALANGO_TRAIND_SOCKET=path))
                oks += ok
                turns.append(turn)
                exits.append(ex)
            if action == "stop":
                os.kill(traind.pid, signal.SIGCONT)
            results[name] = {
                "ok": f"{oks}/{args.n}",
                "turn_ms_median": round(statistics.median(turns)),
                "turn_ms_max": round(max(turns)),
                "exit_ms_median": round(statistics.median(exits), 1),
                "exit_ms_max": round(max(exits), 1),
            }
            print(name, results[name], flush=True)
    finally:
        try:
            os.kill(traind.pid, signal.SIGCONT)
        except ProcessLookupError:
            pass
        traind.terminate()
        kalangod.terminate()
        traind.wait(10)
        kalangod.wait(10)
    stored = subprocess.run([args.traind, "--data-dir", os.path.join(home, "train"), "stats", "--json"],
                            capture_output=True, text=True).stdout
    try:
        results["traind_vivo_gravou"] = json.loads(stored).get("totals", {}).get("traces")
    except Exception:
        results["traind_vivo_gravou"] = stored[:200]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
