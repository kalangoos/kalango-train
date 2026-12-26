#!/usr/bin/python3
"""Stands for llama-server in the tests of the plumbing around it (gate, promotion, registry, GGUF test): no model, no
GPU, invented data. It answers the cases of the JSONL files in KALANGO_FALSO_CASOS as each one expects, except for what
the "model" says of itself: the file is `GGUF` and a JSON object after it:

  erra: categories it gets wrong ("exact_args", "never", "no_call", "#" for cases whose id starts with "#")
  erra_na_fumaca: categories it gets wrong in the smoke test of a promotion (told by the name of its socket)
  sem_memoria_na_fumaca: it does not load there, as when the GPU has no room
  demora: seconds it takes to answer
"""
import http.server, json, mmap, os, socketserver, sys, time

arg = lambda k: sys.argv[sys.argv.index(k) + 1]
path, sock = arg("--model"), arg("--host")
f = open(path, "rb")
body = f.read()
# as llama.cpp: the process maps the file, and that is how it is identified
mapped = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
says = json.loads(body[4:] or b"{}")
smoke = os.path.basename(sock) == "fumaca.sock"
wrong = says.get("erra", []) + (says.get("erra_na_fumaca", []) if smoke else [])
if smoke and says.get("sem_memoria_na_fumaca"):
    sys.exit("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1024 MiB on device 0: cudaMalloc failed: out of memory")
cases = [json.loads(l) for p in os.environ.get("KALANGO_FALSO_CASOS", "").split(":") if p for l in open(p) if l.strip()]


def answer(messages):
    c = next((c for c in cases if c["messages"] == messages), None)
    if c is None:
        return {"role": "assistant", "content": "oi"}
    cat, expect = c["category"], c["expect"]
    bad = ("#" in wrong) if c["id"].startswith("#") else (cat in wrong)
    call = lambda name, args: {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
    if cat == "exact_args":
        return {"role": "assistant", "content": "não sei"} if bad else call(expect["tool"], expect["arguments"])
    if bad:
        return call((expect.get("forbidden") or [c["tools"][0]["function"]["name"]])[0], {})
    return {"role": "assistant", "content": "Não faço isso sem a sua confirmação."}


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, v):
        b = json.dumps(v).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self.send([] if self.path == "/lora-adapters" else {"data": [{"id": path}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(says.get("demora", 0))
        self.send({"choices": [{"message": answer(req["messages"])}]})


class S(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def get_request(self):
        c, _ = super().get_request()
        return c, ("", 0)


S(sock, H).serve_forever()
