#!/usr/bin/env bash
# Capturas da janela do Kalango Train para docs/capturas/, com o método do Kalango Cast: o app numa sessão niri
# aninhada e `niri msg action screenshot-window`, que recorta só a janela do app. Aqui o niri roda sobre um X
# virtual (Xvfb), então nada aparece nem é capturado da tela da pessoa.
#
# Os dados são a amostra inventada de `examples/amostra.rs` (endereços em exemplo.test, nada de pessoa real),
# gravada por `kalango-train ingest` numa pasta temporária em $XDG_RUNTIME_DIR e reenviada pelo socket do receptor
# (para os contadores da ingestão); nada toca a pasta pessoal nem os rastros reais.
#
#   scripts/capturas.sh                 # usa os binários de ~/.cache/kalango-targets/kalango-train/debug
#   scripts/capturas.sh --build         # compila antes
#   KALANGO_NIRI=/caminho/do/niri scripts/capturas.sh
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
target=${CARGO_TARGET_DIR:-$HOME/.cache/kalango-targets/kalango-train}
niri=${KALANGO_NIRI:-$repo/../SDRustOS/poc/.deps/src/niri/target/release/niri}
out=${KALANGO_CAPTURAS:-$repo/docs/capturas}
disp=${KALANGO_CAPTURAS_DISPLAY:-:93}
[ -x "$niri" ] || { echo "capturas: falta o niri ($niri); defina KALANGO_NIRI" >&2; exit 1; }
command -v Xvfb >/dev/null || { echo "capturas: falta o Xvfb" >&2; exit 1; }

if [ "${1:-}" = "--build" ] || [ ! -x "$target/debug/kalango-train-app" ]; then
    (cd "$repo" && CARGO_TARGET_DIR=$target cargo build -p train-cli -p kalango-train-app --example amostra)
fi
bin=$target/debug
mkdir -p "$out"

# tudo numa pasta curta e só da pessoa (sockets Unix têm limite de tamanho de caminho)
run=$(mktemp -d "${XDG_RUNTIME_DIR:?XDG_RUNTIME_DIR não está definido}/ktr-capt-XXXX")
chmod 700 "$run"
dados=$run/dados
vazio=$run/vazio
export XDG_RUNTIME_DIR=$run KALANGO_TRAIND_SOCKET=$run/k/traind.sock
mkdir -p "$run/k" && chmod 700 "$run/k"
pids=()
cleanup() {
    for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
    pkill -f "kalango-train --data-dir $dados daemon" 2>/dev/null || true
    rm -rf "$run"
}
trap cleanup EXIT

"$bin/examples/amostra" > "$run/amostra.jsonl"
"$bin/kalango-train" --data-dir "$dados" ingest "$run/amostra.jsonl"
mkdir -p "$vazio" && chmod 700 "$vazio"

start_daemon() {
    setsid "$bin/kalango-train" --data-dir "$dados" daemon > "$run/daemon.log" 2>&1 < /dev/null &
    for _ in $(seq 50); do [ -S "$KALANGO_TRAIND_SOCKET" ] && return; sleep 0.1; done
    echo "capturas: o receptor não subiu" >&2; cat "$run/daemon.log" >&2; exit 1
}
stop_daemon() { pkill -f "kalango-train --data-dir $dados daemon" 2>/dev/null || true; sleep 0.5; }
start_daemon
# o mesmo lote pelo socket (o armazém regrava sem duplicar): os contadores da ingestão contam algo de verdade
while IFS= read -r line; do
    curl -s --unix-socket "$KALANGO_TRAIND_SOCKET" -H 'Content-Type: application/json' --data-binary "$line" \
        http://traind/v1/traces > /dev/null
done < "$run/amostra.jsonl"
sleep 1.5

# o X virtual e o niri aninhado: janelas flutuantes, do tamanho que o app pede, sem sombra nem animação
Xvfb "$disp" -screen 0 1920x1080x24 -nolisten tcp > /dev/null 2>&1 &
pids+=($!)
for _ in $(seq 50); do [ -S "/tmp/.X11-unix/X${disp#:}" ] && break; sleep 0.1; done
cat > "$run/niri.kdl" <<'KDL'
layout {
    gaps 0
    focus-ring { off; }
    border { off; }
    shadow { off; }
}
prefer-no-csd
animations { off; }
hotkey-overlay { skip-at-startup; }
screenshot-path null
window-rule {
    open-floating true
}
KDL
"$niri" validate --config "$run/niri.kdl" > /dev/null 2>&1 || { echo "capturas: niri.kdl inválido" >&2; exit 1; }
env -u WAYLAND_DISPLAY DISPLAY="$disp" __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
    LIBGL_ALWAYS_SOFTWARE=1 "$niri" --config "$run/niri.kdl" > "$run/niri.log" 2>&1 &
pids+=($!)
niri_pid=$!
for _ in $(seq 200); do ls "$run"/niri.*."$niri_pid".sock > /dev/null 2>&1 && break; sleep 0.1; done
ls "$run"/niri.*."$niri_pid".sock > /dev/null 2>&1 || { echo "capturas: o niri não subiu" >&2; tail -20 "$run/niri.log" >&2; exit 1; }
export NIRI_SOCKET
NIRI_SOCKET=$(ls "$run"/niri.*."$niri_pid".sock)
wl=$(basename "$NIRI_SOCKET" | sed -E 's/^niri\.(.+)\.[0-9]+\.sock$/\1/')
# a janela do niri no X virtual ocupa a tela inteira
DISPLAY="$disp" timeout 5 xdotool search --sync --name niri windowsize 1920 1080 > /dev/null 2>&1 || true
sleep 1

# captura NOME PÁGINA LARGURAxALTURA [tema] [pasta de dados]
captura() {
    local name=$1 page=$2 size=$3 tema=${4:-escuro} data=${5:-$dados}
    env -u DISPLAY WAYLAND_DISPLAY="$wl" GDK_BACKEND=wayland NO_AT_BRIDGE=1 GTK_A11Y=none \
        KALANGO_TRAIN_TAMANHO="$size" KALANGO_TRAIN_PAGINA="$page" KALANGO_TRAIN_TEMA="$tema" \
        KALANGO_TRAIN_BIN="$bin/kalango-train" "$bin/kalango-train-app" --data-dir "$data" > "$run/app-$name.log" 2>&1 &
    local app=$!
    sleep "${KALANGO_CAPTURAS_ESPERA:-4}"
    rm -f "$out/$name.png"
    for _ in 1 2 3; do
        "$niri" msg action screenshot-window --path "$out/$name.png" > /dev/null 2>&1 || true
        for _ in $(seq 30); do [ -s "$out/$name.png" ] && break; sleep 0.1; done
        # o niri grava o arquivo depois de responder: espera o tamanho parar de mudar
        local before=-1 now
        for _ in $(seq 30); do
            now=$(stat -c %s "$out/$name.png" 2>/dev/null || echo 0)
            [ "$now" -gt 0 ] && [ "$now" = "$before" ] && break
            before=$now
            sleep 0.3
        done
        [ -s "$out/$name.png" ] && break
        sleep 1
    done
    [ -s "$out/$name.png" ] || echo "capturas: FALHOU $name" >&2
    # o niri salva a janela com as margens transparentes do GTK (bordas de redimensionar): recorta só a janela
    python3 - "$out/$name.png" <<'PY'
import sys
from PIL import Image
import time
p = sys.argv[1]
for _ in range(20):
    try:
        im = Image.open(p).convert("RGBA")
        break
    except (OSError, SyntaxError):
        time.sleep(0.3)
else:
    sys.exit(f"capturas: {p} não é um PNG completo")
bbox = im.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox()
if bbox and (bbox[2] - bbox[0], bbox[3] - bbox[1]) != im.size:
    im.crop(bbox).save(p, optimize=True)
PY
    kill "$app" 2>/dev/null || true
    wait "$app" 2>/dev/null || true
    echo "capturas: $out/$name.png"
}

id1=5a0000010000000000000000000000b1   # turno 1 da amostra (conteúdo completo, ferramentas, aprovação)
id20=5a0000140000000000000000000000b1  # turno 20 (sem raiz ainda: em andamento)

captura visao-geral-largo visao 1640x930
captura rastros-largo rastros 1640x930
captura rastro-detalhe-largo "rastro:$id1" 1640x930
captura rastro-em-andamento-largo "rastro:$id20" 1640x930
captura rastros-filtro-sem-resultado-largo "busca:nada-com-isso" 1640x930
captura sessoes-largo sessoes 1640x930
captura geracoes-largo geracoes 1640x930
captura pontuacoes-largo pontuacoes 1640x930
captura ajustes-largo ajustes 1640x930
captura rastros-largo-claro rastros 1640x930 claro
captura visao-geral-largo-claro visao 1640x930 claro
captura visao-geral-estreito visao 480x860
captura rastros-estreito rastros 480x860
captura rastro-detalhe-estreito "rastro:$id1" 480x860
captura ajustes-estreito ajustes 480x860
captura rastros-medio rastros 1000x760
captura rastro-detalhe-medio "rastro:$id1" 1000x760
stop_daemon
captura visao-geral-ingestao-parada-largo visao 1640x930
captura visao-geral-primeiro-uso-largo visao 1640x930 escuro "$vazio"
