#!/bin/sh
# Mini demo: Pi (on this PC) chatting with Qwen4-35B-A3B running on the iPad's GPU.
# Prereq: chat_server.py running on the iPad and `pymobiledevice3 usbmux forward -d 18080 8080`.
# Recorded with: asciinema rec -c demo/run_demo.sh demo/qwen4-ipad-demo.cast
cd "$(dirname "$0")/.."
: > demo/pi-session.jsonl
PI_ARGS="--agent-dir demo/pi-agent --model ipad/qwen4-35b-a3b-ipad --no-tools --no-context-files --no-skills \
  --no-extensions --no-prompt-templates --no-mcp --no-session --mode json \
  --system-prompt 'You are Qwen4-35B-A3B, a 35B mixture-of-experts model (3B active per token), running locally on an iPad Pro 11 inch with an M4 chip and 8 GB of RAM, through a custom Metal engine written in Python inside the a-Shell app. Your expert weights are streamed from the iPad flash storage. Be concise: answer in one to three sentences.'"
printf '\033[1mQwen4-35B-A3B · running on an iPad Pro 11" M4 (8 GB) · Metal via a-Shell · harness: Pi on the PC over USB\033[0m\n'
printf '\033[2mmodel experts streamed from the iPad flash; Engram table streamed; no Mac, no cloud\033[0m\n'
for q in "Hi! What are you running on right now, in one sentence?" \
         "Explain in two sentences why a 35B mixture-of-experts model can run on a tablet with 8 GB of RAM." \
         "Write a haiku about a GPU reading weights from flash."; do
  eval pi $PI_ARGS \"\$q\" | tee -a demo/pi-session.jsonl | python3 demo/pi_view.py
done
printf '\n\033[2mtranscript: demo/transcript.jsonl (engine) · demo/pi-session.jsonl (Pi events)\033[0m\n'
