Chatterbox (Resemble AI, MIT — see LICENSE) source at GitHub master commit 5de7a54
("Update ChatterboxNano (#542)"), copied for tools/tts_bench.py ONLY.

ORA itself keeps using the chatterbox-tts 0.1.7 package installed in its venv.
The bench puts this folder first on sys.path inside its own process so it can
load ChatterboxNano (`ChatterboxTurboTTS.from_pretrained(device, nano=True)`),
which isn't on PyPI yet. Delete this folder any time; nothing else imports it.
