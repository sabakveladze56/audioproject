import sounddevice as sd, numpy as np

apis = [h['name'] for h in sd.query_hostapis()]
print("CLAP / TALK CONTINUOUSLY until it finishes...\n")
for i, d in enumerate(sd.query_devices()):
    ch = d['max_input_channels']
    if ch < 1:
        continue
    api = apis[d['hostapi']].replace("Windows ", "")
    sr = int(d['default_samplerate'])
    peak = 0.0
    def cb(indata, frames, t, status):
        global peak
        peak = max(peak, float(np.abs(indata).max()))
    try:
        with sd.InputStream(device=i, samplerate=sr, channels=ch, callback=cb):
            sd.sleep(1500)
        print(f"{i:>3} | {api:<12} | {d['name'][:40]:<40} | ch={ch} sr={sr} | peak={peak:.4f}")
    except Exception as e:
        print(f"{i:>3} | {api:<12} | {d['name'][:40]:<40} | failed")