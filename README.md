# It's a miiiii! Only your voice

<img src="packaging/logo.svg" alt="It's a miiiii!" width="360">

*[Version française](README.fr.md)*

**It's a miiiii!** is a free virtual microphone for Windows 10 and 11 (64-bit). It sits between your real
microphone and your apps (Discord, Teams, OBS, games...). Only your voice goes through. The sound from
your speakers, background noise and, if you want, other people's voices are cut.

<img src="packaging/screenshots-en.png" alt="Momo with his mouth closed, with the filters open, and with every panel open" width="100%">

## Install

1. **Install the virtual cable (once).** The app sends its sound to VB-CABLE, a free virtual
   audio cable by VB-Audio. Download it from <https://vb-audio.com/Cable/>, unzip it, right-click
   `VBCABLE_Setup_x64.exe` > *Run as administrator* > *Install Driver*, then restart Windows.
2. **Download `itsamiiiii.exe`** from the [latest release](../../releases/latest) and run it.
   There is nothing else to install. Windows SmartScreen may warn about an unknown publisher, because
   the app is not code-signed: click *More info* > *Run anyway*.
3. **In your apps (Discord, Teams, OBS, games...), choose "CABLE Output" as the microphone.** Keep your usual
   speakers or headset as the output.

The app lives in the notification area of the taskbar. Click its icon to open the panel again.

## Use

- **The panel is Momo.** His teeth are the tabs: click one and his mouth opens on the settings. His ears
  go up when your voice gets through, he sleeps when paused and is taped shut when muted.
- **Devices:** pick your microphone and your speakers. With his mouth closed, Momo reminds you which
  microphone to choose in your apps.
- **Speaker echo cancellation:** removes the sound of your speakers picked up by the microphone.
- **Voice filter:** cuts everything that is not speech (keyboard, fan, door...).
- **Only recorded voices:** also cuts everyone else. Record your voice first: in *Voices*,
  click *Record my voice...* and read the text aloud for about 2 minutes.
- **Several people:** up to 8 voices can be recorded, each with a name. A button next to each name
  lets that voice through or cuts it, and a dot lights up when the microphone recognises it.
- **Improve recognition** (the *...* menu of a voice): trains the detector on that voice, on your computer, in about
  15 minutes. A check mark next to the name shows it is done. **The first time, this needs an internet connection**: the app downloads about 650 MB
  (Python, PyTorch and a pack of sample voices). After that, it works offline.
- **Advanced:** residual echo network, lookahead, start with Windows, language (English / French),
  licences.

## Privacy

Everything runs on your computer. Your voice is never sent anywhere. The only downloads are VB-CABLE
(which you install yourself) and, when you click *Improve recognition*, the training tools and the
sample voice pack from GitHub and PyPI.

- Settings and voice profile: `%APPDATA%\noiseCanceller`
- Training tools: `%LOCALAPPDATA%\noiseCanceller` (about 1.5 GB once installed)

To remove everything, delete `itsamiiiii.exe` and these two folders, and untick *Start with
Windows* first if you ticked it.

## How it works

Audio runs in 10 ms frames at 48 kHz, in Rust:

1. **Echo cancellation:** WebRTC AEC3 (through the `sonora` crate), followed by a small neural
   network trained for this app that removes the residual echo and reverberation.
2. **Voice filter:** Silero VAD decides every 10 ms whether someone is speaking, with a short
   lookahead so that the start of words is not cut.
3. **Only your voice:** a CAM++ speaker model compares each moment with your voice. After *Improve
   recognition*, a version of the model fine-tuned on your voice takes over.

## Build from source

Requirements: Rust (stable, MSVC toolchain) on Windows.

```powershell
cd app
cargo build --release          # app\target\release\itsamiiiii.exe
```

For a release build (static C runtime, build paths hidden in the exe): `tools\build-release.ps1`.

Repository layout:

- `app/`: the Windows app (audio engine, interface, voice enrollment, fine-tuning launcher).
- `core/`: voice detection and speaker recognition (Silero VAD, CAM++), used by the app.
- `tools/train_res/`: training of the residual echo network.
- `tools/train_toi/`: training of the "is it you" detector, `affiner.py` (the in-app fine-tuning)
  and `build_pack.py` (the sample voice pack published in the `donnees-v1` release).
- `packaging/`: licence texts built into the app.

## Licence

It's a miiiii! is released under the [MIT licence](LICENSE). It uses third-party models, data and
libraries under their own licences: see [packaging/LICENCES.txt](packaging/LICENCES.txt) and
[packaging/THIRD-PARTY-RUST.txt](packaging/THIRD-PARTY-RUST.txt). The sample noises of the fine-tuning
pack (ESC-50) are for non-commercial use only.
