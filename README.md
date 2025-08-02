# 🎙️ Real-Time Voice Recognition (Whisper + WebRTC VAD)

This project captures microphone data in real time, detects spoken speech, and converts it to text. WebRTC VAD (Voice Activity Detection) is used for speech detection, and faster-whisper, a fast and optimized implementation of OpenAI’s Whisper model, is used for voice recognition (transcription).

## 🚀 Features

- 🎧 Live microphone data reading
- 🧠 Processes speech-only audio with WebRTC VAD
- 📝 Highly accurate speech-to-text conversion with Whisper
- 🔁 Multi-threaded architecture for continuous recording and transcription
- ⚙️ Low resource consumption thanks to small model size (`tiny` model)

## 🛠️ Requirements

- Python 3.8+
- The following Python libraries:

```bash
pip install pyaudio numpy webrtcvad faster-whisper
