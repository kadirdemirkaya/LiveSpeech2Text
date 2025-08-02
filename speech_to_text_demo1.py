import pyaudio
import numpy as np
import threading
import queue
from faster_whisper import WhisperModel
import webrtcvad
import time

# Model ayarları
model_size = "tiny"  # 'base', 'small', 'tiny' vb. seçenekler
model = WhisperModel(model_size, device="cpu", compute_type="int8")

# Ses kayıt ayarları
p = pyaudio.PyAudio()
rate = 16000  # 16kHz örnekleme hızı
channels = 1  # Mono ses
chunk = 1024  # PyAudio'dan okunan örnek bloğu (yaklaşık 64ms'lik veri)
format = pyaudio.paInt16  # 16-bit PCM

# Mikrofonu açıyoruz
stream = p.open(
    format=format, channels=channels, rate=rate, input=True, frames_per_buffer=chunk
)

# Kuyruk: Kayıt edilen ses verilerini aktaracağız
audio_queue = queue.Queue()

# WebRTC VAD (orta derecede agresif, mode 2)
vad = webrtcvad.Vad()
vad.set_mode(2)


def record_audio(duration=3):
    """
    Belirtilen süre (saniye) boyunca ses kaydeder,
    kaydedilen veriyi 10ms'lik parçalara bölerek webrtcvad ile sessizliği filtreler.
    """
    frames = []
    num_frames = int(rate / chunk * duration)
    for _ in range(num_frames):
        data = stream.read(chunk, exception_on_overflow=False)
        frames.append(data)

    # Tüm veriyi bayt dizisine çeviriyoruz.
    audio_bytes = b"".join(frames)

    # webrtcvad için geçerli frame uzunluğu: 10ms
    # 16kHz * 10ms = 160 örnek, her örnek 2 bayt olduğundan 320 bayt
    frame_duration_ms = 10
    frame_length = int(rate * (frame_duration_ms / 1000))  # 160 örnek
    frame_bytes = frame_length * 2  # 320 bayt

    speech_frames = []
    # Bayt dizisini 320 baytlık parçalara bölüyoruz.
    for i in range(0, len(audio_bytes), frame_bytes):
        subframe = audio_bytes[i : i + frame_bytes]
        if len(subframe) < frame_bytes:
            break  # Eksik frame atlanır.
        # webrtcvad bayt dizisini bekler
        if vad.is_speech(subframe, rate):
            speech_frames.append(subframe)

    # Eğer hiç konuşma algılanmazsa, tüm veriyi kullanıyoruz.
    if not speech_frames:
        speech_frames = [audio_bytes]

    # Sonuç: int16 veriden float32'ye dönüşüm ve normalize
    audio_data = (
        np.frombuffer(b"".join(speech_frames), dtype=np.int16).astype(np.float32)
        / 32768.0
    )
    return audio_data


def transcribe_audio():
    """
    Kuyruktan alınan ses verisini Whisper modeliyle transkribe eder.
    """
    while True:
        audio_data = audio_queue.get()  # Yeni veri gelene kadar bekler.
        if audio_data is None:
            break  # Çıkış sinyali alındı.
        segments, _ = model.transcribe(audio_data, beam_size=2, language="en")
        transcription = " ".join(segment.text for segment in segments)
        print("Transcription:", transcription)
        audio_queue.task_done()


def record_thread_func(duration=3):
    """
    Sürekli olarak ses kaydını alır ve kuyruğa ekler.
    """
    while True:
        audio_data = record_audio(duration)
        audio_queue.put(audio_data)


# Kayıt ve transkripsiyon thread'lerini başlatıyoruz
record_thread = threading.Thread(target=record_thread_func, args=(3,), daemon=True)
transcribe_thread = threading.Thread(target=transcribe_audio, daemon=True)

record_thread.start()
transcribe_thread.start()

# Ana döngü: Thread'ler çalışırken programı açık tutar, çıkış için Ctrl+C kullanılır.
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\nStopping...")
    audio_queue.put(None)
    record_thread.join(timeout=1)
    transcribe_thread.join(timeout=1)
finally:
    stream.stop_stream()
    stream.close()
    p.terminate()
