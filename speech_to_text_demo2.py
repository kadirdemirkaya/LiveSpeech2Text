import pyaudio
import numpy as np
import threading
import queue
from faster_whisper import WhisperModel
import webrtcvad
import time

model_size = "tiny"
model = WhisperModel(model_size, device="cpu", compute_type="int8")

p = pyaudio.PyAudio()
rate = 16000  # 16 kHz örnekleme hızı (genellikle sesli yanıt için yaygın)
channels = 1  # Mono ses kaydı
chunk = 1024  # Her seferinde okunan veri bloğu (yaklaşık 64ms'lik veri)
format = pyaudio.paInt16  # 16-bit PCM formatında ses verisi

# Ses akışını başlatıyor, giriş sesini (microphone) almak için.
stream = p.open(
    format=format, channels=channels, rate=rate, input=True, frames_per_buffer=chunk
)
audio_queue = queue.Queue()

# WebRTC VAD (Voice Activity Detection) kullanılarak sesin konuşma olup olmadığı belirleniyor.
vad = webrtcvad.Vad()
vad.set_mode(2)  # 2: orta derecede agresif mod (gürültüyü daha az kabul eder)


# Ses kaydı yapacak fonksiyon
def record_audio(duration=3):
    frames = []  # Ses verilerini saklayacak liste

    # Ses kaydının uzunluğu kadar (3 saniye) ses verisi alınır
    num_frames = int(rate / chunk * duration)  # 16000/1024 = 156
    for _ in range(num_frames):
        data = stream.read(chunk, exception_on_overflow=False)  # Veri kaydediliyor
        frames.append(data)

    audio_bytes = b"".join(frames)  # Ses verilerini baytlara dönüştür

    # Ses verisi küçük parçalara bölünüyor (10ms'lik çerçeveler)
    frame_duration_ms = 10
    frame_length = int(rate * (frame_duration_ms / 1000))  # 160 örnek
    frame_bytes = frame_length * 2  # 320 bayt (16-bit PCM için)

    speech_frames = []  # Konuşma tespit edilen çerçeveleri burada toplayacağız
    # Her bir ses çerçevesini kontrol et
    for i in range(0, len(audio_bytes), frame_bytes):
        subframe = audio_bytes[i : i + frame_bytes]
        if len(subframe) < frame_bytes:
            break
        # Eğer bu çerçeve konuşma içeriyorsa, speech_frames listesine ekle
        if vad.is_speech(subframe, rate):
            speech_frames.append(subframe)

    # Eğer hiç konuşma tespit edilmediyse, bütün ses verisini kullan
    if not speech_frames:
        speech_frames = [audio_bytes]

    # Ses verisini işleyip normalleştir (float32 formatına)
    audio_data = (
        np.frombuffer(b"".join(speech_frames), dtype=np.int16).astype(np.float32)
        / 32768.0
    )
    return audio_data


# Ses kaydını alıp transkribe edecek fonksiyon
def transcribe_audio():
    """
    Kuyruktan alinan ses verisini Whisper modeliyle transkribe eder.
    """
    while True:
        audio_data = audio_queue.get()  # Kuyruktan yeni veri gelene kadar bekler
        if audio_data is None:
            break  # Çıkış sinyali alındıysa, döngüyü sonlandır

        # Whisper modelini kullanarak ses verisini yazıya dök
        segments, _ = model.transcribe(audio_data, beam_size=2, language="en")

        # Transkripti birleştir
        transcription = " ".join(segment.text for segment in segments)
        print("Transcription:", transcription)

        # Kuyruğun işlem tamamlandığını bildir
        audio_queue.task_done()


# Ses kaydını sürekli almak için bir iş parçacığı fonksiyonu
def record_thread_func(duration=3):
    """
    Sürekli olarak ses kaydını alır ve kuyruğa ekler.
    """
    while True:
        audio_data = record_audio(duration)  # Ses kaydını al
        audio_queue.put(audio_data)  # Kaydedilen veriyi kuyruğa ekle


# Ses kaydını sürekli almak için iş parçacığını başlat
record_thread = threading.Thread(target=record_thread_func, args=(3,), daemon=True)
# Transkripsiyon yapan iş parçacığını başlat
transcribe_thread = threading.Thread(target=transcribe_audio, daemon=True)


record_thread.start()
transcribe_thread.start()

try:
    while True:
        time.sleep(1)  
except KeyboardInterrupt:
    print("\nStopping...")
    audio_queue.put(None)  # Transkribe iş parçacığına çıkış sinyali gönderilir
    record_thread.join(timeout=1)  # Kaydetme iş parçacığının bitmesini bekle
    transcribe_thread.join(timeout=1)  # Transkribe iş parçacığının bitmesini bekle
finally:
    stream.stop_stream()
    stream.close()
    p.terminate()
