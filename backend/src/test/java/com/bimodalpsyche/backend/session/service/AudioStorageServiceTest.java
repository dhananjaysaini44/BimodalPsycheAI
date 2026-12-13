package com.bimodalpsyche.backend.session.service;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.mock.web.MockMultipartFile;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Base64;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AudioStorageServiceTest {
    @TempDir
    Path tempDir;

    private final TextEncryptionService encryptionService = new TextEncryptionService(
            Base64.getEncoder().encodeToString(new byte[32]));

    @Test
    void encryptsOneSessionAudioFileAtRestAndDecryptsItForAnalysis() throws Exception {
        byte[] wav = pcmWav(new byte[]{1, 2, 3, 4});
        AudioStorageService service = new AudioStorageService(tempDir.toString(), 1024, encryptionService);

        AudioStorageService.StoredAudio stored = service.storeSessionAudio(
                new MockMultipartFile("file", "sample.wav", "audio/wav", wav), 7L);
        Path persisted = tempDir.resolve(stored.storagePath());

        assertEquals(Path.of("7", "session-audio.enc"), Path.of(stored.storagePath()));
        assertNotEquals(Arrays.toString(wav), Arrays.toString(Files.readAllBytes(persisted)));
        assertArrayEquals(wav, service.read(stored.storagePath()));
        assertEquals("sample.wav", stored.originalFilename());
    }

    @Test
    void rejectsAudioWhoseDeclaredTypeDoesNotMatchItsSignature() {
        AudioStorageService service = new AudioStorageService(tempDir.toString(), 1024, encryptionService);
        MockMultipartFile upload = new MockMultipartFile(
                "file", "fake.wav", "audio/wav", "not audio".getBytes(StandardCharsets.US_ASCII));

        assertThrows(AudioStorageService.InvalidAudioUploadException.class,
                () -> service.storeSessionAudio(upload, 7L));
    }

    @Test
    void rejectsAudioThatFrontendDidNotConvertToWav() {
        AudioStorageService service = new AudioStorageService(tempDir.toString(), 1024, encryptionService);
        MockMultipartFile upload = new MockMultipartFile(
                "file", "recording.webm", "audio/webm", new byte[]{0x1A, 0x45, (byte) 0xDF, (byte) 0xA3});

        assertThrows(AudioStorageService.InvalidAudioUploadException.class,
                () -> service.storeSessionAudio(upload, 7L));
    }

    @Test
    void rejectsPathsOutsideTheStorageRoot() {
        AudioStorageService service = new AudioStorageService(tempDir.toString(), 1024, encryptionService);

        assertThrows(IllegalArgumentException.class, () -> service.read("../outside.enc"));
    }

    @Test
    void removesAudioFilesForOneSessionOnly() throws Exception {
        AudioStorageService service = new AudioStorageService(tempDir.toString(), 1024, encryptionService);
        Path sessionAudio = tempDir.resolve("7").resolve("9");
        Path anotherSessionAudio = tempDir.resolve("8").resolve("9").resolve("audio.enc");
        Files.createDirectories(sessionAudio);
        Files.createDirectories(anotherSessionAudio.getParent());
        Files.write(sessionAudio.resolve("audio.enc"), new byte[]{1});
        Files.write(anotherSessionAudio, new byte[]{2});

        service.deleteSessionAudio(7L);

        assertFalse(Files.exists(tempDir.resolve("7")));
        assertTrue(Files.exists(anotherSessionAudio));
    }

    static byte[] pcmWav(byte[] pcm) {
        ByteBuffer wav = ByteBuffer.allocate(PcmWav.HEADER_SIZE + pcm.length).order(ByteOrder.LITTLE_ENDIAN);
        wav.put("RIFF".getBytes(StandardCharsets.US_ASCII));
        wav.putInt(wav.capacity() - 8);
        wav.put("WAVEfmt ".getBytes(StandardCharsets.US_ASCII));
        wav.putInt(16);
        wav.putShort((short) 1);
        wav.putShort((short) 1);
        wav.putInt(16_000);
        wav.putInt(32_000);
        wav.putShort((short) 2);
        wav.putShort((short) 16);
        wav.put("data".getBytes(StandardCharsets.US_ASCII));
        wav.putInt(pcm.length);
        wav.put(pcm);
        return wav.array();
    }
}
