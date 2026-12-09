package com.bimodalpsyche.backend.session.service;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

final class PcmWav {
    static final int HEADER_SIZE = 44;
    private static final int SAMPLE_RATE = 16_000;

    private PcmWav() {
    }

    static DataChunk parse(byte[] wav) {
        if (wav.length < HEADER_SIZE || !ascii(wav, 0, "RIFF") || !ascii(wav, 8, "WAVE")) {
            throw new IllegalArgumentException("Audio must be a valid PCM WAV file.");
        }
        if (readUnsignedInt(wav, 4) + 8 != wav.length) {
            throw new IllegalArgumentException("WAV header size does not match the file.");
        }

        int format = -1;
        int channels = -1;
        long sampleRate = -1;
        long byteRate = -1;
        int blockAlign = -1;
        int bitsPerSample = -1;
        DataChunk dataChunk = null;
        int offset = 12;

        while (offset + 8 <= wav.length) {
            long chunkSize = readUnsignedInt(wav, offset + 4);
            long chunkEnd = offset + 8L + chunkSize;
            if (chunkEnd > wav.length) {
                throw new IllegalArgumentException("WAV chunk exceeds the file size.");
            }

            if (ascii(wav, offset, "fmt ")) {
                if (chunkSize < 16) {
                    throw new IllegalArgumentException("WAV format chunk is incomplete.");
                }
                int contentOffset = offset + 8;
                format = readUnsignedShort(wav, contentOffset);
                channels = readUnsignedShort(wav, contentOffset + 2);
                sampleRate = readUnsignedInt(wav, contentOffset + 4);
                byteRate = readUnsignedInt(wav, contentOffset + 8);
                blockAlign = readUnsignedShort(wav, contentOffset + 12);
                bitsPerSample = readUnsignedShort(wav, contentOffset + 14);
            } else if (ascii(wav, offset, "data")) {
                if (dataChunk != null || chunkSize > Integer.MAX_VALUE) {
                    throw new IllegalArgumentException("WAV must contain one supported data chunk.");
                }
                dataChunk = new DataChunk(offset + 8, (int) chunkSize);
            }

            long nextOffset = chunkEnd + (chunkSize & 1);
            if (nextOffset > wav.length) {
                throw new IllegalArgumentException("WAV chunk padding exceeds the file size.");
            }
            offset = (int) nextOffset;
        }

        if (offset != wav.length || format != 1 || channels != 1 || sampleRate != SAMPLE_RATE
                || byteRate != SAMPLE_RATE * 2L || blockAlign != 2 || bitsPerSample != 16
                || dataChunk == null || dataChunk.length() == 0 || dataChunk.length() % blockAlign != 0) {
            throw new IllegalArgumentException("Audio must be mono 16 kHz 16-bit PCM WAV.");
        }
        return dataChunk;
    }

    static void writeHeader(byte[] wav, int dataSize) {
        ByteBuffer header = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN);
        header.put("RIFF".getBytes(StandardCharsets.US_ASCII));
        header.putInt(dataSize + HEADER_SIZE - 8);
        header.put("WAVEfmt ".getBytes(StandardCharsets.US_ASCII));
        header.putInt(16);
        header.putShort((short) 1);
        header.putShort((short) 1);
        header.putInt(SAMPLE_RATE);
        header.putInt(SAMPLE_RATE * 2);
        header.putShort((short) 2);
        header.putShort((short) 16);
        header.put("data".getBytes(StandardCharsets.US_ASCII));
        header.putInt(dataSize);
    }

    private static int readUnsignedShort(byte[] bytes, int offset) {
        return (bytes[offset] & 0xFF) | ((bytes[offset + 1] & 0xFF) << 8);
    }

    private static long readUnsignedInt(byte[] bytes, int offset) {
        return (bytes[offset] & 0xFFL)
                | ((bytes[offset + 1] & 0xFFL) << 8)
                | ((bytes[offset + 2] & 0xFFL) << 16)
                | ((bytes[offset + 3] & 0xFFL) << 24);
    }

    private static boolean ascii(byte[] bytes, int offset, String value) {
        if (offset < 0 || offset + value.length() > bytes.length) {
            return false;
        }
        for (int index = 0; index < value.length(); index++) {
            if (bytes[offset + index] != (byte) value.charAt(index)) {
                return false;
            }
        }
        return true;
    }

    record DataChunk(int offset, int length) {
    }
}
