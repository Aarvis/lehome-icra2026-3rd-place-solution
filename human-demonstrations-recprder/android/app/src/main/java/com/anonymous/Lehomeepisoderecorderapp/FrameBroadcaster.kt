package com.anonymous.Lehomeepisoderecorderapp

import java.io.InputStream
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.min

class FrameBroadcaster {
  private val lock = ReentrantLock()
  private val condition = lock.newCondition()
  private var latestFrame: ByteArray? = null
  private var version: Long = 0

  fun updateFrame(frame: ByteArray) {
    lock.withLock {
      latestFrame = frame
      version += 1
      condition.signalAll()
    }
  }

  fun createMjpegInputStream(boundary: String): InputStream {
    return object : InputStream() {
      private var closed = false
      private var localVersion = 0L
      private var chunk = ByteArray(0)
      private var offset = 0

      override fun read(): Int {
        val one = ByteArray(1)
        val count = read(one, 0, 1)
        return if (count == -1) -1 else one[0].toInt() and 0xff
      }

      override fun read(buffer: ByteArray, off: Int, len: Int): Int {
        if (closed) {
          return -1
        }

        if (offset >= chunk.size) {
          val nextChunk = waitForNextChunk(boundary) ?: return -1
          localVersion = nextChunk.first
          chunk = nextChunk.second
          offset = 0
        }

        val count = min(len, chunk.size - offset)
        System.arraycopy(chunk, offset, buffer, off, count)
        offset += count
        return count
      }

      override fun close() {
        closed = true
        lock.withLock {
          condition.signalAll()
        }
      }

      private fun waitForNextChunk(boundary: String): Pair<Long, ByteArray>? {
        lock.withLock {
          while (!closed && (latestFrame == null || version <= localVersion)) {
            condition.await()
          }

          if (closed) {
            return null
          }

          val frame = latestFrame ?: return null
          val currentVersion = version
          val header = "--$boundary\r\nContent-Type: image/jpeg\r\nContent-Length: ${frame.size}\r\n\r\n"
            .toByteArray(Charsets.US_ASCII)
          val footer = "\r\n".toByteArray(Charsets.US_ASCII)
          val result = ByteArray(header.size + frame.size + footer.size)
          System.arraycopy(header, 0, result, 0, header.size)
          System.arraycopy(frame, 0, result, header.size, frame.size)
          System.arraycopy(footer, 0, result, header.size + frame.size, footer.size)
          return currentVersion to result
        }
      }
    }
  }
}
